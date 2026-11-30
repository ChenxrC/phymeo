"""Independent Q04 fixed-scene cost/quality study, including hidden pilot work.

Uniform matching selects by ray-query cost only, never by observed image error.
This128x96 diagnostic is separate from the frozen full-size Q06 acceptance.
"""
import argparse
from contextlib import closing
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from phymeo_rendering.assets import DielectricMaterial
from phymeo_rendering.backends.native import NativeBackend
from phymeo_rendering.denoising_quality import linear_luminance
from phymeo_rendering.outputs import Channel
from phymeo_rendering.pipeline import CaptureRequest,RenderPath
from phymeo_rendering.scene import Instance,Pose,VisualScene
from phymeo_rendering.studio import StudioLighting
from _dielectric_b2_io import CompactStore,without_data
from _dielectric_scene import sphere,exposure
from capture_dielectric_b2 import checked_status,checked_close,device_evidence,png_bytes
from film_native_dielectric import native_product_identity


def declared_protocol():
    return dict(schema='phymeo-q04-independent-cost-study-v1',width=128,height=96,
        geometry=dict(kind='closed smooth sphere',radius_m=.3,center_m=[0.,0.,-3.],segments=128,rings=64,ior=1.5),
        camera=dict(position_m=[0.,0.,0.],orientation_xyzw=[0.,0.,0.,1.],fx_px=100*128/129,fy_px=100*128/129,cx_px=64.,cy_px=48.,near_m=.01,far_m=20.),
        lighting=dict(uniform_environment_radiance=.35,panel_strength=.8,center_m=[0.,0.,-3.],scale_m=1.2,environment_map=None),
        exposure=1.,display_transform='pbr-neutral',camera_samples=4,fresnel_samples=16,max_events=32,smooth_normals=True,
        adaptive=dict(min_batches=4,max_batches=16,pilot_batches=4,exploration_interval=4,absolute_error=.005,relative_error=.05,luminance_floor=.05),
        seeds=[0,7,19,42,59,71,83,97],reference_seeds=[113,127,139,151,163,179,191,211],reference_batches=64,
        roi='all pixels; analytic sphere-disc interior excluding1px; analytic silhouette+-1px; background outside disc+2px; no image-selected highlights',
        uniform_match='nearest total main+shadow ray-query cost per seed, bracketed by whole uniform batches1..64; include adaptive pilot and production; report signed mismatch plus camera/path/time differences',
        quality='pool8-seed linear RGB RMSE against8-seed64-batch native self-reference; separately object/all/background/edge; mean linear brightness bias goal3percent',
        caveat='finite native self-reference, not independent complete renderer; actual cost only approximately matched; no Q06/Q07 quality claim')


def fixture(root):
    mesh = sphere(root,'q04-glass',radius=.3,segments=128,rings=64)
    scene = VisualScene('q04-fixed-mixed',(mesh,),(DielectricMaterial('glass',(1.,)*3,0.,0.,ior=1.5),),
        (Instance(7,'q04-glass','glass','sphere'),))
    frame,camera = exposure(scene,width=128,height=96,poses={'sphere':Pose((0.,0.,-3.))})
    y,x = np.indices((96,128));radius = camera.fx_px*.3/np.sqrt(3.**2-.3**2)
    radial = np.hypot(x+.5-camera.cx_px,y+.5-camera.cy_px)
    masks = dict(all=np.ones((96,128),bool),object=radial<radius-1.,edge=(radial>=radius-1.)&(radial<=radius+1.),background=radial>radius+2.)
    studio = StudioLighting(center_m=(0.,0.,-3.),scale_m=1.2,panel_strength=.8,environment_radiance=.35)
    return scene,frame,camera,studio,masks


def backend(args,protocol,studio,seed,*,adaptive):
    if adaptive:
        from phymeo_rendering.backends.native import DielectricAdaptiveSampling
        settings = DielectricAdaptiveSampling(**protocol['adaptive'])
    else:settings = False
    return NativeBackend(library_path=args.library,shader_directory=args.library.parent,resident=True,shadow_mode='ray_query',linear_output=True,
        device_index=args.device_index,validation=True,dielectric_mode='smooth',dielectric_accumulation=True,
        dielectric_adaptive=settings,dielectric_camera_samples=4,dielectric_samples=16,dielectric_max_events=32,
        dielectric_smooth_normals=True,dielectric_seed=seed,studio=studio,exposure=1.,display_transform='pbr-neutral')


def mean_image(owner,frame,batches):
    value = owner.read_linear_mean()
    if value.get('batches')!=batches or value.get('frame_key')!=asdict(frame.key) or value.get('time_s')!=frame.time_s:
        raise ValueError('mean provenance differs from current fixed exposure')
    rgba = np.frombuffer(value['data'],'<f4').reshape(96,128,4)
    if not np.isfinite(rgba).all() or (rgba[...,:3]<0).any():raise ValueError('invalid native HDR')
    return rgba[...,:3].copy(),without_data(value)


def capture(owner,frame,camera,store,tag):
    try:
        owner.capture(frame,CaptureRequest(camera,RenderPath.RASTER,(Channel.RGB,)))
    except BaseException as error:
        failure = dict(tag=tag,scene_frame=asdict(frame),camera=asdict(camera),exception=repr(error),rgb_published=False)
        try:failure['device']=device_evidence(owner)
        except BaseException as diagnostic_error:failure['diagnostic_error']=repr(diagnostic_error)
        try:
            owner.read_linear_mean();failure['old_mean_readable_after_rejection']=True
        except BaseException as read_error:
            failure['old_mean_readable_after_rejection']=False;failure['mean_rejection']=repr(read_error)
        store.append('capture-failures.jsonl',failure)
        raise
    return checked_status(owner)['resident_dielectric_info']


def run_adaptive(args,protocol,scene,frame,camera,studio,store,seed):
    started = time.perf_counter()
    with closing(backend(args,protocol,studio,seed,adaptive=True).open_scene(scene)) as owner:
        for index in range(protocol['adaptive']['max_batches']):capture(owner,frame,camera,store,f'adaptive-seed-{seed}-production-{index}')
        image,metadata = mean_image(owner,frame,protocol['adaptive']['max_batches'])
        stats = owner.read_sampling_stats();info = stats['info']
        if stats.get('format')!='DIELECTRIC_SAMPLING32_LE' or stats.get('record_stride')!=32 or stats.get('frame_key')!=asdict(frame.key) or stats.get('time_s')!=frame.time_s:
            raise ValueError('sampling statistics format/exposure mismatch')
        if stats.get('rgb_history_batches')!=protocol['adaptive']['max_batches'] or stats.get('batch_index')!=protocol['adaptive']['max_batches']-1 or info['production_batches']!=protocol['adaptive']['max_batches']:
            raise ValueError('sampling statistics production index/history mismatch')
        words = np.frombuffer(stats['data'],'<u4').reshape(96,128,8)
        moments = np.frombuffer(stats['data'],'<f4').reshape(96,128,8)
        if (words[...,2]!=protocol['adaptive']['pilot_batches']).any() or (words[...,0]<protocol['adaptive']['min_batches']).any() or (words[...,0]>protocol['adaptive']['max_batches']).any():
            raise ValueError('adaptive actual/pilot counts violate frozen configuration')
        if not np.isfinite(moments[...,4:]).all():raise ValueError('nonfinite sampling moments')
        report = dict(mean_metadata=metadata,sampling_metadata=without_data(stats),python_wall_seconds=time.perf_counter()-started,
            production_count_min_mean_max=[int(words[...,0].min()),float(words[...,0].mean()),int(words[...,0].max())],
            allocated_count_min_mean_max=[int(words[...,1].min()),float(words[...,1].mean()),int(words[...,1].max())],
            actual_camera_skip_fraction=1-info['production_camera_rays']/(128*96*4*info['production_subcaptures']),
            aggregate_ray_queries=info['pilot_ray_queries']+info['production_ray_queries']+info['pilot_shadow_queries']+info['production_shadow_queries'],
            aggregate_camera_rays=info['pilot_camera_rays']+info['production_camera_rays'],
            aggregate_paths=info['pilot_paths']+info['production_paths'],
            native_wall_seconds=(info['pilot_wall_ns']+info['production_wall_ns'])/1e9,
            native_wall_scope='native subcapture host wall, not GPU-only kernel time')
        store.npz(f'adaptive-seed-{seed}.npz',rgb=image,sampling_u32=words.copy())
    report['closed_device'] = checked_close(owner)
    return image,report


def run_uniform(args,protocol,scene,frame,camera,studio,store,seed,target):
    started = time.perf_counter();queries = 0;paths = 0;receipts = [];best = None;capture_wall = 0.
    with closing(backend(args,protocol,studio,seed,adaptive=False).open_scene(scene)) as owner:
        for batch in range(1,65):
            begin = time.perf_counter();status = capture(owner,frame,camera,store,f'uniform-seed-{seed}-batch-{batch}')
            capture_wall += time.perf_counter()-begin
            queries += status['ray_queries']+status['shadow_queries'];paths += status['paths']
            receipts.append(dict(batches=batch,ray_queries=queries,camera_rays=batch*128*96*4,paths=paths,capture_python_wall_seconds=capture_wall))
            if best is None or abs(queries-target)<best[0]:
                image,metadata = mean_image(owner,frame,batch)
                best = (abs(queries-target),image,dict(receipts[-1],mean_metadata=metadata,python_wall_at_selected_seconds=time.perf_counter()-started))
            if queries>=target:break
        report = best[2]
        report.update(signed_ray_query_mismatch=report['ray_queries']-target,relative_ray_query_mismatch=(report['ray_queries']-target)/target,
            bracketing_receipts=receipts[-2:],uniform_batches_executed_for_matching=len(receipts),
            full_diagnostic_execution_cost_including_bracket=receipts[-1],
            total_diagnostic_python_wall_seconds=time.perf_counter()-started,
            matching_overhead_scope='bracketing may execute one unused uniform batch; matching diagnostics cost reported separately from selected rendering cost')
        store.npz(f'uniform-matched-seed-{seed}.npz',rgb=best[1])
    report['closed_device'] = checked_close(owner)
    return best[1],report


def run_reference(args,protocol,scene,frame,camera,studio,store,seed):
    with closing(backend(args,protocol,studio,seed,adaptive=False).open_scene(scene)) as owner:
        for index in range(protocol['reference_batches']):capture(owner,frame,camera,store,f'reference-seed-{seed}-batch-{index}')
        image,metadata = mean_image(owner,frame,protocol['reference_batches'])
        store.npz(f'reference-seed-{seed}.npz',rgb=image)
    return image,dict(mean_metadata=metadata,closed_device=checked_close(owner))


def quality(images,reference,mask):
    values = np.asarray(images);error = values[:,mask]-reference[mask]
    ref = linear_luminance(reference)[mask].mean()
    return dict(seed_count=len(values),pooled_seed_rgb_rmse=float(np.sqrt(np.mean(error**2))),
        mean_image_rgb_rmse=float(np.sqrt(np.mean((values.mean(axis=0)[mask]-reference[mask])**2))),
        relative_mean_luminance_bias=float((np.mean([linear_luminance(image)[mask].mean() for image in values])-ref)/ref),
        per_seed_rgb_rmse=[float(np.sqrt(np.mean((image[mask]-reference[mask])**2))) for image in values])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device-index',type=int,default=1)
    parser.add_argument('--freeze-only',action='store_true',help='CPU-only declare protocol; never open a renderer')
    args = parser.parse_args();protocol = declared_protocol()
    store = CompactStore(args.output,maximum_bytes=64*1024*1024)
    declaration = dict(protocol=protocol,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    frozen = store.root/'predeclared-protocol.json'
    if frozen.exists():
        if json.loads(frozen.read_text())!=declaration:raise ValueError('frozen Q04 protocol/script differs; no silent overwrite or case replacement')
    else:store.json('predeclared-protocol.json',declaration)
    if args.freeze_only:
        print('Q04 protocol frozen, no GPU device created');return
    if args.library is None:parser.error('--library required for GPU measurement')
    identity = native_product_identity(args.library,args.library.parent)
    scene,frame,camera,studio,masks = fixture(store.root/'assets')
    store.npz('fixed-roi-masks.npz',**masks)
    store.json('runtime-configuration.json',dict(protocol=protocol,native_binary=identity,scene=asdict(scene),frame=asdict(frame),camera=asdict(camera)))
    adaptive = [];uniform = [];references = [];runs = {}
    for seed in protocol['seeds']:
        adaptive_image,a = run_adaptive(args,protocol,scene,frame,camera,studio,store,seed)
        uniform_image,u = run_uniform(args,protocol,scene,frame,camera,studio,store,seed,a['aggregate_ray_queries'])
        adaptive.append(adaptive_image);uniform.append(uniform_image);runs[str(seed)] = dict(adaptive=a,uniform_matched=u)
        store.json(f'seed-{seed}-costs.json',runs[str(seed)])
        print(json.dumps(dict(seed=seed,adaptive_queries=a['aggregate_ray_queries'],uniform_queries=u['ray_queries'],cost_mismatch=u['relative_ray_query_mismatch'])),flush=True)
    for seed in protocol['reference_seeds']:
        image,metadata = run_reference(args,protocol,scene,frame,camera,studio,store,seed);references.append(image)
        store.json(f'reference-{seed}-metadata.json',metadata)
    reference = np.mean(references,axis=0);store.npz('finite-reference-average.npz',rgb=reference)
    result = dict(protocol=protocol,native_binary=identity,runs=runs,rois={})
    for name,mask in masks.items():
        a = quality(adaptive,reference,mask);u = quality(uniform,reference,mask)
        first = np.mean(references[:4],axis=0);second = np.mean(references[4:],axis=0)
        result['rois'][name] = dict(adaptive=a,uniform_nearest_cost=u,
            pooled_rmse_ratio=a['pooled_seed_rgb_rmse']/u['pooled_seed_rgb_rmse'] if u['pooled_seed_rgb_rmse']>0 else None,
            rmse_not_worse=a['pooled_seed_rgb_rmse']<=u['pooled_seed_rgb_rmse'],
            mean_luminance_bias_within3percent=abs(a['relative_mean_luminance_bias'])<=.03,
            split_reference_rgb_rms=float(np.sqrt(np.mean((first[mask]-second[mask])**2))))
    result['aggregate_cost'] = dict(adaptive_ray_queries=sum(v['adaptive']['aggregate_ray_queries'] for v in runs.values()),
        uniform_ray_queries=sum(v['uniform_matched']['ray_queries'] for v in runs.values()),
        adaptive_camera_rays=sum(v['adaptive']['aggregate_camera_rays'] for v in runs.values()),
        uniform_camera_rays=sum(v['uniform_matched']['camera_rays'] for v in runs.values()),
        adaptive_paths=sum(v['adaptive']['aggregate_paths'] for v in runs.values()),uniform_paths=sum(v['uniform_matched']['paths'] for v in runs.values()),
        actual_uniform_execution_queries_including_bracket=sum(v['uniform_matched']['full_diagnostic_execution_cost_including_bracket']['ray_queries'] for v in runs.values()),
        scope='includes all adaptive hidden pilot and production work; nearest uniform cost is not exact equality; no error-based matching')
    result['background_reference_min_max'] = [float(reference[masks['background']].min()),float(reference[masks['background']].max())]
    if native_product_identity(args.library,args.library.parent)!=identity:raise RuntimeError('binary bundle changed; reject measurement')
    for name,image in (('adaptive',adaptive[0]),('uniform-nearest',uniform[0]),('finite-reference',reference)):
        store.write(name+'.png',png_bytes(image,1.,'pbr-neutral'))
    store.json('quality-and-cost.json',result)
    print(json.dumps(dict(report=str(store.root/'quality-and-cost.json'),cost=result['aggregate_cost'],rois=result['rois'])))


if __name__=='__main__':main()
