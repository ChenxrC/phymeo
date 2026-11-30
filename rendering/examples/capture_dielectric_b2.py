"""B2 raw/independently accumulated/OIDN capture with bounded evidence storage.

Requires the explicitly assigned GPU slot. No different animation timepoints
are averaged. All three display outputs reuse the existing package transform.
"""
import argparse
from contextlib import closing
from dataclasses import asdict
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image
from phymeo_rendering.backends.native import NativeBackend
from phymeo_rendering.backends._sapien_pixels import encode_linear_image
from phymeo_rendering.denoising import OIDNDenoiser
from phymeo_rendering.environment import RadianceEnvironment
from phymeo_rendering.outputs import Channel
from phymeo_rendering.pipeline import CaptureRequest,RenderPath
from phymeo_rendering.studio import StudioLighting
from _dielectric_b2_io import CompactStore,paired_readback,state_digest,without_data
from _dielectric_b2_scene import detail_scene,detail_exposure,film_object_roi,rectangle_roi
from _dielectric_quality_scene import absorbing_prism,opaque_edge,quality_exposure
from _dielectric_scene import demo_scene
from film_native_dielectric import demo_exposure,native_product_identity


def validate_protocol(protocol):
    """Reject ignored/ambiguous budgets before assets, native devices or files."""
    if protocol.get('schema')!='phymeo-b2-quality-protocol-v1':
        raise ValueError('unsupported B2 acceptance protocol schema')
    for key in ('seeds','reference_seeds'):
        seeds = protocol.get(key)
        if not isinstance(seeds,list) or len(seeds)<8 or len(set(seeds))!=len(seeds) or any(type(seed) is not int or not 0<=seed<=0xffffffff for seed in seeds):
            raise ValueError('protocol requires at least8 distinct uint32 '+key)
    if set(protocol['seeds'])&set(protocol['reference_seeds']):
        raise ValueError('measurement and reference seed sets must be disjoint')
    for key in ('uniform_batches','reference_batches','fresnel_paths','max_events'):
        if type(protocol.get(key)) is not int or protocol[key]<1:
            raise ValueError('positive integer protocol budget required: '+key)
    if protocol['reference_batches']<protocol['uniform_batches'] or protocol['reference_batches']>4096:
        raise ValueError('reference batch budget must cover measurement budget and stay within4096')
    if type(protocol.get('camera_samples')) is not int or protocol['camera_samples'] not in (1,4,16,64) or protocol['camera_samples']*protocol['fresnel_paths']>256:
        raise ValueError('unsupported camera/Fresnel product')
    if type(protocol.get('smooth_normals')) is not bool:
        raise ValueError('smooth_normals must be explicit bool')
    required = {'film_frame0','opaque_slanted_edge','transparent_slanted_edge','detail_glass_checker'}
    if set(protocol.get('scenes',{}))!=required:
        raise ValueError('protocol must retain all four predeclared scene types')
    animation = protocol.get('animation',{})
    for key,value in dict(output_frames=300,fps=30,seconds=10.,width=960,height=540,batches_per_timepoint=protocol['uniform_batches']).items():
        if animation.get(key)!=value:
            raise ValueError('unsupported or inconsistent animation protocol: '+key)
    for key,value in dict(accumulated_highlight_seed_std_ratio_max=.5,mean_linear_luminance_relative_bias_max=.03,
                          edge_shift_px_max=.5,refracted_detail_contrast_reference_ratio_min=.9).items():
        if protocol.get('targets',{}).get(key)!=value:
            raise ValueError('predeclared B2 threshold differs from implemented measurement: '+key)


def png_bytes(image,exposure,transform):
    rgb = encode_linear_image(image,exposure=exposure,display_transform=transform)
    stream = BytesIO();Image.frombytes('RGB',(image.shape[1],image.shape[0]),rgb).save(stream,format='PNG')
    return stream.getvalue()


def device_evidence(owner):
    device = owner.diagnostics()['device']
    # Avoid storing mesh arrays or multi-megabyte scene dumps per batch.
    result = {key:value for key,value in device.items() if isinstance(value,(str,int,float,bool,type(None)))}
    for key in ('resident_dielectric_info','resident_dielectric_accumulation_info','resident_dielectric_guides_info',
            'resident_dielectric_shadow_precision_info','resident_dielectric_main_precision_info','resident_telemetry'):
        if key in device:result[key]=device[key]
    return result


def summarize_shadow_precision(accepted_draws):
    """Sum valid software costs separately from hardware ray-query counters."""
    counted=[info for info in accepted_draws if isinstance(info,dict) and info.get('precision_abi_version') in (1,2)
        and all(info.get(name)==1 for name in ('supported','enabled','valid')) and info.get('error_flags')==0]
    fields=('attempts','triangle_tests','hits','budget_failures','ambiguous_failures','segments_completed')
    budgets=sorted({(info['ray_budget'],info['triangle_budget'],info['hit_budget']) for info in counted})
    node_draws=[info for info in counted if info['precision_abi_version']==2
        and type(info.get('node_tests')) is int and info['node_tests']>=0]
    node_budgets=[info['node_budget'] for info in node_draws
        if type(info.get('node_budget')) is int and info['node_budget']>0]
    return dict(accepted_draws=len(accepted_draws),counted_draws=len(counted),
        unavailable_or_invalid_draws=len(accepted_draws)-len(counted),complete_coverage=len(counted)==len(accepted_draws),
        counts={name:sum(info[name] for info in counted) if counted else None for name in fields},
        budgets=[dict(ray_budget_per_draw=ray,triangle_budget_per_call=tri,hit_budget_per_call=hit) for ray,tri,hit in budgets],
        node_coverage=dict(accepted_draws=len(accepted_draws),counted_draws=len(node_draws),
            unavailable_or_invalid_draws=len(accepted_draws)-len(node_draws),
            complete_coverage=bool(accepted_draws) and len(node_draws)==len(accepted_draws),
            node_tests=sum(info['node_tests'] for info in node_draws) if node_draws else None,
            budget_counted_draws=len(node_budgets),budget_complete_coverage=bool(accepted_draws) and len(node_budgets)==len(accepted_draws),
            budgets=[dict(node_budget_per_recovered_shadow_call=value) for value in sorted(set(node_budgets))],
            scope='ABI2 valid accepted BVH node visits only; legacy full-scan node telemetry is unknown, not zero; node visits are not triangle tests or hardware queries'),
        scope='valid supported/enabled accepted RGB draws only; failed-draw counters excluded; unknown is not zero',
        cost_scope='software attempts/triangle tests/hits reported separately; aggregate_optical ray_queries and shadow_queries remain hardware-only counts')


def summarize_main_precision(accepted_draws):
    """Keep bounded main recovery work distinct from shadows and hardware."""
    counted=[info for info in accepted_draws if isinstance(info,dict) and info.get('precision_abi_version')==1
        and all(info.get(name)==1 for name in ('supported','enabled','valid')) and info.get('error_flags')==0]
    fields=('requests','queries','nodes','triangle_tests','hits','budget_failures','ambiguous_failures','paths_completed')
    budgets=sorted({(info['request_budget'],info['query_budget'],info['node_budget'],info['triangle_budget'],info['path_query_budget']) for info in counted})
    return dict(accepted_draws=len(accepted_draws),counted_draws=len(counted),
        unavailable_or_invalid_draws=len(accepted_draws)-len(counted),complete_coverage=len(counted)==len(accepted_draws),
        counts={name:sum(info[name] for info in counted) if counted else None for name in fields},
        budgets=[dict(request_budget_per_draw=request,query_budget_per_draw=query,node_budget_per_nearest_query=node,
            triangle_budget_per_nearest_query=tri,path_query_budget_per_sample=path) for request,query,node,tri,path in budgets],
        scope='valid supported/enabled accepted RGB draws only; failed-draw counters excluded; unknown is not zero',
        cost_scope='requests are activations, not sample counts; paths_completed are finite terminal recovery samples; software nearest queries/nodes/triangle tests are separate from shadow recovery and aggregate_optical hardware ray_queries/shadow_queries')


def checked_status(owner):
    device = device_evidence(owner)
    optical = device.get('resident_dielectric_info') or {}
    if optical.get('fatal_flags') != 0 or device.get('validation_errors') != 0 or device.get('validation_warnings') != 0:
        raise RuntimeError('fatal optical/validation status; reject B2 output')
    return device


def checked_close(owner):
    closed = device_evidence(owner)
    for key in ('validation_errors','validation_warnings','live_contexts','live_resources','live_frames'):
        if closed.get(key) != 0:raise RuntimeError(f'nonzero closed device {key}')
    telemetry = closed.get('resident_telemetry')
    if not telemetry or telemetry.get('allocation_count')!=telemetry.get('free_count') or telemetry.get('allocation_count') is None:
        raise RuntimeError('resident allocation/free telemetry missing or unbalanced after close')
    for key in ('device_local_bytes_current','host_visible_bytes_current'):
        if telemetry.get(key)!=0:raise RuntimeError('nonzero closed resident memory telemetry '+key)
    return closed


def fixture(case,root,protocol,hdr):
    if case == 'film_frame0':
        scene,poses = demo_scene(root)
        frame,camera = demo_exposure(scene,poses,0,fps=30,total_frames=300,width=960,height=540)
        environment = RadianceEnvironment(str(hdr.resolve()),hashlib.sha256(hdr.read_bytes()).hexdigest(),strength=.075,yaw_degrees=25.,face_size=128)
        studio = StudioLighting(center_m=(0.,0.,-3.),scale_m=1.2,panel_strength=.8,environment_radiance=.35,environment_map=environment)
        masks = {'whole_object':film_object_roi(camera)}
        for name,bounds in protocol['scenes'][case]['highlight_rois_xyxy'].items():
            masks[name] = rectangle_roi(960,540,bounds)
        masks['all_highlights'] = masks['water_panel']|masks['glass_panel']
        for name,bounds in protocol['scenes'][case]['detail_display_rois_xyxy'].items():
            masks[name+'_display_detail'] = rectangle_roi(960,540,bounds)
        return scene,poses,frame,camera,studio,masks,1.5,'pbr-neutral',None
    parameters = None
    if case == 'detail_glass_checker':
        scene = detail_scene(root);frame,camera = detail_exposure(scene)
        masks = {'detail':rectangle_roi(camera.width,camera.height,protocol['scenes'][case]['roi_xyxy'])}
    else:
        scene,parameters = (opaque_edge(root) if case=='opaque_slanted_edge' else absorbing_prism(root))
        frame,camera = quality_exposure(scene,width=96,height=64,parameters=parameters)
        # Full controlled image is compact and retains all endpoint/row values.
        masks = {'control':np.ones((64,96),dtype=bool)}
    return scene,None,frame,camera,StudioLighting(environment_radiance=.5,panel_strength=0.),masks,1.,'clip',parameters


def backend(args,protocol,studio,exposure,transform,seed):
    return NativeBackend(library_path=args.library,shader_directory=args.shader_directory or args.library.parent,
        resident=True,shadow_mode='ray_query',linear_output=True,device_index=args.device_index,validation=True,
        dielectric_mode='smooth',dielectric_accumulation=True,dielectric_guides=True,
        dielectric_camera_samples=protocol['camera_samples'],dielectric_samples=protocol['fresnel_paths'],
        dielectric_max_events=protocol['max_events'],dielectric_smooth_normals=protocol['smooth_normals'],dielectric_seed=seed,
        studio=studio,exposure=exposure,display_transform=transform)


def capture_batches(owner,frame,camera,batches,store,tag,*,reference=False,hash_each_batch=False):
    first = None;half = None
    precision_draws = [];main_precision_draws = []
    counters = {name:0 for name in ('paths','ray_queries','shadow_queries','boundary_events','shadow_boundary_events','event_limit_terminations','shadow_event_limit_terminations','normal_fallbacks')}
    capture_seconds = 0.
    signature = state_digest(frame,camera)
    for index in range(batches):
        store.check(1024*1024)
        started = time.perf_counter()
        native_capture_returned = False
        try:
            capture = owner.capture(frame,CaptureRequest(camera,RenderPath.RASTER,(Channel.RGB,)))
            native_capture_returned = True
            device = checked_status(owner)
        except BaseException as error:
            failure = dict(tag=tag,batch_index=index,frame_key=asdict(frame.key),time_s=frame.time_s,
                state_sha256=signature,camera=asdict(camera),scene_frame=asdict(frame),exception=repr(error),rgb_published=False,
                rgb_publication_scope='B2 consumer accepted output/evidence only',native_capture_returned=native_capture_returned,
                failure_stage='status_guard' if native_capture_returned else 'native_capture')
            try:failure['device']=device_evidence(owner)
            except BaseException as diagnostic_error:failure['diagnostic_error']=repr(diagnostic_error)
            try:
                owner.read_linear_mean();failure['old_mean_readable_after_rejection']=True
            except BaseException as read_error:
                failure['old_mean_readable_after_rejection']=False;failure['mean_rejection']=repr(read_error)
            try:store.append('capture-failures.jsonl',failure)
            except BaseException:pass
            raise
        status = device['resident_dielectric_info']
        precision = device.get('resident_dielectric_shadow_precision_info')
        precision_draws.append(precision)
        main_precision = device.get('resident_dielectric_main_precision_info')
        main_precision_draws.append(main_precision)
        elapsed = time.perf_counter()-started;capture_seconds += elapsed
        for name in counters:counters[name] += status[name]
        batch_receipt = dict(tag=tag,batch_index=index,frame_key=asdict(frame.key),time_s=frame.time_s,
            state_sha256=signature,capture_seconds=elapsed,
            display_rgb_sha256=hashlib.sha256(capture.planes[0].data).hexdigest(),
            optical={key:status.get(key) for key in ('fatal_flags','paths','ray_queries','shadow_queries','boundary_events','shadow_boundary_events','event_limit_terminations','shadow_event_limit_terminations','normal_fallbacks')},
            shadow_precision=precision,main_precision=main_precision)
        if hash_each_batch:
            batch_receipt.update(raw_hdr_sha256=hashlib.sha256(owner.read_linear_batch()['data']).hexdigest(),
                mean_hdr_sha256=hashlib.sha256(owner.read_linear_mean()['data']).hexdigest())
        store.append('batches.jsonl',batch_receipt)
        if index == 0:
            rgb = owner.read_linear_batch();guides = owner.read_denoising_guides(accumulated=False)
            rgba,packed = paired_readback(rgb,guides,frame,camera,history_batches=1,accumulated=False)
            first = (rgba.copy(),packed.copy(),without_data(rgb),without_data(guides))
        if reference and index+1 == batches//2:
            rgb = owner.read_linear_mean();guides = owner.read_denoising_guides(accumulated=True)
            half,_ = paired_readback(rgb,guides,frame,camera,history_batches=index+1,accumulated=True)
            half = half.copy()
    rgb = owner.read_linear_mean();guides = owner.read_denoising_guides(accumulated=True)
    rgba,packed = paired_readback(rgb,guides,frame,camera,history_batches=batches,accumulated=True)
    return dict(raw=first[0],raw_guides=first[1],raw_metadata=first[2],raw_guide_metadata=first[3],
        mean=rgba.copy(),mean_guides=packed.copy(),mean_metadata=without_data(rgb),mean_guide_metadata=without_data(guides),
        half_reference=half,state_sha256=signature,device=device,aggregate_optical=counters,capture_seconds=capture_seconds,
        accepted_shadow_precision=precision_draws,aggregate_shadow_precision=summarize_shadow_precision(precision_draws),
        accepted_main_precision=main_precision_draws,aggregate_main_precision=summarize_main_precision(main_precision_draws))


def save_complete(store,prefix,values,filtered,exposure,transform):
    archive = store.npz(prefix+'-complete.npz',raw=values['raw'],mean=values['mean'],denoised=filtered,
        raw_guides=values['raw_guides'],mean_guides=values['mean_guides'])
    images = {}
    for name,image in (('raw',values['raw'][...,:3]),('mean',values['mean'][...,:3]),('denoised',filtered)):
        images[name] = store.write(prefix+'-'+name+'.png',png_bytes(image,exposure,transform))
    return dict(complete=archive,png=images)


def pilot_representative(store,prefix,values,filtered,exposure,transform):
    """Pilot retains PNG/hash diagnostics, measures the large archive in RAM."""
    images = {}
    for name,image in (('raw',values['raw'][...,:3]),('mean',values['mean'][...,:3]),('denoised',filtered)):
        images[name] = store.write(prefix+'-'+name+'.png',png_bytes(image,exposure,transform))
    arrays = dict(raw=values['raw'],mean=values['mean'],denoised=filtered,
        raw_guides=values['raw_guides'],mean_guides=values['mean_guides'])
    stream = BytesIO();np.savez_compressed(stream,**arrays)
    combined_bytes = len(stream.getbuffer())
    individual = {}
    for name,array in arrays.items():
        stream = BytesIO();np.savez_compressed(stream,**{name:array})
        individual[name] = len(stream.getbuffer())
    return dict(png=images,complete_archive_saved=False,linear_hdr_saved=False,guide_arrays_saved=False,
        complete_archive_compressed_bytes=combined_bytes,
        individual_compressed_bytes=individual,reason='full lossless package exceeds10MiB pilot cap; original storage-failure evidence preserved; formal storage budget is separately declared')


def static_capture(args,protocol,store,oidn):
    cases = ['film_frame0'] if args.pilot else args.scenes.split(',')
    result = dict(schema='phymeo-b2-static-v1',pilot=args.pilot,cases={})
    for case in cases:
        if case not in protocol['scenes']:raise ValueError('scene not in predeclared protocol: '+case)
        scene,_,frame,camera,studio,masks,exposure,transform,parameters = fixture(case,store.root/'assets'/case,protocol,args.hdr)
        union = np.logical_or.reduce(list(masks.values()));indices = np.flatnonzero(union).astype('<u4')
        store.npz(case+'-roi-masks.npz',indices=indices,**masks)
        case_result = dict(camera=asdict(camera),frame=asdict(frame),parameters=parameters,scene=asdict(scene),
            exposure=exposure,display_transform=transform,roi_pixels=len(indices),measurements=[],references=[])
        groups = ((False,protocol['seeds'][:1]),) if args.pilot else ((False,protocol['seeds']),(True,protocol['reference_seeds']))
        for reference,seeds in groups:
            total = None
            for seed in seeds:
                batches = protocol['reference_batches'] if reference else protocol['uniform_batches']
                tag = f'{case}-'+('reference' if reference else 'measure')+f'-seed-{seed}'
                with closing(backend(args,protocol,studio,exposure,transform,seed).open_scene(scene)) as owner:
                    values = capture_batches(owner,frame,camera,batches,store,tag,reference=reference,hash_each_batch=args.pilot)
                    rgb = values['mean'][...,:3]
                    flat = lambda image:image.reshape(-1,image.shape[-1])[indices]
                    if reference:
                        arrays = dict(reference=flat(rgb),half_reference=flat(values['half_reference'][...,:3]),mean_guides=flat(values['mean_guides']))
                        total = rgb.astype(np.float64) if total is None else total+rgb
                        denoised = None;filter_metadata = None
                    else:
                        packed = values['mean_guides']
                        filtered = oidn.denoise(rgb,albedo=packed[...,:3],normal=packed[...,4:7],strength=args.denoise_strength)
                        denoised = filtered.rgb;filter_metadata = filtered.metadata
                        arrays = dict(raw=flat(values['raw'][...,:3]),mean=flat(rgb),denoised=flat(denoised),
                            raw_guides=flat(values['raw_guides']),mean_guides=flat(packed))
                    # A pilot keeps display PNGs and hashes only. Its measured
                    # full archive is not persisted under the10MiB pilot cap.
                    receipt = (dict(source='pilot PNG/hash diagnostics only; no reconstructable ROI/HDR sample archive',roi_float_samples_saved=False) if args.pilot
                               else store.npz(tag+'-roi.npz',**arrays))
                    metadata = {key:values[key] for key in ('raw_metadata','raw_guide_metadata','mean_metadata','mean_guide_metadata','state_sha256','device','aggregate_optical','aggregate_shadow_precision','aggregate_main_precision','capture_seconds')}
                    metadata.update(seed=seed,batches=batches,roi=receipt,oidn=filter_metadata,
                        full_hdr_sha256={name:hashlib.sha256(values[name].tobytes()).hexdigest() for name in ('raw','mean','raw_guides','mean_guides')})
                    if not reference and seed==protocol['seeds'][0]:
                        metadata['representative'] = (pilot_representative(store,tag,values,denoised,exposure,transform) if args.pilot
                            else save_complete(store,tag,values,denoised,exposure,transform))
                    if reference and seed==protocol['reference_seeds'][0]:
                        metadata['representative'] = store.npz(tag+'-complete.npz',reference=rgb,mean_guides=values['mean_guides'])
                metadata['closed_device'] = checked_close(owner)
                case_result['references' if reference else 'measurements'].append(metadata)
                # Persist each accepted seed rather than losing its metadata if
                # a later scene fails. No large arrays are embedded in JSON.
                store.json(tag+'-metadata.json',metadata)
                print(json.dumps(dict(case=case,reference=reference,seed=seed,batches=batches)),flush=True)
            if reference:
                mean_reference = (total/len(seeds)).astype('<f4')
                case_result['reference_average'] = store.npz(case+'-reference-average.npz',rgb=mean_reference)
                store.write(case+'-reference-average.png',png_bytes(mean_reference,exposure,transform))
        result['cases'][case] = case_result
        store.json(case+'-captures.json',case_result)
    store.json('static-captures.json',result)


def film_capture(args,protocol,store,oidn):
    scene,poses,_,_,studio,_,exposure,transform,_ = fixture('film_frame0',store.root/'assets/film_frame0',protocol,args.hdr)
    encoders = {};logs = {};frames = [];precision_draws = [];main_precision_draws = []
    names = ('raw','mean','denoised')
    try:
        for name in names:
            target = store.root/f'b2-{name}-10s.mp4'
            if target.exists():raise FileExistsError(target)
            logs[name] = (store.root/f'encoder-{name}.log').open('wb')
            command = ['ffmpeg','-hide_banner','-loglevel','warning','-y','-f','rawvideo','-pix_fmt','rgb24',
                '-s','960x540','-r','30','-i','pipe:0','-an','-c:v','libx264','-preset','medium','-crf','18',
                '-threads','1','-pix_fmt','yuv420p','-frames:v','300','-movflags','+faststart',str(target)]
            encoders[name] = subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=logs[name])
        with closing(backend(args,protocol,studio,exposure,transform,protocol['seeds'][0]).open_scene(scene)) as owner:
            for index in range(300):
                frame,camera = demo_exposure(scene,poses,index,fps=30,total_frames=300,width=960,height=540)
                values = capture_batches(owner,frame,camera,protocol['uniform_batches'],store,f'film-{index:04d}')
                packed = values['mean_guides']
                filtered = oidn.denoise(values['mean'][...,:3],albedo=packed[...,:3],normal=packed[...,4:7],strength=args.denoise_strength)
                images = dict(raw=values['raw'][...,:3],mean=values['mean'][...,:3],denoised=filtered.rgb)
                for name,image in images.items():
                    encoders[name].stdin.write(encode_linear_image(image,exposure=exposure,display_transform=transform))
                receipt = dict(frame=index,time_s=frame.time_s,state_sha256=values['state_sha256'],batches=protocol['uniform_batches'],
                    raw_metadata=values['raw_metadata'],mean_metadata=values['mean_metadata'],guide_metadata=values['mean_guide_metadata'],
                    source_float_sha256={name:hashlib.sha256(image.tobytes()).hexdigest() for name,image in images.items()},
                    oidn=filtered.metadata,optical=values['device']['resident_dielectric_info'],aggregate_optical=values['aggregate_optical'],
                    aggregate_shadow_precision=values['aggregate_shadow_precision'],aggregate_main_precision=values['aggregate_main_precision'],
                    capture_seconds=values['capture_seconds'])
                if index in (0,150,299):receipt['representative']=save_complete(store,f'film-{index:04d}',values,filtered.rgb,exposure,transform)
                store.append('film-frames.jsonl',receipt);frames.append(receipt)
                precision_draws.extend(values['accepted_shadow_precision'])
                main_precision_draws.extend(values['accepted_main_precision'])
                store.check(1024*1024)
                if index%30==0:print(json.dumps(dict(completed_output_frames=index+1,actual_subcaptures=(index+1)*protocol['uniform_batches'])),flush=True)
        closed = checked_close(owner)
        for name,encoder in encoders.items():
            encoder.stdin.close()
            if encoder.wait()!=0:raise RuntimeError('ffmpeg failed: '+name)
    finally:
        for encoder in encoders.values():
            if encoder.poll() is None:encoder.kill();encoder.wait()
        for log in logs.values():log.close()
    movies = {}
    for name in names:
        movie = store.root/f'b2-{name}-10s.mp4'
        subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(movie),'-f','null','-'],check=True)
        probe = json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','stream=width,height,nb_frames,r_frame_rate:format=duration,size','-of','json',str(movie)]))
        if int(probe['streams'][0]['nb_frames']) != 300 or abs(float(probe['format']['duration'])-10.)>1e-5:
            raise RuntimeError('film output frame count/duration mismatch')
        movies[name] = dict(path=str(movie),sha256=hashlib.sha256(movie.read_bytes()).hexdigest(),ffprobe=probe)
    store.json('film-evidence.json',dict(schema='phymeo-b2-film-v1',output_frames=300,actual_subcaptures=300*protocol['uniform_batches'],
        independent_batches_per_timepoint=protocol['uniform_batches'],cross_timepoint_accumulation=False,movies=movies,
        raw_source='first independent batch at each unchanged physical timepoint',mean_source='native GPU independent-batch mean',
        denoised_source=f'real full OIDN CPU RT HDR executed with same-sample mean guides, then one global FP32 blend strength{args.denoise_strength:g} against native mean before exposure; no temporal history',
        denoised_strength_requested=args.denoise_strength,denoised_strength_float32=frames[0]['oidn']['strength'],
        display='existing package transform once, exposure1.5 PBR-neutral then sRGB for all three',closed_device=closed,
        aggregate_optical={name:sum(row['aggregate_optical'][name] for row in frames) for name in frames[0]['aggregate_optical']},
        aggregate_shadow_precision=summarize_shadow_precision(precision_draws),
        aggregate_main_precision=summarize_main_precision(main_precision_draws),
        total_capture_seconds=sum(row['capture_seconds'] for row in frames),total_oidn_seconds=sum(row['oidn']['wall_seconds'] for row in frames),
        sensor_scope='unchanged pixel-center first geometry boundary; guides do not replace sensor labels'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library',type=Path,required=True)
    parser.add_argument('--shader-directory',type=Path)
    parser.add_argument('--oidn-library',type=Path,required=True)
    parser.add_argument('--protocol',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--mode',choices=('static','film'),required=True)
    parser.add_argument('--pilot',action='store_true',help='static frame0/seed0/eight-batch plumbing and compressed-size diagnostic only; cannot pass final gates')
    parser.add_argument('--storage-budget-mib',type=int,default=768,help='formal B2 result budget approved independently of sampling; pilot remains10MiB')
    parser.add_argument('--denoise-strength',type=float,default=1.,help='global scene-linear FP32 weight of real full OIDN output; default1 preserves full-filter behavior')
    parser.add_argument('--scenes',default='film_frame0,opaque_slanted_edge,transparent_slanted_edge,detail_glass_checker')
    parser.add_argument('--device-index',type=int,default=1)
    parser.add_argument('--hdr',type=Path,default=Path(__file__).parent/'materials/university_workshop_1k.hdr')
    args = parser.parse_args()
    if args.pilot and args.mode!='static':parser.error('pilot is a static-only diagnostic')
    if not 1<=args.storage_budget_mib<=768:parser.error('storage-budget-mib must be within the authorized1..768MiB')
    if not math.isfinite(args.denoise_strength) or not 0<=args.denoise_strength<=1 or (args.denoise_strength>0 and np.float32(args.denoise_strength)==0):
        parser.error('denoise-strength must be finite in[0,1] and not quantize positive weight to zero')
    protocol = json.loads(args.protocol.read_text())
    validate_protocol(protocol)
    identity = native_product_identity(args.library,args.shader_directory or args.library.parent)
    maximum_bytes = (10 if args.pilot else args.storage_budget_mib)*1024*1024
    store = CompactStore(args.output,maximum_bytes=maximum_bytes)
    started = time.perf_counter()
    prefix = args.mode+'-run'
    store.json(prefix+'-configuration.json',dict(protocol=protocol,protocol_sha256=hashlib.sha256(args.protocol.read_bytes()).hexdigest(),
        native_binary=identity,driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        oidn_strength_requested=args.denoise_strength,oidn_strength_float32=float(np.float32(args.denoise_strength)),
        denoising_pipeline='real full OIDN RT then one global FP32 mix with native mean before fixed exposure; no spatial ROI mask or temporal history',
        retention=('pilot display PNGs and full-image hashes only; no reconstructable HDR/guide/ROI arrays; complete package measured in RAM, not saved' if args.pilot else
            'all frozen static ROI floats; measurement seed0/reference seed113 and film0/150/299 complete; other film frames retain every batch state/hash/counters; compressed in RAM before bounded write'),
        maximum_new_bytes=maximum_bytes,minimum_free_bytes=100*1024*1024))
    try:
        with OIDNDenoiser(args.oidn_library) as oidn:
            if args.mode=='static':static_capture(args,protocol,store,oidn)
            else:film_capture(args,protocol,store,oidn)
        if native_product_identity(args.library,args.shader_directory or args.library.parent)!=identity:
            raise RuntimeError('render product changed while capturing; result rejected')
        store.json(prefix+'-complete.json',dict(completed=True,wall_seconds=time.perf_counter()-started,native_binary=identity,storage=store.check()))
    except BaseException as error:
        # Small best-effort failure record; storage failure is allowed to leave
        # only the existing append-only receipts rather than deleting evidence.
        try:store.json(prefix+'-failure.json',dict(exception=repr(error),completed=False,native_binary=identity))
        except BaseException:pass
        raise


if __name__=='__main__':main()
