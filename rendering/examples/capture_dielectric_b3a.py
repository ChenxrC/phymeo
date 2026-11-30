"""Frozen B3A off/on acquisition. Run only with the assigned GPU slot.

CPU reference and preflight modes initialize no renderer. No OIDN or display
postblur participates in this comparator. Every moving timestamp has its own
eight-batch accumulation; measured/reference seeds each open a real new owner.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from phymeo_rendering.backends.native import NativeBackend
from phymeo_rendering.environment import RadianceEnvironment
from phymeo_rendering.outputs import Channel
from phymeo_rendering.pipeline import CaptureRequest,RenderPath
from phymeo_rendering.studio import StudioLighting
from _dielectric_b2_io import CompactStore,state_digest,without_data
from capture_dielectric_b2 import checked_status,checked_close,png_bytes,summarize_shadow_precision,summarize_main_precision
from _dielectric_b3a_scene import fixture,controlled_film_scene
from _dielectric_b3a_reference import validate_protocol,pixel_reference
from _dielectric_b3a_accel import load_accelerator,verify_accelerator
from _dielectric_b3a_motion_input import load_motion_reference
from film_native_dielectric import demo_exposure,native_product_identity


def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_product_preflight(args):
    """Hash the immutable product, its source snapshot, and actual consumers."""
    if args.manifest is None:raise ValueError('formal native acquisition requires explicit frozen source/product manifest')
    manifest=read_json(args.manifest);records=[]
    files=manifest.get('files',[]);sources=manifest.get('source_files',manifest.get('sources',[]))
    if not files or not sources:raise ValueError('source/product manifest lacks actual files')
    for kind,items in (('runtime',files),('source',sources)):
        for entry in items:
            for key in (('path','original_path') if kind=='source' else ('path',)):
                path=Path(entry[key]);actual=digest(path)
                if actual!=entry['sha256']:raise ValueError('frozen/active hash differs: '+str(path))
                records.append(dict(kind=kind,path=str(path.resolve()),sha256=actual))
    actual_runtime={str(args.library.resolve()),*(str(path.resolve()) for path in (args.shader_directory or args.library.parent).glob('*.spv'))}
    declared_runtime={str(Path(item['path']).resolve()) for item in files}
    if actual_runtime!=declared_runtime:raise ValueError('manifest runtime set differs from exact DLL plus all shader files')
    examples=Path(__file__).parent
    consumers=('capture_dielectric_b3a.py','_dielectric_b3a_scene.py','_dielectric_b3a_reference.py','_dielectric_b3a_accel.py','_dielectric_b3a_motion_input.py',
        '_dielectric_b2_io.py','capture_dielectric_b2.py','_dielectric_b2_scene.py','_dielectric_scene.py',
        '_dielectric_quality_scene.py','_dielectric_quality.py','film_native_dielectric.py','_panda_scene.py')
    records.extend(dict(kind='consumer',path=str((examples/name).resolve()),sha256=digest(examples/name)) for name in consumers)
    return dict(manifest_path=str(args.manifest.resolve()),manifest_sha256=digest(args.manifest),files=records)


def input_identity(scene,studio):
    paths={Path(mesh.uri) for mesh in scene.meshes}
    for material in scene.materials:
        for field in ('base_color_map','normal_map','roughness_map'):
            image=getattr(material,field,None)
            if image is not None:
                image=getattr(image,'image',image);paths.add(Path(image.uri))
    if studio.environment_map is not None:paths.add(Path(studio.environment_map.uri))
    return dict(scene=asdict(scene),studio=asdict(studio),files=[dict(path=str(path.resolve()),bytes=path.stat().st_size,sha256=digest(path)) for path in sorted(paths)])


def merge_precision(summaries):
    """Merge declared valid accepted-draw totals; unknown never becomes zero."""
    if not summaries:raise ValueError('cannot summarize no accepted exposures')
    counts={name:sum(item['counts'][name] for item in summaries if item['counts'][name] is not None)
        if any(item['counts'][name] is not None for item in summaries) else None for name in summaries[0]['counts']}
    result={key:sum(item[key] for item in summaries) for key in ('accepted_draws','counted_draws','unavailable_or_invalid_draws')}
    result.update(counts=counts,complete_coverage=all(item['complete_coverage'] for item in summaries),
        budgets=[json.loads(text) for text in sorted({json.dumps(b,sort_keys=True) for item in summaries for b in item['budgets']})],
        scope=summaries[0]['scope'],cost_scope=summaries[0]['cost_scope'])
    if 'node_coverage' in summaries[0]:
        nodes=[item['node_coverage'] for item in summaries]
        result['node_coverage']={key:sum(item[key] for item in nodes) for key in ('accepted_draws','counted_draws','unavailable_or_invalid_draws','budget_counted_draws')}
        result['node_coverage'].update(node_tests=sum(item['node_tests'] for item in nodes if item['node_tests'] is not None) if any(item['node_tests'] is not None for item in nodes) else None,
            complete_coverage=all(item['complete_coverage'] for item in nodes),budget_complete_coverage=all(item['budget_complete_coverage'] for item in nodes),
            budgets=[json.loads(text) for text in sorted({json.dumps(b,sort_keys=True) for item in nodes for b in item['budgets']})],scope=nodes[0]['scope'])
    return result


def summarize_microfacet(accepted_draws):
    """Model nulls are distinct from numerical failure and from ray cost."""
    fields=('rough_events','null_events')
    valid=[item for item in accepted_draws if isinstance(item,dict) and item.get('microfacet_abi_version')==1
        and all(item.get(key)==1 for key in ('supported','enabled','valid')) and item.get('numerical_failure')==0
        and all(type(item.get(key)) is int and item[key]>=0 for key in fields)]
    return dict(accepted_draws=len(accepted_draws),counted_draws=len(valid),unavailable_or_invalid_draws=len(accepted_draws)-len(valid),
        complete_coverage=len(valid)==len(accepted_draws),counts={key:sum(item[key] for item in valid) if valid else None for key in fields},budgets=[],
        scope='valid enabled accepted GGX last-draw counters only; failed-draw counters excluded; numerical_failure is a fatal flag, not a count; unknown is not zero',
        cost_scope='rough_events are actual nonzero-r interface samples; null_events are supported model zero-contribution terminals, not absorption or numerical errors, and neither is a hardware ray-query cost')


_FOOTPRINT_COUNTS=('rough_interfaces','rough_latent_evaluations','rough_fallbacks',
    'field_k4','field_k16','field_k64','field_full_period','environment_calls',
    'environment_taps','environment_fallbacks','rough_jvp_evaluations')


def checked_footprint_status(info):
    """Never accept a footprint overflow merely because an old global getter is clean."""
    if isinstance(info,dict) and (info.get('counter_overflow') is True
            or isinstance(info.get('fatal_flags'),int) and info['fatal_flags']!=0):
        raise RuntimeError('native footprint fatal/overflow rejects this draw and all its counters')


def _decoded_footprint_lod(value,bits):
    import math
    import struct
    if type(bits) is not int or not 0<=bits<=0x7f7fffff or type(value) not in (int,float):return None
    decoded=struct.unpack('<f',struct.pack('<I',bits))[0]
    if not math.isfinite(value) or value!=decoded:return None
    return decoded,bits


def _unique_observations(items):
    return [json.loads(text) for text in sorted({json.dumps(item,sort_keys=True) for item in items})]


def summarize_footprint(accepted_draws):
    """Sum only complete valid last-draw work; maximum LOD is not an operation count."""
    valid=[item for item in accepted_draws if isinstance(item,dict) and type(item.get('footprint_abi_version')) is int and item['footprint_abi_version']==1
        and type(item.get('status_layout_abi')) is int and item['status_layout_abi']==5
        and all(type(item.get(key)) in (int,bool) and item[key]==1 for key in ('supported','enabled','valid'))
        and item.get('counters_valid') is True and item.get('fatal_flags')==0 and item.get('counter_overflow') is False
        and isinstance(item.get('counts'),dict) and all(type(item['counts'].get(key)) is int
            and 0<=item['counts'][key]<=0xffffffffffffffff for key in _FOOTPRINT_COUNTS)]
    environment=[item for item in valid if item['counts']['environment_calls']>0]
    lods=[value for item in environment if (value:=_decoded_footprint_lod(item.get('max_environment_lod'),item.get('max_environment_lod_bits'))) is not None]
    maximum=max(lods,key=lambda value:value[0]) if lods else (None,None)
    return dict(accepted_draws=len(accepted_draws),counted_draws=len(valid),unavailable_or_invalid_draws=len(accepted_draws)-len(valid),
        complete_coverage=bool(accepted_draws) and len(valid)==len(accepted_draws),
        counts={key:sum(item['counts'][key] for item in valid) if valid else None for key in _FOOTPRINT_COUNTS},budgets=[],
        counts_units_observations=_unique_observations(item.get('counts_units') for item in valid),
        configurations=_unique_observations({key:item.get(key) for key in ('status_layout_abi','field_samples','max_anisotropy','derivative_method')} for item in valid),
        max_environment_lod=maximum[0],max_environment_lod_bits=maximum[1],
        max_environment_lod_coverage=dict(accepted_draws=len(accepted_draws),counted_draws=len(lods),
            valid_draws_without_environment_calls=len(valid)-len(environment),
            unavailable_or_invalid_draws=len(accepted_draws)-len(valid)+len(environment)-len(lods),
            complete_coverage=bool(accepted_draws) and len(valid)==len(accepted_draws) and len(lods)==len(environment),
            scope='maximum over valid accepted draws with environment_calls>0, decoded from matching IEEE754 nonnegative finite float32 bits; zero calls has no LOD, not LOD0'),
        scope='ABI1/layout5 supported enabled valid counters_valid accepted RGB last-draw work only; failed-draw counters excluded; missing/disabled/invalid is unknown, not zero',
        cost_scope='field/rough helper/terminal/environment-sampler/texture-fetch operations are separate from hardware ray_queries and software precision nodes/triangles; field_full_period is a field_k64 subset, not additional nodes; resource upload bytes/calls are cold cumulative snapshots and are never summed per draw')


def merge_footprint(summaries):
    """Merge exposure costs while retaining a maximum and its independent coverage."""
    result=merge_precision(summaries)
    lods=[value for item in summaries if (value:=_decoded_footprint_lod(item.get('max_environment_lod'),item.get('max_environment_lod_bits'))) is not None]
    maximum=max(lods,key=lambda value:value[0]) if lods else (None,None)
    coverage=[item['max_environment_lod_coverage'] for item in summaries]
    result.update(max_environment_lod=maximum[0],max_environment_lod_bits=maximum[1],
        counts_units_observations=_unique_observations(unit for item in summaries for unit in item['counts_units_observations']),
        configurations=_unique_observations(config for item in summaries for config in item['configurations']))
    result['max_environment_lod_coverage']={key:sum(item[key] for item in coverage) for key in
        ('accepted_draws','counted_draws','valid_draws_without_environment_calls','unavailable_or_invalid_draws')}
    result['max_environment_lod_coverage'].update(complete_coverage=all(item['complete_coverage'] for item in coverage),scope=coverage[0]['scope'])
    return result


def paired_b3_readback(rgb,guides,frame,camera,*,history_batches,accumulated):
    """ABI2 null has its own coverage; never reinterpret it as absorption."""
    if guides.get('guides_abi_version')!=2:
        raise ValueError('B3 GGX requires explicit guide ABI2; old48B data is not a rough-path guide')
    if guides.get('format')!='DIELECTRIC_GUIDES64F32_LE' or guides.get('record_stride')!=64 or guides.get('row_stride')!=camera.width*64:
        raise ValueError('B3 guide ABI2 must use64-byte records')
    for key,value in dict(albedo_offset=0,coverage_offset=12,normal_offset=16,path_distance_offset=28,outcomes_offset=32,rough_events_offset=48,null_offset=48).items():
        if guides.get(key)!=value:raise ValueError('B3 guide offset differs: '+key)
    if tuple(guides.get('outcome_order',()))!=('environment','emitter','truncated','absorbed') or tuple(guides.get('rough_event_order',()))!=('null','reserved','reserved','reserved'):
        raise ValueError('B3 guide outcome semantics differ')
    for name,item in (('RGB',rgb),('guides',guides)):
        if (item.get('width'),item.get('height'))!=(camera.width,camera.height) or item.get('frame_key')!=asdict(frame.key) or item.get('time_s')!=frame.time_s:
            raise ValueError(name+' extent/frame/time differs from physical exposure')
        if item.get('batch_index')!=history_batches-1 or item.get('rgb_history_batches')!=history_batches:
            raise ValueError(name+' batch history differs')
    if rgb.get('format')!='RGBA32F_LE' or rgb.get('space')!='scene-linear-before-exposure':raise ValueError('RGB must be native scene-linear exposure-before RGBA32F')
    if rgb.get('batches')!=(history_batches if accumulated else 1) or guides.get('batches')!=(history_batches if accumulated else 1) or guides.get('accumulated') is not accumulated:
        raise ValueError('raw/mean requested batch count differs')
    if guides.get('clean_aux') is not False or guides.get('noisy') is not True:raise ValueError('rough guides must remain explicitly noisy')
    C=guides.get('camera_samples_per_batch');F=guides.get('fresnel_samples_per_camera')
    if C!=16 or F!=8:raise ValueError('rough guide sample budget differs from frozen16x8')
    expected=C*F*(history_batches if accumulated else 1)
    if guides.get('nominal_fresnel_paths_per_pixel')!=expected:
        raise ValueError('RGB/guide nominal paths differ')
    if (accumulated or 'nominal_fresnel_path_budget_per_pixel' in rgb) and rgb.get('nominal_fresnel_path_budget_per_pixel')!=expected:
        raise ValueError('RGB nominal accumulated/per-batch paths differ')
    if not accumulated and (rgb.get('camera_samples_per_pixel')!=C or rgb.get('fresnel_samples_per_camera')!=F):raise ValueError('raw RGB/guide per-batch budget differs')
    packed=np.frombuffer(guides['data'],'<f4')
    if packed.size!=camera.height*camera.width*16:raise ValueError('B3 guide byte count differs from64B ABI')
    packed=packed.reshape(camera.height,camera.width,16)
    if not np.isfinite(packed).all() or (packed[...,12]<0).any() or (packed[...,12]>1.00001).any() or np.any(packed[...,13:]!=0):
        raise ValueError('invalid rough null coverage or nonzero reserved guide values')
    if np.max(np.abs(packed[...,3]+packed[...,8:12].sum(axis=-1)+packed[...,12]-1.))>2e-4:
        raise ValueError('rough guide surface/outcomes/null do not partition samples')
    if (packed[...,:4]<0).any() or (packed[...,:4]>1.00001).any() or (abs(packed[...,4:7])>1.00001).any() or (packed[...,7:12]<0).any() or (packed[...,8:12]>1.00001).any():
        raise ValueError('rough guide ranges differ from noisy terminal means')
    rgba=np.frombuffer(rgb['data'],'<f4')
    if rgba.size!=camera.height*camera.width*4:raise ValueError('RGB byte count differs from camera extent')
    rgba=rgba.reshape(camera.height,camera.width,4)
    if not np.isfinite(rgba).all() or (rgba[...,:3]<0).any():raise ValueError('invalid native linear RGB values')
    return rgba,packed


def device_evidence(owner):
    """Preserve small public diagnostics, including new filtering/rough flags."""
    device=owner.diagnostics()['device'];result={}
    for key,value in device.items():
        if isinstance(value,(str,int,float,bool,type(None))):result[key]=value
        elif isinstance(value,dict):
            try:
                encoded=json.dumps(value)
                if len(encoded)<32768:result[key]=value
            except (TypeError,ValueError):pass
    return result


def backend(args,p,studio,seed,variant,*,camera_media=(),display_exposure=1.,transform='clip'):
    settings=p['variants'][variant]
    execution={}
    if getattr(args,'tile_size',None) is not None:
        execution['dielectric_tile_size']=args.tile_size
    if settings['texture_filtering']=='footprint' and getattr(args,'footprint_samples_per_submit',0):
        execution['dielectric_camera_samples_per_submit']=args.footprint_samples_per_submit
    return NativeBackend(library_path=args.library,shader_directory=args.shader_directory or args.library.parent,
        resident=True,shadow_mode='ray_query',linear_output=True,device_index=args.device_index,validation=True,
        dielectric_mode=p['dielectric_mode'],dielectric_accumulation=True,dielectric_guides=True,
        dielectric_adaptive=False,
        dielectric_camera_samples=p['camera_samples'],dielectric_samples=p['fresnel_paths'],dielectric_max_events=p['max_events'],
        dielectric_smooth_normals=p['smooth_normals'],dielectric_seed=seed,dielectric_camera_media=camera_media,
        texture_filtering=settings['texture_filtering'],texture_max_anisotropy=settings['texture_max_anisotropy'],
        studio=studio,exposure=display_exposure,display_transform=transform,**execution)


def record_rejection(owner,frame,camera,store,tag,index,error,*,returned,stage):
    failure=dict(tag=tag,batch_index=index,state_sha256=state_digest(frame,camera),frame=asdict(frame),camera=asdict(camera),
        exception=repr(error),native_capture_returned=returned,failure_stage=stage,
        rgb_published=False,rgb_publication_scope='B3 accepted consumer output/evidence only',counters_valid=False,
        counter_acceptance_scope='rejected draw is excluded from accepted B3 cost totals; native diagnostic fields retained verbatim')
    try:failure['device']=device_evidence(owner)
    except BaseException as error2:failure['diagnostic_error']=repr(error2)
    try:owner.read_linear_mean();failure['old_mean_readable_after_rejection']=True
    except BaseException as error2:failure.update(old_mean_readable_after_rejection=False,mean_rejection=repr(error2))
    store.append('failures.jsonl',failure)


def capture_batches(owner,frame,camera,n,store,tag,*,reference=False):
    first=None;half=None;draws=[];main_draws=[];microfacet_draws=[];footprint_draws=[];optical=[];elapsed=0.;readback_seconds=0.
    signature=state_digest(frame,camera)
    for index in range(n):
        store.check(1024*1024);start=time.perf_counter();returned=False;stage='native_capture'
        try:
            capture=owner.capture(frame,CaptureRequest(camera,RenderPath.RASTER,(Channel.RGB,)));returned=True
            capture_duration=time.perf_counter()-start;stage='status_guard'
            checked_status(owner)
            device=device_evidence(owner);stage='footprint_status_guard'
            checked_footprint_status(device.get('resident_footprint_info'))
        except BaseException as error:
            record_rejection(owner,frame,camera,store,tag,index,error,returned=returned,stage=stage);raise
        guard_duration=time.perf_counter()-start-capture_duration;elapsed+=capture_duration
        status=device['resident_dielectric_info'];optical.append(status)
        shadow=device.get('resident_dielectric_shadow_precision_info');draws.append(shadow)
        main=device.get('resident_dielectric_main_precision_info');main_draws.append(main)
        microfacet=device.get('resident_dielectric_microfacet_info');microfacet_draws.append(microfacet)
        footprint=device.get('resident_footprint_info');footprint_draws.append(footprint)
        row=dict(tag=tag,batch_index=index,state_sha256=signature,frame_key=asdict(frame.key),time_s=frame.time_s,
            capture_seconds=capture_duration,accepted_status_guard_seconds=guard_duration,optical=status,shadow_precision=shadow,main_precision=main,microfacet=microfacet,
            footprint=footprint,pixel_environment_resource=device.get('resident_environment_footprint_info'),
            display_sha256=hashlib.sha256(capture.planes[0].data).hexdigest(),validation_errors=device['validation_errors'],validation_warnings=device['validation_warnings'])
        if index==0 or reference and index+1==n//2 or index+1==n:
            read_start=time.perf_counter();accumulated=index!=0
            try:
                rgb=owner.read_linear_mean() if accumulated else owner.read_linear_batch()
                guides=owner.read_denoising_guides(accumulated=accumulated)
                rgba,packed=paired_b3_readback(rgb,guides,frame,camera,history_batches=index+1,accumulated=accumulated)
            except BaseException as error:
                record_rejection(owner,frame,camera,store,tag,index,error,returned=True,stage='readback_validation');raise
            read_duration=time.perf_counter()-read_start;readback_seconds+=read_duration;row['hdr_guide_readback_seconds']=read_duration
            row.update(hdr_sha256=hashlib.sha256(rgb['data']).hexdigest(),guides_sha256=hashlib.sha256(guides['data']).hexdigest())
            if index==0:first=(rgba.copy(),packed.copy(),without_data(rgb),without_data(guides))
            if reference and index+1==n//2:half=rgba.copy()
        store.append('batches.jsonl',row)
    # The last endpoint was read above; no capture or independent seed is added.
    additive=('paths','ray_queries','shadow_queries','boundary_events','shadow_boundary_events','event_limit_terminations',
              'shadow_event_limit_terminations','normal_fallbacks','reflections','transmissions','tir')
    totals={k:sum(item[k] for item in optical) if all(type(item.get(k)) is int for item in optical) else None for k in additive}
    return dict(raw=first[0],raw_guides=first[1],mean=rgba.copy(),mean_guides=packed.copy(),half_reference=half,
        raw_metadata=first[2],raw_guide_metadata=first[3],mean_metadata=without_data(rgb),mean_guide_metadata=without_data(guides),
        state_sha256=signature,device=device,actual_subcaptures=n,capture_seconds=elapsed,readback_seconds=readback_seconds,
        capture_time_scope='wall time of owner.capture calls; public capture includes native display/readback, not pure GPU timing; separate status/explicit HDR-guide reads and encoding',aggregate_optical=totals,
        aggregate_shadow_precision=summarize_shadow_precision(draws),aggregate_main_precision=summarize_main_precision(main_draws),
        aggregate_microfacet=summarize_microfacet(microfacet_draws),aggregate_footprint=summarize_footprint(footprint_draws))


def checked_owner_close(owner,store,tag):
    try:
        owner.close()
        closed=checked_close(owner)
    except BaseException as error:
        failure=dict(tag=tag,passed=False,exception=repr(error))
        try:failure['device']=device_evidence(owner)
        except BaseException as diagnostic_error:failure['diagnostic_error']=repr(diagnostic_error)
        store.append('closures.jsonl',failure);raise
    store.append('closures.jsonl',dict(tag=tag,passed=True,device=closed))
    return closed


def cpu_references(p,store,case_names,*,integrator=pixel_reference):
    report={}
    for case in case_names:
        if case in ('rough_quartet','geometric_edge'):continue
        _,_,camera,_,masks,extra=fixture(case,store.root/'assets'/case,p)
        indices=np.flatnonzero(np.logical_or.reduce(list(masks.values())))
        values={};work={}
        for level in ('coarse','fine'):
            axis=p['cpu_reference'][level+'_gauss_legendre_axis']
            work[level]={}
            values[level]=integrator(case,camera,extra,indices,axis=axis,work=work[level])
        reference=store.npz('cpu-reference/'+case+'.npz',indices=indices,**values)
        rms=float(np.sqrt(np.mean(values['fine']**2)));error=float(np.sqrt(np.mean((values['fine']-values['coarse'])**2)))
        ratio=error/rms if rms else (0. if error==0 else None)
        report[case]=dict(reference=reference,relative_rms_discrepancy=ratio,
            converged=ratio is not None and ratio<=p['cpu_reference']['convergence_rgb_rmse_relative_to_reference_rms_max'],
            identity=p['cases'][case]['reference'],camera=asdict(camera),no_native_calibration=True,analytic_work=work,
            slab_tail_policy='same finite32-event model; only omit remaining terms if conservative all-RGB sum bound<=1e-12, independent of native results')
        print(json.dumps(dict(cpu_reference=case,converged=report[case]['converged'],relative_rms_discrepancy=ratio)),flush=True)
    store.json('cpu-references.json',report)


def static_capture(args,p,store,case_names):
    result=dict(schema='phymeo-b3a-static-v1',cases={},complete=False)
    for case in case_names:
        scene,frame,camera,studio,masks,extra=fixture(case,store.root/'assets'/case,p)
        indices=np.flatnonzero(np.logical_or.reduce(list(masks.values())))
        masks_file=store.npz(case+'-masks.npz',indices=indices,**masks)
        case_result=dict(camera=asdict(camera),frame=asdict(frame),masks=masks_file,inputs=input_identity(scene,studio),variants={})
        for variant in ('off','on'):
            shots=[]
            for reference,seeds,n in ((False,p['seeds'],p['uniform_batches']),(True,p['reference_seeds'],p['reference_batches'])):
                for seed in seeds:
                    tag=f'{case}/{variant}/'+('ref-' if reference else 'seed-')+str(seed)
                    owner=None;begin=time.perf_counter()
                    try:
                        owner=backend(args,p,studio,seed,variant,camera_media=extra['camera_media']).open_scene(scene)
                        values=capture_batches(owner,frame,camera,n,store,tag,reference=reference)
                    finally:
                        if owner is not None:checked_owner_close(owner,store,tag)
                    arrays={key:values[key].reshape(-1,values[key].shape[-1])[indices] for key in
                        (('mean','half_reference','mean_guides') if reference else ('raw','mean','raw_guides','mean_guides'))}
                    roi=store.npz(tag+'-roi.npz',**arrays)
                    receipt={key:value for key,value in values.items() if not isinstance(value,np.ndarray)}
                    receipt.update(seed=seed,reference=reference,batches=n,variant=variant,roi=roi,wall_seconds=time.perf_counter()-begin)
                    if seed==(p['reference_seeds'][0] if reference else p['seeds'][0]):
                        selected={key:values[key] for key in (('mean','mean_guides') if reference else ('raw','mean','raw_guides','mean_guides'))}
                        receipt['representative']=store.npz(tag+'-complete.npz',**selected)
                        store.write(tag+'-mean.png',png_bytes(values['mean'][...,:3],1.,'clip'))
                    store.json(tag+'-metadata.json',receipt);shots.append(receipt)
                    print(json.dumps(dict(case=case,variant=variant,seed=seed,reference=reference,completed=True)),flush=True)
            case_result['variants'][variant]=shots
        result['cases'][case]=case_result;store.json(case+'-captures.json',case_result)
    result['complete']=case_names==list(p['cases'])
    store.json('static-captures.json',result)


def film_capture(args,p,store,*,short=False):
    scene,poses=controlled_film_scene(store.root/'assets'/'film')
    environment=RadianceEnvironment(str(args.hdr.resolve()),digest(args.hdr),strength=.075,yaw_degrees=25.,face_size=128)
    studio=StudioLighting(center_m=(0.,0.,-3.),scale_m=1.2,panel_strength=.8,environment_radiance=.35,environment_map=environment)
    selected=p['motion']['short_window_frames'] if short else range(300)
    summaries={}
    for variant in ('off','on'):
        owner=None;encoder=None;rows=[];log=None;begin=time.perf_counter()
        try:
            if not short:
                log=(store.root/('encoder-'+variant+'.log')).open('xb')
                command=['ffmpeg','-hide_banner','-loglevel','error','-f','rawvideo','-pixel_format','rgb24','-video_size','960x540','-framerate','30','-i','-',
                         '-an','-c:v','libx264','-preset','medium','-crf','16','-pix_fmt','yuv420p',str(store.root/('b3a-'+variant+'-10s.mp4'))]
                encoder=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=log)
            owner=backend(args,p,studio,0,variant,display_exposure=1.5,transform='pbr-neutral').open_scene(scene)
            for index in selected:
                frame,camera=demo_exposure(scene,poses,index,fps=30,total_frames=300,width=960,height=540)
                tag=f'film/{variant}/frame-{index:03d}'
                values=capture_batches(owner,frame,camera,8,store,tag)
                if encoder:encoder.stdin.write(__import__('phymeo_rendering.backends._sapien_pixels',fromlist=['encode_linear_image']).encode_linear_image(values['mean'][...,:3],exposure=1.5,display_transform='pbr-neutral'))
                receipt={key:value for key,value in values.items() if not isinstance(value,np.ndarray)}
                receipt.update(frame=index,time_s=frame.time_s,variant=variant,camera=asdict(camera),frame_key=asdict(frame.key))
                if index in p['motion']['hdr_representatives'] or short:
                    receipt['representative']=store.npz(tag+'-complete.npz',**{key:values[key] for key in ('raw','mean','raw_guides','mean_guides')})
                if index in p['motion']['png_contact_frames'] or short:
                    for stage in ('raw','mean'):store.write(tag+'-'+stage+'.png',png_bytes(values[stage][...,:3],1.5,'pbr-neutral'))
                store.append('film-frames.jsonl',receipt);rows.append(receipt)
                if index%30==0 or index in (48,58,85,152,299):print(json.dumps(dict(variant=variant,frame=index,accepted_frames=len(rows),capture_seconds=values['capture_seconds'])),flush=True)
                store.check(1024*1024)
            if encoder:
                encoder.stdin.close()
                if encoder.wait()!=0:raise RuntimeError('B3 encoder failed')
        finally:
            if owner is not None:checked_owner_close(owner,store,'film/'+variant)
            if encoder and encoder.poll() is None:
                if not encoder.stdin.closed:encoder.stdin.close()
                encoder.wait()
            if log:log.close()
        summaries[variant]=dict(accepted_frames=len(rows),actual_subcaptures=len(rows)*8,wall_seconds=time.perf_counter()-begin,
            aggregate_shadow_precision=merge_precision([r['aggregate_shadow_precision'] for r in rows]),
            aggregate_main_precision=merge_precision([r['aggregate_main_precision'] for r in rows]),
            aggregate_microfacet=merge_precision([r['aggregate_microfacet'] for r in rows]),
            aggregate_footprint=merge_footprint([r['aggregate_footprint'] for r in rows]),
            aggregate_optical={key:sum(r['aggregate_optical'][key] for r in rows) if all(r['aggregate_optical'][key] is not None for r in rows) else None for key in rows[0]['aggregate_optical']},
            inputs=input_identity(scene,studio),
            source='B3 controlled real UV/normal/roughness material scene on original B2 timestamps; native RGB, no postfilter/denoise',
            complete=not short and len(rows)==300,movie=str(store.root/('b3a-'+variant+'-10s.mp4')) if not short else None)
    store.json('short-evidence.json' if short else 'film-evidence.json',dict(variants=summaries,short=short,
        complete=not short and all(item['complete'] for item in summaries.values()),publication='requires full ffprobe/decode and independent audit before demo'))


def controlled_motion(args,p,store,*,integrator=pixel_reference,precomputed=None):
    """Eight matched-view controls per seed; physically different exposures."""
    cases=[name for name in p['cases'] if name not in ('rough_quartet','geometric_edge')]
    result=dict(schema='phymeo-b3a-controlled-motion-v1',cases={},actual_subcaptures=0,actual_owners=0,
                scope='controlled spatial filtering motion, not Q07 temporal history or pure adjacent-frame noise')
    for case in cases:
        scene,_,_,studio,masks,extra=fixture(case,store.root/'assets'/case,p)
        indices=np.flatnonzero(np.logical_or.reduce(list(masks.values())))
        shots=[]
        for variant in ('off','on'):
            for seed in p['seeds']:
                owner=None
                try:
                    owner=backend(args,p,studio,seed,variant,camera_media=extra['camera_media']).open_scene(scene)
                    result['actual_owners']+=1
                    for index in range(8):
                        _,frame,camera,_,_,current=fixture(case,store.root/'assets'/case,p,motion_index=index)
                        if precomputed and asdict(camera)!=precomputed[case]['references'][index]['camera']:raise ValueError('GPU camera differs from precomputed CPU physical reference')
                        tag=f'motion/{case}/{variant}/seed-{seed}/time-{index}'
                        values=capture_batches(owner,frame,camera,8,store,tag)
                        roi=store.npz(tag+'-roi.npz',**{key:values[key].reshape(-1,values[key].shape[-1])[indices] for key in ('raw','mean','raw_guides','mean_guides')})
                        shot={key:value for key,value in values.items() if not isinstance(value,np.ndarray)}
                        shot.update(index=index,variant=variant,seed=seed,roi=roi,camera=asdict(camera),frame=asdict(frame))
                        store.append('motion-exposures.jsonl',dict(case=case,**shot));shots.append(shot)
                        result['actual_subcaptures']+=8
                finally:
                    if owner is not None:checked_owner_close(owner,store,f'motion/{case}/{variant}/seed-{seed}')
        # CPU references at each exact camera time; no native image calibration.
        references=precomputed[case]['references'] if precomputed else []
        if not precomputed:
            for index in range(8):
                _,frame,camera,_,_,current=fixture(case,store.root/'assets'/case,p,motion_index=index)
                work={level:{} for level in ('coarse','fine')}
                arrays={level:integrator(case,camera,current,indices,axis=p['cpu_reference'][level+'_gauss_legendre_axis'],work=work[level]) for level in ('coarse','fine')}
                ref=store.npz(f'motion-reference/{case}/time-{index}.npz',indices=indices,**arrays)
                ref.update(analytic_work=work,camera=asdict(camera),frame_key=asdict(frame.key),time_s=frame.time_s)
                references.append(ref)
        result['cases'][case]=dict(roi_indices=store.npz('motion/'+case+'-masks.npz',indices=indices,**masks),shots=shots,references=references,inputs=input_identity(scene,studio))
        store.json('motion-'+case+'-captures.json',result['cases'][case])
        print(json.dumps(dict(controlled_motion_case=case,accepted_subcaptures=result['actual_subcaptures'])),flush=True)
    result['complete']=result['actual_owners']==80 and result['actual_subcaptures']==5120
    store.json('motion-captures.json',result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('cpu-reference','static','motion','short','film','preflight'),required=True)
    parser.add_argument('--protocol',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--library',type=Path);parser.add_argument('--shader-directory',type=Path)
    parser.add_argument('--manifest',type=Path,help='final frozen runtime and source hashes, both active and snapshot must match')
    parser.add_argument('--reference-accelerator',type=Path,help='explicit audited CPU-only oracle DLL; default Python, no automatic fallback')
    parser.add_argument('--reference-accelerator-audit',type=Path,help='required independent Python-vs-CPU-library comparison audit')
    parser.add_argument('--cpu-motion-reference-root',type=Path,help='explicit precomputed CPU-only eight-timepoint reference directory; verified before any native draw')
    parser.add_argument('--expected-bundle');parser.add_argument('--device-index',type=int,default=1)
    parser.add_argument('--tile-size',type=int,choices=(16,32,64,128,256),
                        help='pixel width and height of a rendering tile for both variants')
    parser.add_argument('--footprint-samples-per-submit',type=int,default=0,
                        help='camera samples per GPU submission in the full-footprint variant (0 uses the ordinary camera)')
    parser.add_argument('--cases',help='explicit partial diagnostic; cannot produce complete acceptance')
    parser.add_argument('--hdr',type=Path,default=Path(__file__).parent/'materials/university_workshop_1k.hdr')
    parser.add_argument('--evidence-root',type=Path,help='whole-run budget/CAS root; default is output itself, never output.parent')
    parser.add_argument('--npz-compression',choices=('deflate','lzma'),default='lzma')
    parser.add_argument('--npz-layout',choices=('C','F'),default='F')
    parser.add_argument('--gzip-stream',action=argparse.BooleanOptionalAction,default=True)
    args=parser.parse_args();p=read_json(args.protocol);validate_protocol(p)
    if not 0<=args.footprint_samples_per_submit<p['camera_samples']:
        parser.error('footprint-samples-per-submit must be zero or smaller than the camera sample count')
    reference_backend=dict(kind='inspectable Python binary64 pixel reference',reference_sha256=digest(Path(__file__).with_name('_dielectric_b3a_reference.py')))
    integrator=pixel_reference
    if args.reference_accelerator or args.reference_accelerator_audit:
        if not args.reference_accelerator or not args.reference_accelerator_audit:raise ValueError('explicit CPU accelerator and its comparison audit are both required')
        accelerator,reference_backend=load_accelerator(args.reference_accelerator,args.reference_accelerator_audit,protocol_sha256=digest(args.protocol))
        integrator=accelerator.pixels
    cases=args.cases.split(',') if args.cases else list(p['cases'])
    if not cases or any(case not in p['cases'] for case in cases) or len(set(cases))!=len(cases):raise ValueError('unknown/duplicate cases')
    identity=None
    if args.mode!='cpu-reference':
        if args.library is None:raise ValueError('explicit frozen native library required')
        identity=native_product_identity(args.library,args.shader_directory or args.library.parent)
        if args.expected_bundle and identity['bundle_sha256']!=args.expected_bundle:raise ValueError('native frozen bundle mismatch')
    preflight=source_product_preflight(args) if identity else None
    if identity:
        env=__import__('os').environ
        if env.get('VK_LAYER_ENABLES') or env.get('VK_LAYER_VALIDATE_SYNC')!='1' or not env.get('VK_LAYER_PATH'):
            raise ValueError('formal B3 requires actual modern SyncVal environment: unset VK_LAYER_ENABLES, VK_LAYER_VALIDATE_SYNC=1, explicit VK_LAYER_PATH')
    evidence_root=(args.evidence_root or args.output).resolve()
    store=CompactStore(args.output,maximum_bytes=p['retention']['maximum_bytes'],reserve_bytes=p['retention']['free_reserve_bytes'],gzip_jsonl=True,
        npz_compression=args.npz_compression,npz_layout=args.npz_layout,object_root=evidence_root/'arrays',budget_root=evidence_root,gzip_stream=args.gzip_stream)
    try:
        support_path=args.protocol.parent/'protocol-support-addendum-v1.json'
        support=read_json(support_path) if support_path.exists() else None
        if identity and (not support or support.get('protocol_sha256')!=digest(args.protocol)):
            raise ValueError('native run requires matching pre-GPU numerical support addendum')
        motion_addendum_path=args.protocol.parent/'protocol-v1-motion-addendum.json'
        if args.mode=='motion' and not motion_addendum_path.exists():raise ValueError('controlled motion requires approved pre-GPU addendum')
        precomputed=None;precomputed_identity=None
        if args.cpu_motion_reference_root:
            if args.mode not in ('preflight','motion'):raise ValueError('precomputed motion reference is only used by motion/preflight phases')
            precomputed,precomputed_identity=load_motion_reference(args.cpu_motion_reference_root,p,protocol_sha256=digest(args.protocol),motion_addendum_sha256=digest(motion_addendum_path))
        run=dict(protocol=p,protocol_sha256=digest(args.protocol),native_binary=identity,source_product_preflight=preflight,
            reference_backend=reference_backend,reference_backend_used=args.mode=='cpu-reference' or args.mode=='motion' and precomputed is None,
            precomputed_motion_reference=precomputed_identity,
            motion_addendum=dict(path=str(motion_addendum_path),sha256=digest(motion_addendum_path),contract=read_json(motion_addendum_path)) if motion_addendum_path.exists() else None,
            numerical_support_addendum=dict(path=str(support_path),sha256=digest(support_path),contract=support) if support else None,
            material_domain_note='exact matched IOR or >=0.05 relative contrast only for nonzero roughness; near-matched non-equal IOR not native-supported',
            scene_sha256=digest(Path(__file__).with_name('_dielectric_b3a_scene.py')),reference_sha256=digest(Path(__file__).with_name('_dielectric_b3a_reference.py')),
            storage=dict(npz_compression=args.npz_compression,npz_layout=args.npz_layout,gzip_jsonl=True,gzip_stream=args.gzip_stream,evidence_root=str(evidence_root),object_root=str(evidence_root/'arrays')),
            driver_sha256=digest(__file__),mode=args.mode,cases=cases,environment={key:__import__('os').environ.get(key) for key in ('VK_LAYER_PATH','VK_LAYER_ENABLES','VK_LAYER_VALIDATE_SYNC','PYTHONPATH','PYTHONDONTWRITEBYTECODE')})
        if args.tile_size is not None or args.footprint_samples_per_submit:
            run['execution']=dict(tile_size=args.tile_size,footprint_samples_per_submit=args.footprint_samples_per_submit)
        store.json(args.mode+'-configuration.json',run);start=time.perf_counter()
        try:
            if args.mode=='cpu-reference':cpu_references(p,store,cases,integrator=integrator)
            elif args.mode=='static':static_capture(args,p,store,cases)
            elif args.mode=='motion':controlled_motion(args,p,store,integrator=integrator,precomputed=precomputed)
            elif args.mode in ('film','short'):film_capture(args,p,store,short=args.mode=='short')
            if identity and native_product_identity(args.library,args.shader_directory or args.library.parent)!=identity:raise RuntimeError('native runtime files changed during acquisition')
            if identity and source_product_preflight(args)!=preflight:raise RuntimeError('active/frozen source changed during formal acquisition')
            if digest(args.protocol)!=run['protocol_sha256']:raise RuntimeError('frozen protocol changed during acquisition')
            if args.reference_accelerator and verify_accelerator(args.reference_accelerator,args.reference_accelerator_audit,protocol_sha256=run['protocol_sha256'])!=reference_backend:
                raise RuntimeError('CPU reference source/wrapper/library or comparison audit changed during acquisition')
            if args.cpu_motion_reference_root and load_motion_reference(args.cpu_motion_reference_root,p,protocol_sha256=run['protocol_sha256'],motion_addendum_sha256=digest(motion_addendum_path))[1]!=precomputed_identity:
                raise RuntimeError('precomputed motion reference changed during acquisition')
            store.json(args.mode+'-complete.json',dict(completed=True,wall_seconds=time.perf_counter()-start,native_binary=identity,storage=store.check()))
        except BaseException as error:
            try:store.json(args.mode+'-failure.json',dict(exception=repr(error),completed=False,native_binary=identity,wall_seconds=time.perf_counter()-start))
            except BaseException:pass
            raise
    finally:
        store.close()


if __name__=='__main__':main()
