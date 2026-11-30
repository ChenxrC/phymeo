"""Capture reproducible B1 raw HDR/PNG diagnostics using an explicit binary.

Use frozen old PYTHONPATH plus --legacy for the baseline. This tool never
modifies an image to improve its appearance and never calls a denoiser.
"""
import argparse
from contextlib import closing
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import phymeo_rendering.backends.native as native_module
from phymeo_rendering.outputs import Channel
from phymeo_rendering.pipeline import CaptureRequest, RenderPath
from phymeo_rendering.studio import StudioLighting
from _dielectric_quality_scene import opaque_edge, absorbing_prism, sphere_checker, quality_exposure


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library',type=Path,required=True)
    parser.add_argument('--shader-directory',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--label',required=True)
    parser.add_argument('--legacy',action='store_true')
    parser.add_argument('--camera-samples',type=int,default=1)
    parser.add_argument('--transport-samples',type=int,default=64)
    parser.add_argument('--smooth-normals',action='store_true')
    parser.add_argument('--seeds',default='0,7,19,42')
    parser.add_argument('--scenes',default='opaque-edge,opaque-full,opaque-empty,prism,sphere-low,sphere-high')
    parser.add_argument('--frames',type=int,default=1)
    parser.add_argument('--camera-step',type=float,default=.002)
    parser.add_argument('--device-index',type=int,default=1)
    args=parser.parse_args()
    if not args.label or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in args.label):parser.error('label must be a plain slug')
    if args.legacy and (args.camera_samples!=1 or args.smooth_normals):parser.error('legacy uses one old camera ray and flat optical normals')
    if args.frames<1:parser.error('frames must be positive')
    seeds=tuple(int(x) for x in args.seeds.split(','))
    root=args.output.resolve()/args.label;root.mkdir(parents=True,exist_ok=True)
    manifest=dict(schema='phymeo-b1-quality-captures-v1',label=args.label,legacy=args.legacy,
        camera_samples=args.camera_samples,transport_samples=args.transport_samples,
        maximum_configured_paths_per_pixel=args.camera_samples*args.transport_samples,
        smooth_optical_normals=args.smooth_normals,seeds=seeds,
        backend_python=str(Path(native_module.__file__).resolve()),
        backend_python_sha256=hashlib.sha256(Path(native_module.__file__).read_bytes()).hexdigest(),
        library=str(args.library.resolve()),library_sha256=hashlib.sha256(args.library.read_bytes()).hexdigest(),
        lighting=dict(uniform_environment_radiance=.5,panel_strength=0.,directional_lights=[]),
        exposure=1.,display_transform='clip',shots=[])
    shader_root=(args.shader_directory or args.library.parent).resolve()
    manifest['shader_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(shader_root.glob('*.spv'))}
    start=time.perf_counter()
    for case in args.scenes.split(','):
        directory=root/case;assets=directory/'assets'
        parameters=None;poses=None;width,height=96,64
        if case.startswith('opaque-'):
            control={'opaque-edge':None,'opaque-full':'full','opaque-empty':'empty'}[case]
            scene,parameters=opaque_edge(assets,control=control)
        elif case=='prism':scene,parameters=absorbing_prism(assets)
        elif case in ('sphere-low','sphere-high'):
            width,height=128,96
            scene,poses=sphere_checker(assets,segments=16 if case=='sphere-low' else 128,rings=8 if case=='sphere-low' else 64)
        else:parser.error('unknown scene '+case)
        for seed in seeds:
            options=dict(library_path=args.library,shader_directory=shader_root,device_index=args.device_index,
                resident=True,shadow_mode='ray_query',linear_output=True,dielectric_mode='smooth',
                dielectric_max_events=32,dielectric_samples=args.transport_samples,dielectric_seed=seed,
                validation=True,exposure=1.,display_transform='clip',
                studio=StudioLighting(environment_radiance=.5,panel_strength=0.))
            if not args.legacy:options.update(dielectric_camera_samples=args.camera_samples,dielectric_smooth_normals=args.smooth_normals)
            with closing(native_module.NativeBackend(**options).open_scene(scene)) as owner:
                for frame_index in range(args.frames):
                    camera_x=(frame_index-(args.frames-1)/2)*args.camera_step
                    frame,camera=quality_exposure(scene,width=width,height=height,parameters=parameters,poses=poses,camera_x=camera_x,revision=frame_index)
                    begin=time.perf_counter()
                    capture=owner.capture(frame,CaptureRequest(camera,RenderPath.RASTER,tuple(Channel)))
                    capture_seconds=time.perf_counter()-begin
                    raw=owner.read_linear_frame();values=np.frombuffer(raw['data'],'<f4').reshape(height,width,4).copy()
                    if not np.isfinite(values).all() or (values[...,:3]<0).any():raise RuntimeError('nonfinite/negative raw radiance')
                    planes={p.channel:p.data for p in capture.planes}
                    prefix=directory/f'seed-{seed}-frame-{frame_index:03d}'
                    Image.frombytes('RGB',(width,height),planes[Channel.RGB]).save(str(prefix)+'.png')
                    np.savez_compressed(str(prefix)+'.npz',rgba=values,
                        depth=np.frombuffer(planes[Channel.FORWARD_DEPTH],'<f4').reshape(height,width),
                        instance_id=np.frombuffer(planes[Channel.INSTANCE_ID],'<u4').reshape(height,width))
                    row=dict(case=case,seed=seed,frame=frame_index,camera=asdict(camera),parameters=parameters,
                        raw_npz=str(prefix)+'.npz',png=str(prefix)+'.png',capture_seconds=capture_seconds,
                        raw_metadata={key:value for key,value in raw.items() if key!='data'},
                        scene_materials=[asdict(m) for m in scene.materials],scene_frame=asdict(frame),
                        diagnostics=owner.diagnostics())
                    manifest['shots'].append(row)
                    print(json.dumps(dict(label=args.label,case=case,seed=seed,frame=frame_index,capture_seconds=capture_seconds)),flush=True)
            closed=owner.diagnostics()['device']
            for key in ('validation_errors','validation_warnings','live_contexts','live_resources','live_frames'):
                if closed[key]!=0:raise RuntimeError(f'nonzero closed device {key}')
    manifest['wall_seconds']=time.perf_counter()-start
    (root/'captures.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(dict(manifest=str(root/'captures.json'),shots=len(manifest['shots']),wall_seconds=manifest['wall_seconds'])),flush=True)


if __name__=='__main__':main()
