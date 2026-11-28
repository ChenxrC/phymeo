"""Film actual native smooth dielectric captures; no CPU optical compositor.

Only image encoding and evidence/statistics run on the CPU. Mesh motion is
authored animation, not fluid simulation. Sensors describe first boundaries.
"""
import argparse
from contextlib import closing
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time
import traceback

import numpy as np
from PIL import Image
from _dielectric_scene import demo_scene, exposure
from _panda_scene import look_at
from phymeo_rendering.backends.native import NativeBackend
from phymeo_rendering.environment import RadianceEnvironment
from phymeo_rendering.outputs import Channel
from phymeo_rendering.pipeline import CaptureRequest, RenderPath
from phymeo_rendering.scene import Pose
from phymeo_rendering.studio import StudioLighting


def native_product_identity(library,shader_directory):
    """Identify the actual DLL plus complete SPIR-V set, including GLSL-only fixes."""
    library=Path(library).resolve();shader_directory=Path(shader_directory).resolve()
    hashes=dict(library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
        shader_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(shader_directory.glob('*.spv'))})
    fingerprint=hashlib.sha256(json.dumps(hashes,sort_keys=True,separators=(',', ':')).encode('utf-8')).hexdigest()
    return dict(library_path=str(library),shader_directory=str(shader_directory),
        bundle_sha256=fingerprint,**hashes)


def demo_exposure(scene,base_poses,index,*,fps,total_frames,width,height):
    """Replay one original trajectory index without shortening its motion period."""
    t=index/fps;phase=2*math.pi*t/(total_frames/fps)
    dy=.045*math.sin(phase)
    poses=dict(base_poses,water=Pose((-.72,dy,-3.)),bubble=Pose((-.60,dy+.08,-2.90)),glass=Pose((.72,-dy*.6,-3.)))
    eye=(.20*math.sin(phase),.10*math.cos(phase),.06*math.sin(phase*.5))
    pose=look_at(eye,(0.,0.,-3.),(0.,1.,0.))
    return exposure(scene,width=width,height=height,revision=index,time_s=t,camera_pose=pose,poses=poses)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library',type=Path,required=True)
    parser.add_argument('--shader-directory',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device-index',type=int,default=1)
    parser.add_argument('--width',type=int,default=960)
    parser.add_argument('--height',type=int,default=540)
    parser.add_argument('--fps',type=int,default=30,help='native camera sampling rate in frames per video second')
    parser.add_argument('--encode-fps',type=int,help='encoded playback frame rate; duplicates/holds frames without optical interpolation')
    parser.add_argument('--seconds',type=float,default=10.)
    parser.add_argument('--start-frame',type=int,default=0,help='first original trajectory index, preserving the full --seconds period')
    parser.add_argument('--limit-frames',type=int,help='capture only this many original trajectory frames')
    parser.add_argument('--max-events',type=int,default=16)
    parser.add_argument('--samples',type=int,default=16)
    parser.add_argument('--camera-samples',type=int,choices=(1,4,16,64),default=1,
                        help='true independent primary camera samples per pixel; separate from Fresnel paths')
    parser.add_argument('--smooth-normals',action='store_true',help='enable guarded interpolated optical normals')
    parser.add_argument('--hdr',type=Path)
    args=parser.parse_args()
    encode_fps=args.fps if args.encode_fps is None else args.encode_fps
    if args.width<2 or args.height<2 or args.width%2 or args.height%2 or args.fps<1 or encode_fps<1 or not math.isfinite(args.seconds) or args.seconds<=0:
        parser.error('positive even dimensions, positive fps and finite positive seconds required')
    total_frames=round(args.seconds*args.fps)
    if total_frames<1: parser.error('duration must contain at least one frame')
    if not 0<=args.start_frame<total_frames:parser.error('start-frame outside original trajectory')
    if args.limit_frames is not None and args.limit_frames<1:parser.error('limit-frames must be positive')
    count=min(total_frames-args.start_frame,args.limit_frames or total_frames)
    if args.camera_samples*args.samples>256:parser.error('camera samples times transport samples exceeds the explicit 256-path budget')
    output=args.output.resolve(); output.mkdir(parents=True,exist_ok=True)
    native_identity=native_product_identity(args.library,args.shader_directory or args.library.parent)
    scene,base_poses=demo_scene(output/'assets')
    hdr=args.hdr or Path(__file__).parent/'materials/university_workshop_1k.hdr'
    environment=None
    if hdr.exists():
        environment=RadianceEnvironment(str(hdr.resolve()),hashlib.sha256(hdr.read_bytes()).hexdigest(),strength=.075,yaw_degrees=25.,face_size=128)
    studio=StudioLighting(center_m=(0.,0.,-3.),scale_m=1.2,panel_strength=.8,environment_radiance=.35,environment_map=environment)
    quality_options={}
    if args.camera_samples!=1 or args.smooth_normals:
        quality_options=dict(dielectric_camera_samples=args.camera_samples,dielectric_smooth_normals=args.smooth_normals)
    backend=NativeBackend(library_path=args.library,shader_directory=args.shader_directory or args.library.parent,
        device_index=args.device_index,resident=True,shadow_mode='ray_query',linear_output=True,
        dielectric_mode='smooth',dielectric_max_events=args.max_events,dielectric_samples=args.samples,dielectric_seed=0,validation=True,
        display_transform='pbr-neutral',exposure=1.5,studio=studio,**quality_options)
    movie=output/f'native-water-glass-{count/args.fps:g}s.mp4'
    command=['ffmpeg','-hide_banner','-loglevel','warning','-y','-f','rawvideo','-pix_fmt','rgb24',
        '-s',f'{args.width}x{args.height}','-r',str(args.fps),'-i','pipe:0','-an','-c:v','libx264','-preset','medium',
        '-crf','18','-threads','2','-pix_fmt','yuv420p',
        '-vf',f'fps={encode_fps},tpad=stop_mode=clone:stop_duration=1,trim=duration={count/args.fps},setpts=PTS-STARTPTS',
        '-r',str(encode_fps),'-fps_mode','cfr','-frames:v',str(round(count/args.fps*encode_fps)),'-t',str(count/args.fps),
        '-movflags','+faststart',str(movie)]
    started=time.perf_counter(); records=[]
    with (output/'encoder.log').open('wb') as log, (output/'frames.jsonl').open('w',encoding='utf-8') as receipts:
        encoder=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=log)
        try:
            with closing(backend.open_scene(scene)) as owner:
                for offset in range(count):
                    index=args.start_frame+offset
                    frame,camera=demo_exposure(scene,base_poses,index,fps=args.fps,total_frames=total_frames,width=args.width,height=args.height)
                    t=frame.time_s;pose=camera.world_pose
                    begin=time.perf_counter()
                    try:
                        capture=owner.capture(frame,CaptureRequest(camera,RenderPath.RASTER,tuple(Channel)))
                    except BaseException as error:
                        failure=dict(schema='phymeo-native-dielectric-failure-v1',failed_frame=index,time_s=t,
                            accepted_frames=len(records),configuration={key:str(value) if isinstance(value,Path) else value for key,value in vars(args).items()},
                            motion_period_seconds=total_frames/args.fps,scene_frame=asdict(frame),camera=asdict(camera),
                            library_sha256=native_identity['library_sha256'],native_binary=native_identity,
                            exception=repr(error),traceback=traceback.format_exc(),rgb_published=False)
                        try:failure['diagnostics']=owner.diagnostics()
                        except BaseException as diagnostic_error:failure['diagnostics_error']=repr(diagnostic_error)
                        try:
                            owner.read_linear_frame();failure['old_hdr_readable_after_rejection']=True
                        except BaseException as read_error:
                            failure['old_hdr_readable_after_rejection']=False;failure['hdr_rejection']=repr(read_error)
                        (output/'failure.json').write_text(json.dumps(failure,indent=2),encoding='utf-8')
                        raise
                    planes={p.channel:p.data for p in capture.planes}
                    rgb=planes[Channel.RGB]
                    encoder.stdin.write(rgb)
                    status=owner.diagnostics()['device'].get('resident_dielectric_info') or {}
                    row=dict(frame=index,time_s=t,frame_key=asdict(frame.key),camera_pose=asdict(pose),capture_seconds=time.perf_counter()-begin,
                        rgb_sha256=hashlib.sha256(rgb).hexdigest(),transport_counters={name:status.get(name) for name in
                            ('fatal_flags','paths','boundary_events','reflections','transmissions','tir','event_limit_terminations','shadow_event_limit_terminations','stack_peak','event_peak','normal_fallbacks')})
                    if offset in (0,count//2,count-1):
                        raw=owner.read_linear_frame(); values=np.frombuffer(raw['data'],'<f4').reshape(args.height,args.width,4)
                        if not np.isfinite(values).all() or (values[...,:3]<0).any(): raise RuntimeError('nonfinite or negative native radiance')
                        Image.frombytes('RGB',(args.width,args.height),rgb).save(output/f'frame-{index:04d}.png')
                        np.savez_compressed(output/f'linear-{index:04d}.npz',rgba=values)
                        row['linear_rgb_min_mean_max']=[float(values[...,:3].min()),float(values[...,:3].mean()),float(values[...,:3].max())]
                        row['linear_metadata']={key:value for key,value in raw.items() if key!='data'}
                    receipts.write(json.dumps(row)+'\n'); records.append(row)
                    if offset%30==0: print(json.dumps(dict(completed_frames=offset+1,total_frames=count,source_frame=index)),flush=True)
                diagnostics=owner.diagnostics()
            closed=owner.diagnostics()
            encoder.stdin.close()
            if encoder.wait()!=0: raise RuntimeError('ffmpeg failed; inspect encoder.log')
        except BaseException:
            if encoder.poll() is None: encoder.kill(); encoder.wait()
            raise
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(movie),'-f','null','-'],check=True)
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','stream=width,height,nb_frames,r_frame_rate:format=duration,size','-of','json',str(movie)]))
    encoded_frames=int(probe['streams'][0]['nb_frames'])
    if native_product_identity(args.library,args.shader_directory or args.library.parent)!=native_identity:
        raise RuntimeError('DLL or SPIR-V set changed during capture; render product identity is not frozen')
    evidence=dict(schema='phymeo-native-dielectric-film-v1',movie=str(movie),frames=encoded_frames,fps=encode_fps,seconds=count/args.fps,
        native_capture_frames=count,native_camera_sampling_fps=args.fps,
        source_frame_start=args.start_frame,motion_period_seconds=total_frames/args.fps,
        frame_encoding='held/duplicated source captures for CFR playback; no generated intermediate optical frames',
        native_binary=native_identity,
        wall_seconds=time.perf_counter()-started,source='native Vulkan smooth dielectric RGB captures',motion='authored rigid animation; no fluid simulation',
        optical_postprocessing=False,
        rgb_primary_ray_scope=('one fixed per-pixel primary jitter bounded +/-0.025 pixel; not camera AA'
            if args.camera_samples==1 else f'{args.camera_samples} true stratified primary camera samples per pixel; each intersects independently'),
        camera_samples_per_pixel=args.camera_samples,smooth_optical_normals=args.smooth_normals,
        sensors='unjittered pixel-center first geometric boundary depth/ID/mask; not exact labels for jittered RGB samples; no refracted target identity or separate behind-depth/transmittance output',
        event_budget=dict(maximum_events=args.max_events,samples_per_pixel=args.samples,
            camera_samples_per_pixel=args.camera_samples,maximum_configured_paths_per_pixel=args.samples*args.camera_samples,
            normal_fallbacks_sum=sum((r['transport_counters']['normal_fallbacks'] or 0) for r in records),
            camera_path_terminations_sum=sum((r['transport_counters']['event_limit_terminations'] or 0) for r in records),
            shadow_path_terminations_sum=sum((r['transport_counters']['shadow_event_limit_terminations'] or 0) for r in records),
            interpretation='finite-path truncations are recorded, not a claim of full convergence'),
        diagnostics=diagnostics,closed_diagnostics=closed,ffprobe=probe,
        limitations=['smooth homogeneous closed boundaries only','single-frame Monte Carlo; no temporal denoising or progressive accumulation; sensor raster MSAA1',
                     'straight-segment Fresnel/Beer direct shadows; no refracted-light caustics',
                     'no rough BTDF, thin-film interference, foam or caustic illumination'])
    (output/'evidence.json').write_text(json.dumps(evidence,indent=2),encoding='utf-8')
    print(json.dumps(dict(movie=str(movie),evidence=str(output/'evidence.json'),frames=encoded_frames,native_capture_frames=count,seconds=count/args.fps)),flush=True)


if __name__=='__main__':main()
