"""Native opaque HDR exposure comparison; not a liquid rendering demo.

Three real Vulkan sessions render the same camera and scene with different
exposures. Only labels/layout are composed on the CPU. The first unexposed
RGBA32F captures must match byte for byte. Requires the optional linear ABI.
"""
import argparse
from contextlib import ExitStack
import hashlib,json,math,subprocess,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from _panda_scene import look_at,write_mesh
from phymeo_rendering.assets import Material,Mesh
from phymeo_rendering.backends.native import NativeBackend
from phymeo_rendering.cameras import Camera
from phymeo_rendering.outputs import Channel
from phymeo_rendering.pipeline import CaptureRequest,RenderPath
from phymeo_rendering.scene import DirectionalLight,FrameKey,Instance,NodePose,Pose,SceneFrame,VisualScene
from phymeo_rendering.studio import StudioLighting


def authored_scene(directory):
    p=[];n=[];tri=[];sides=32;rows=16
    for j in range(rows+1):
        theta=math.pi*j/rows
        for k in range(sides+1):
            phi=2*math.pi*k/sides
            v=(math.sin(theta)*math.cos(phi),math.sin(theta)*math.sin(phi),math.cos(theta))
            p.append(tuple(.43*x for x in v));n.append(v)
    for j in range(rows):
        for k in range(sides):
            a=j*(sides+1)+k;b=a+sides+1
            if j>0:tri.append((a,a+1,b))
            if j<rows-1:tri.append((a+1,b+1,b))
    write_mesh(directory,'sphere',p,n,tri)
    meshes=[Mesh('sphere',str(directory/'sphere.gltf'))]
    for parity in (0,1):
        p=[];n=[];tri=[]
        for y in range(-5,6):
            for x in range(-6,7):
                if (x+y)%2!=parity:continue
                a=len(p);x0=x*.45;y0=y*.45
                p.extend(((x0,y0,0.),(x0+.45,y0,0.),(x0+.45,y0+.45,0.),(x0,y0+.45,0.)))
                n.extend(((0.,0.,1.),)*4);tri.extend(((a,a+1,a+2),(a,a+2,a+3)))
        name=f'tiles{parity}';write_mesh(directory,name,p,n,tri)
        meshes.append(Mesh(name,str(directory/(name+'.gltf'))))
    materials=(Material('blue',(.025,.16,.48),0.,.26),Material('silver',(.85,)*3,1.,.11),
               Material('gold',(.9,.48,.09),1.,.16),Material('light',(.48,)*3,0.,.7),Material('dark',(.075,)*3,0.,.7))
    instances=tuple(Instance(i+1,'sphere',m,m) for i,m in enumerate(('blue','silver','gold')))+(
        Instance(4,'tiles0','light','floor'),Instance(5,'tiles1','dark','floor'))
    scene=VisualScene('native-hdr-demo',tuple(meshes),materials,instances,
                      (DirectionalLight((0.,0.,-1.),(3.,2.8,2.5)),))
    nodes=(NodePose('blue',Pose((-1.1,0.,.43))),NodePose('silver',Pose((0.,0.,.43))),
           NodePose('gold',Pose((1.1,0.,.43))),NodePose('floor',Pose()))
    return scene,nodes


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device-index',type=int,default=1)
    parser.add_argument('--frames',type=int,default=180)
    parser.add_argument('--fps',type=int,default=18)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    assets=args.output/'assets';assets.mkdir(exist_ok=True)
    scene,nodes=authored_scene(assets)
    W,H=300,360;exposures=(.125,.5,2.);owners=[];raws=[];measurements=[]
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',20)
    small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16)
    movie=args.output/'native_hdr_exposure_comparison_10s.mp4'
    canvas=Image.new('RGB',(W*3,H+100),'#101820')
    draw=ImageDraw.Draw(canvas)
    draw.text((20,12),'Phymeo native Vulkan | single-frame HDR before exposure',font=font,fill='white')
    for i,e in enumerate(exposures):draw.text((i*W+14,H+58),f'Exposure x{e:g} | PBR Neutral',font=small,fill='#e3edf4')
    draw.text((14,H+80),'Opaque HDR foundation. GPU radiance; CPU labels only. No liquid transport.',font=small,fill='#b9cbd8')
    command=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pixel_format','rgb24',
             '-video_size',f'{W*3}x{H+100}','-framerate',str(args.fps),'-i','-',
             '-an','-c:v','libx264','-preset','fast','-crf','18','-threads','2','-pix_fmt','yuv420p',
             '-r','30','-movflags','+faststart',str(movie)]
    start=time.perf_counter()
    with ExitStack() as stack:
        for exposure in exposures:
            owner=NativeBackend(library_path=args.library,shader_directory=args.library.parent,
                device_index=args.device_index,resident=True,linear_output=True,validation=True,
                exposure=exposure,display_transform='pbr-neutral',area_light_grid=2,
                studio=StudioLighting(center_m=(0.,0.,.3),scale_m=1.5,panel_strength=2.,environment_radiance=.35)).open_scene(scene)
            stack.callback(owner.close);owners.append(owner)
        encoder=subprocess.Popen(command,stdin=subprocess.PIPE)
        try:
            for index in range(args.frames):
                t=index/args.fps;angle=.18*math.sin(t*2*math.pi/10)
                key=FrameKey(scene.key,'demo',0,index,index,'authored')
                frame=SceneFrame(key,t,nodes)
                camera=Camera('orbit',key,look_at((2.*math.sin(angle),-5.8*math.cos(angle),2.8),(0.,0.,.36),(0.,0.,1.)),
                              W,H,470.,470.,W/2,H/2,.05,20.)
                request=CaptureRequest(camera,RenderPath.RASTER,(Channel.RGB,))
                for column,owner in enumerate(owners):
                    capture=owner.capture(frame,request)
                    image=Image.frombytes('RGB',(W,H),capture.planes[0].data)
                    canvas.paste(image,(column*W,48))
                    if index==0:
                        raw=owner.read_linear_frame();raws.append(raw['data'])
                        pixels=np.frombuffer(raw['data'],dtype='<f4').reshape(H,W,4)
                        measurements.append(dict(exposure=exposures[column],raw_sha256=hashlib.sha256(raw['data']).hexdigest(),
                            raw_rgb_peak=float(pixels[...,:3].max()),rgb_sha256=hashlib.sha256(capture.planes[0].data).hexdigest()))
                if index==0:
                    assert raws[0]==raws[1]==raws[2],'unexposed radiance changed with exposure'
                    assert measurements[0]['raw_rgb_peak']>1.,'fixture did not exercise HDR'
                if index==args.frames//2:canvas.save(args.output/'native_hdr_preview.png')
                encoder.stdin.write(canvas.tobytes())
                if index%30==0:print(f'native HDR frames {index+1}/{args.frames}',flush=True)
        finally:
            encoder.stdin.close()
            if encoder.wait()!=0:raise RuntimeError('video encoding failed')
        device=owners[0].diagnostics()['device']
    closed=owners[-1].diagnostics()['device']
    assert closed['validation_errors']==0 and closed['validation_warnings']==0
    assert all(closed[k]==0 for k in ('live_contexts','live_frames','live_resources'))
    evidence=dict(scope='native opaque single-frame HDR; not liquid transport',camera_frames=args.frames,
                  native_captures=args.frames*len(exposures),authored_fps=args.fps,
                  sampling_note='authored_fps describes animation sampling, not measured render throughput',
                  encoded_fps=30,duration_s=args.frames/args.fps,
                  elapsed_s=time.perf_counter()-start,device=device['device_name'],measurements=measurements,
                  validation_errors=closed['validation_errors'],validation_warnings=closed['validation_warnings'],
                  video=str(movie),preview=str(args.output/'native_hdr_preview.png'),
                  native_library_sha256=hashlib.sha256(args.library.read_bytes()).hexdigest())
    (args.output/'evidence.json').write_text(json.dumps(evidence,indent=2),encoding='utf-8')
    print(json.dumps(evidence,indent=2))

if __name__=='__main__':main()
