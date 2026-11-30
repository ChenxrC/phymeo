"""Authored B3A UV/roughness controls. Construction performs CPU work only.

All dielectric boundaries are real closed metre-scale meshes. Textures are
actual pinned RGB8 files and glTF TEXCOORD_0, not a geometry checker substitute.
The independent reference consumes the same quantized input bytes, never GPU
images, footprint derivatives, mip levels or the renderer's filtering function.
"""
import base64
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from phymeo_rendering.assets import DielectricMaterial,Material,Mesh,TextureMap,TexturedMaterial
from phymeo_rendering.cameras import Camera
from phymeo_rendering.environment import RadianceEnvironment
from phymeo_rendering.mesh_data import load_mesh
from phymeo_rendering.scene import DirectionalLight,Instance,Pose,VisualScene
from phymeo_rendering.studio import StudioLighting
from _dielectric_scene import box,demo_scene,exposure
from _dielectric_b2_scene import rectangle_roi
from _dielectric_quality_scene import opaque_edge,quality_exposure


def write_uv_quad(root,name,points,uv,normal):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    arrays=[np.asarray(points,dtype='<f4'),np.tile(np.asarray(normal,dtype='<f4'),(4,1)),
            np.asarray(uv,dtype='<f4'),np.asarray((0,1,2,0,2,3),dtype='<u2')]
    views=[];offset=0
    for i,a in enumerate(arrays):
        views.append(dict(buffer=0,byteOffset=offset,byteLength=a.nbytes,target=34963 if i==3 else 34962));offset+=a.nbytes
    document=dict(asset={'version':'2.0','generator':'Phymeo B3A CPU authored UV fixture'},
        scene=0,scenes=[{'nodes':[0]}],nodes=[{'mesh':0}],
        meshes=[{'primitives':[{'attributes':{'POSITION':0,'NORMAL':1,'TEXCOORD_0':2},'indices':3,'mode':4}]}],
        buffers=[dict(byteLength=offset,uri='data:application/octet-stream;base64,'+base64.b64encode(b''.join(a.tobytes() for a in arrays)).decode())],
        bufferViews=views,accessors=[dict(bufferView=i,componentType=5123 if i==3 else 5126,
            count=6 if i==3 else 4,type=('VEC3','VEC3','VEC2','SCALAR')[i]) for i in range(4)])
    document['accessors'][0].update(min=arrays[0].min(axis=0).tolist(),max=arrays[0].max(axis=0).tolist())
    path=root/(name+'.gltf');path.write_text(json.dumps(document,separators=(',',':')),encoding='utf-8')
    return Mesh(name,str(path.resolve()))


def texture_bytes(kind,width=257,height=193):
    y,x=np.indices((height,width))
    if kind=='color':
        mask=(x//2+y//2)%2
        return np.where(mask[...,None],np.array((232,216,176),dtype=np.uint8),np.array((24,40,64),dtype=np.uint8))
    if kind=='normal':
        nx=.35*np.sin(2*np.pi*x/4);ny=.35*np.sin(2*np.pi*y/4)
        values=np.stack((nx,ny,np.sqrt(1-nx*nx-ny*ny)),axis=-1)
        return np.rint((values*.5+.5)*255).astype(np.uint8)
    raise ValueError('unknown authored B3A texture kind')


def write_texture(root,kind):
    path=Path(root)/(kind+'-257x193.png');path.parent.mkdir(parents=True,exist_ok=True)
    Image.fromarray(texture_bytes(kind)).save(path,format='PNG')
    return TextureMap(str(path.resolve()),hashlib.sha256(path.read_bytes()).hexdigest())


def write_hdr(root):
    """Original synthetic linear environment, raw RGBE scanlines; no download."""
    y,x=np.indices((512,1024));checks=(x//2+y//2)%2
    values=np.where(checks[...,None],np.array((8.,5.,2.)),np.array((.02,.04,.08)))
    peak=40.*np.exp(-((x-700.)**2+(y-410.)**2)/(2*2.**2))
    values=values+peak[...,None]*np.array((1.,.8,.5))
    maximum=values.max(axis=-1);_,exponent=np.frexp(maximum)
    mantissa=np.floor(np.ldexp(values,8-exponent[...,None])).clip(0,255).astype(np.uint8)
    rgbe=np.concatenate((mantissa,(exponent+128).astype(np.uint8)[...,None]),axis=-1)
    path=Path(root)/'synthetic-sharp-1024x512.hdr';path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(b'#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 512 +X 1024\n'+rgbe.tobytes())
    return RadianceEnvironment(str(path.resolve()),hashlib.sha256(path.read_bytes()).hexdigest(),face_size=256)


def _panels(root,*,tilt=0.,z=-3.,split=0.,backward=False,normal_map=False,alias_scale=4.,detail_scale=.1):
    texture=write_texture(root,'normal' if normal_map else 'color')
    angle=math.radians(tilt);u=np.array((math.cos(angle),0.,-math.sin(angle)));v=np.array((0.,1.,0.));c=np.array((0.,0.,z))
    normal=np.cross(u,v)*(-1 if backward else 1)
    meshes=[]
    for side,(left,right),scale in zip(('alias','detail'),((-30.,split),(split,30.)),(alias_scale,detail_scale)):
        coordinates=[(left,-30.),(right,-30.),(right,30.),(left,30.)]
        if backward:coordinates.reverse()
        points=[tuple(c+u*a+v*b) for a,b in coordinates]
        uv=[(a*scale+.173,b*scale+.317) for a,b in coordinates]
        meshes.append(write_uv_quad(root,side,points,uv,tuple(normal)))
    material=(TexturedMaterial('terminal',(.2,)*3,0.,.3,normal_map=texture) if normal_map
              else TexturedMaterial('terminal',(1.,)*3,0.,1.,base_color_map=texture))
    instances=tuple(Instance(21+i,mesh.id,'terminal',mesh.id) for i,mesh in enumerate(meshes))
    return tuple(meshes),material,instances,tuple(normal)


def fixture(case,root,protocol,*,motion_index=0):
    """Return scene/frame/camera/studio/ROIs and analytic input descriptors."""
    p=protocol['cases'][case];root=Path(root);w,h=p['size'];meshes=[];materials=[];instances=[];camera_media=tuple(p.get('camera_media',()))
    pose=Pose();lights=();extra={};studio=StudioLighting(environment_radiance=0.,panel_strength=0.)
    if case=='geometric_edge':
        scene,params=opaque_edge(root,width=w,height=h);frame,camera=quality_exposure(scene,width=w,height=h,parameters=params)
        masks={'edge':np.ones((h,w),dtype=bool)}
        return scene,frame,camera,StudioLighting(environment_radiance=.5,panel_strength=0.),masks,dict(camera_media=(),parameters=params)
    if case=='environment_hdr':
        boundary=box(root,'matched-boundary',(-20.,-20.,-1.1),(20.,20.,-1.))
        meshes=[boundary];materials=[DielectricMaterial('matched',(1.,)*3,0.,0.,ior=1.)];instances=[Instance(7,boundary.id,'matched','boundary')]
        environment=write_hdr(root);studio=StudioLighting(environment_map=environment,environment_radiance=0.,panel_strength=0.)
        extra['environment']=environment
    else:
        tilt=p.get('plane_tilt_degrees',0.);backward=case=='tir_reflection';z=p.get('board_z_m',-3.)
        split=-2.75*math.tan(math.radians(60.)) if backward else 0.
        panel_meshes,material,panel_instances,normal=_panels(root,tilt=tilt,z=z,split=split,backward=backward,
            normal_map=case=='normal_hdr',alias_scale=p.get('alias_uv_cycles_per_m',4.),detail_scale=p.get('detail_uv_cycles_per_m',.1))
        meshes.extend(panel_meshes);materials.append(material);instances.extend(panel_instances)
        intensity=20. if case=='normal_hdr' else math.pi
        lights=(DirectionalLight(tuple(-x for x in normal),(intensity,)*3),)
        extra.update(panel_meshes=panel_meshes,normal=normal,intensity=intensity)
        if case in ('parallel_glass','tir_reflection'):
            boundary=box(root,'glass-boundary',(-20.,-20.,p['glass_front_z_m']),
                         (20.,20.,p['glass_back_z_m'])) if backward else box(root,'glass-boundary',(-20.,-20.,p['glass_back_z_m']),(20.,20.,p['glass_front_z_m']))
            meshes.append(boundary);materials.append(DielectricMaterial('glass',(1.,)*3,0.,0.,ior=p['ior']));instances.append(Instance(7,boundary.id,'glass','boundary'))
            uploaded=load_mesh(boundary)
            extra.update(glass_front_z_m=min(vertex[2] for vertex in uploaded.positions) if backward else max(vertex[2] for vertex in uploaded.positions),
                         glass_back_z_m=max(vertex[2] for vertex in uploaded.positions) if backward else min(vertex[2] for vertex in uploaded.positions))
            if backward:
                a=math.radians(p['camera_yaw_degrees'])/2;pose=Pose(orientation_xyzw=(0.,math.sin(a),0.,math.cos(a)))
        if case=='rough_quartet':
            # Four separated closed solid plates. No alpha mask or thin wall.
            for i,(center,r) in enumerate(zip(p['plate_centers_x_m'],p['roughness'])):
                mesh=box(root,f'rough-{i}',(center-.25,-.8,-3.2),(center+.25,.8,-3.))
                mat=DielectricMaterial(f'rough-{i}',(1.,)*3,0.,r,ior=1.5)
                meshes.append(mesh);materials.append(mat);instances.append(Instance(7+i,mesh.id,mat.id,mesh.id))
            # Replace the initial z=-3 terminal by a background behind the plates.
            panel_meshes,material,panel_instances,normal=_panels(root/'background',z=-5.,alias_scale=.1,detail_scale=.1)
            meshes=[m for m in meshes if m.id not in ('alias','detail')]+list(panel_meshes)
            instances=[i for i in instances if i.id<21]+list(panel_instances)
            extra['panel_meshes']=panel_meshes
    scene=VisualScene('b3a-'+case,tuple(meshes),tuple(materials),tuple(instances),lights)
    translation=motion_index*.125
    # Controlled motion moves camera laterally by an explicitly frozen fraction
    # of a projected pixel. It is separate from the real300-timepoint movie.
    if motion_index:
        pose=replace(pose,position_m=(translation*3./p['focal_px'],0.,0.))
    frame,_=exposure(scene,width=w,height=h,camera_pose=pose,revision=motion_index,time_s=motion_index/30.)
    camera=Camera('b3a-'+case+'-view',frame.key,pose,w,h,p['focal_px'],p['focal_px'],w/2,h/2,.01,100.)
    masks={}
    for name in ('alias','detail'):
        if p.get(name+'_roi_xyxy'):masks[name]=rectangle_roi(w,h,p[name+'_roi_xyxy'])
    for i,bounds in enumerate(p.get('rough_rois_xyxy',())):masks['rough_'+str(i)]=rectangle_roi(w,h,bounds)
    extra['camera_media']=camera_media
    return scene,frame,camera,studio,masks,extra


def controlled_film_scene(root):
    """B3 material/UV variant; B2 trajectory and closed sphere geometry retained."""
    scene,poses=demo_scene(Path(root)/'base')
    texture=write_texture(root,'color')
    mesh=write_uv_quad(root,'film-texture-board',((-4.,-2.5,-5.),(4.,-2.5,-5.),(4.,2.8,-5.),(-4.,2.8,-5.)),
                       ((-8.,-5.),(8.,-5.),(8.,5.6),(-8.,5.6)),(0.,0.,1.))
    materials=tuple(replace(m,roughness=.05 if m.id=='water' else .15) if m.id in ('water','glass') else m
                    for m in scene.materials if m.id not in ('dark','light'))
    normal=write_texture(root,'normal')
    materials+=(TexturedMaterial('b3a-board',(1.,)*3,0.,1.,base_color_map=texture,normal_map=normal),)
    # Two additional real closed plates expose the remaining roughness controls
    # without changing any original sphere or camera/object trajectory.
    controls=[];control_instances=[]
    for index,(r,low,high) in enumerate(((0.,(-.18,.72,-3.9),(.18,.96,-3.7)),(.3,(-.18,-.96,-3.9),(.18,-.72,-3.7)))):
        control=box(root,'film-control-'+str(index),low,high)
        materials+=(DielectricMaterial('film-control-'+str(index),(1.,)*3,0.,r,ior=1.5),)
        controls.append(control);control_instances.append(Instance(30+index,control.id,control.id,control.id))
    meshes=tuple(m for m in scene.meshes if not m.id.startswith('checker'))+(mesh,*controls)
    instances=tuple(i for i in scene.instances if i.id<21)+(Instance(21,mesh.id,'b3a-board','board'),*control_instances)
    return VisualScene('b3a-controlled-film',meshes,materials,instances,scene.lights),poses


def analytic_panels(extra):
    """Decode exact float32 source points/UV into independent affine planes."""
    result=[]
    for mesh in extra['panel_meshes']:
        data=load_mesh(mesh);p=np.asarray(data.positions,dtype=float);uv=np.asarray(data.texcoords,dtype=float)
        # Quad edges0->1 and0->3; authored input remains planar after f32.
        e1=p[1]-p[0];e2=p[3]-p[0];normal=np.cross(e1,e2);normal/=np.linalg.norm(normal)
        result.append(dict(point=p[0],normal=normal,e1=e1,e2=e2,uv0=uv[0],uv1=uv[1]-uv[0],uv2=uv[3]-uv[0],
                           inv_gram=np.linalg.inv(np.array(((e1@e1,e1@e2),(e1@e2,e2@e2))))))
    return result
