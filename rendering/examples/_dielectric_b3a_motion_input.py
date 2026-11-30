"""Read-only consumption of frozen CPU references, before native acquisition."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from _dielectric_b3a_reference import validate_protocol


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def expected_camera(protocol,case,index):
    p=protocol['cases'][case];w,h=p['size'];f=p['focal_px']
    key=dict(scene_key='b3a-'+case,world_id='authored-dielectric',epoch=0,revision=index,tick=index,phase='authored')
    a=math.radians(p.get('camera_yaw_degrees',0.))/2
    return dict(id='b3a-'+case+'-view',frame_key=key,world_pose=dict(position_m=[index*.125*3./f,0.,0.],
        orientation_xyzw=[0.,math.sin(a),0.,math.cos(a)]),width=w,height=h,fx_px=f,fy_px=f,cx_px=w/2,cy_px=h/2,near_m=.01,far_m=100.)


def load_motion_reference(root,protocol,*,protocol_sha256,motion_addendum_sha256):
    root=Path(root);configuration_path=root/'cpu-motion-reference-configuration.json';manifest_path=root/'cpu-motion-references.json'
    configuration=read(configuration_path);manifest=read(manifest_path);validate_protocol(configuration['protocol'])
    if configuration['protocol']!=protocol or configuration.get('protocol_sha256')!=protocol_sha256 or configuration.get('motion_addendum_sha256')!=motion_addendum_sha256:
        raise ValueError('precomputed motion protocol/addendum differs')
    for key,name in (('scene_sha256','_dielectric_b3a_scene.py'),('reference_sha256','_dielectric_b3a_reference.py'),('driver_sha256','prepare_dielectric_b3a_motion.py')):
        if configuration.get(key)!=sha(Path(__file__).with_name(name)):raise ValueError('precomputed CPU reference source differs: '+name)
    if manifest.get('schema')!='phymeo-b3a-cpu-motion-reference-v1' or manifest.get('complete') is not True or manifest.get('actual_gpu_owners')!=0 or manifest.get('actual_gpu_subcaptures')!=0:
        raise ValueError('requires complete CPU-only motion reference, no native source substitution')
    required={name for name in protocol['cases'] if name not in ('rough_quartet','geometric_edge')}
    if set(manifest.get('cases',{}))!=required:raise ValueError('all five independent motion reference cases required')
    files=[]
    for case in protocol['cases']:
        if case not in required:continue
        entries=manifest['cases'][case]['references']
        if len(entries)!=8:raise ValueError('requires all eight reference timestamps')
        w,h=protocol['cases'][case]['size'];masks={}
        for name in ('alias','detail'):
            bounds=protocol['cases'][case].get(name+'_roi_xyxy')
            if bounds:
                x0,y0,x1,y1=bounds;mask=np.zeros((h,w),dtype=bool);mask[y0:y1,x0:x1]=True;masks[name]=mask
        expected=np.flatnonzero(np.logical_or.reduce(list(masks.values())))
        for index,item in enumerate(entries):
            camera=expected_camera(protocol,case,index)
            if item.get('camera')!=camera or item.get('frame_key')!=camera['frame_key'] or item.get('time_s')!=index/30.:
                raise ValueError('precomputed motion physical camera/time differs')
            path=Path(item['path'])
            if sha(path)!=item['sha256']:raise ValueError('precomputed motion reference hash differs')
            with np.load(path) as data:
                if set(data.files)!={'indices','coarse','fine'} or not np.array_equal(data['indices'],expected):raise ValueError('precomputed motion ROI coordinates differ')
                fine=data['fine'];coarse=data['coarse']
                if fine.shape!=(len(expected),3) or coarse.shape!=fine.shape or not np.isfinite(fine).all() or not np.isfinite(coarse).all() or (fine<0).any() or (coarse<0).any():raise ValueError('invalid precomputed mathematical RGB')
                for name,mask in masks.items():
                    selected=mask.reshape(-1)[expected];scale=float(np.sqrt(np.mean(fine[selected]**2)));error=float(np.sqrt(np.mean((fine[selected]-coarse[selected])**2)))
                    if error>(.005*scale) or scale==0 and error!=0:raise ValueError('precomputed pixel reference has not met frozen convergence')
            files.append(dict(path=str(path.resolve()),sha256=item['sha256']))
    backend=configuration.get('reference_backend',{})
    for item in backend.get('files',[]):
        if sha(item['path'])!=item['sha256']:raise ValueError('precomputed CPU engine evidence changed')
    if backend.get('audit_path') and sha(backend['audit_path'])!=backend.get('audit_sha256'):raise ValueError('CPU comparison audit changed')
    return manifest['cases'],dict(kind='reused precomputed CPU64x64/128x128 matched-view references',root=str(root.resolve()),
        configuration_sha256=sha(configuration_path),manifest_sha256=sha(manifest_path),files=files,reference_backend=backend,
        actual_new_gpu_reference_subcaptures=0,actual_new_cpu_quadrature_in_consumer=0,
        scope='full independently integrated pixel values reused by hash; no GPU/rendered reference, source calibration or cross-time averaging')
