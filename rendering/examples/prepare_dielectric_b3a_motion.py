"""Prepare all forty frozen matched-view CPU references without a GPU owner.

The optional explicitly audited CPU accelerator changes execution only. Every
physical timestamp retains full64x64/128x128 Gauss pixel integration. Reference
convergence is separate from native image-quality acceptance and from Q07.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from _dielectric_b2_io import CompactStore
from _dielectric_b3a_scene import fixture
from _dielectric_b3a_reference import validate_protocol,pixel_reference
from _dielectric_b3a_accel import load_accelerator,verify_accelerator


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def prepare(protocol,store,*,integrator=pixel_reference):
    results=dict(schema='phymeo-b3a-cpu-motion-reference-v1',cases={},complete=False,actual_gpu_owners=0,actual_gpu_subcaptures=0)
    for case in protocol['cases']:
        if case in ('rough_quartet','geometric_edge'):continue
        entries=[]
        for index in range(8):
            _,frame,camera,_,masks,extra=fixture(case,store.root/'assets'/case,protocol,motion_index=index)
            indices=np.flatnonzero(np.logical_or.reduce(list(masks.values())))
            work={name:{} for name in ('coarse','fine')};values={};start=time.perf_counter()
            for level in ('coarse','fine'):
                values[level]=integrator(case,camera,extra,indices,axis=protocol['cpu_reference'][level+'_gauss_legendre_axis'],work=work[level])
            convergence={}
            for name,mask in masks.items():
                selected=mask.reshape(-1)[indices];target=values['fine'][selected];difference=target-values['coarse'][selected]
                rms=float(np.sqrt(np.mean(target*target)));error=float(np.sqrt(np.mean(difference*difference)))
                relative=error/rms if rms else (0. if error==0 else None)
                convergence[name]=dict(relative_rgb_rms_discrepancy=relative,converged=relative is not None and relative<=.005)
            record=store.npz(f'reference/{case}/time-{index}.npz',indices=indices,**values)
            record.update(camera=asdict(camera),frame_key=asdict(frame.key),time_s=frame.time_s,
                analytic_work=work,convergence=convergence,wall_seconds=time.perf_counter()-start)
            entries.append(record)
            print(json.dumps(dict(cpu_motion_reference=case,index=index,all_rois_converged=all(v['converged'] for v in convergence.values()))),flush=True)
        results['cases'][case]=dict(references=entries,
            motion_scope='translation-only leaves infinite environment directions unchanged; no true environment-motion/Q07 evidence' if case=='environment_hdr' else 'same-camera CPU reference at eight actual translated physical states')
        store.json(case+'-cpu-motion-references.json',results['cases'][case])
    results['complete']=len(results['cases'])==5 and all(len(v['references'])==8 for v in results['cases'].values())
    results['all_rois_converged']=all(roi['converged'] for c in results['cases'].values() for ref in c['references'] for roi in ref['convergence'].values())
    store.json('cpu-motion-references.json',results)
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--reference-accelerator',type=Path);parser.add_argument('--reference-accelerator-audit',type=Path)
    args=parser.parse_args();p=read_json(args.protocol);validate_protocol(p)
    addendum=args.protocol.parent/'protocol-v1-motion-addendum.json'
    if not addendum.is_file() or read_json(addendum).get('protocol_sha256')!=digest(args.protocol):raise ValueError('motion requires approved matching pre-GPU addendum')
    integrator=pixel_reference;identity=dict(kind='inspectable Python binary64 CPU reference')
    if args.reference_accelerator or args.reference_accelerator_audit:
        if not args.reference_accelerator or not args.reference_accelerator_audit:raise ValueError('explicit accelerator and comparison audit required together')
        engine,identity=load_accelerator(args.reference_accelerator,args.reference_accelerator_audit,protocol_sha256=digest(args.protocol));integrator=engine.pixels
    store=CompactStore(args.output,maximum_bytes=p['retention']['maximum_bytes'],reserve_bytes=p['retention']['free_reserve_bytes'])
    configuration=dict(protocol_sha256=digest(args.protocol),motion_addendum_sha256=digest(addendum),protocol=p,
        scene_sha256=digest(Path(__file__).with_name('_dielectric_b3a_scene.py')),reference_sha256=digest(Path(__file__).with_name('_dielectric_b3a_reference.py')),
        driver_sha256=digest(__file__),reference_backend=identity,source='CPU mathematical reference only, no native device/capture/film')
    store.json('cpu-motion-reference-configuration.json',configuration);start=time.perf_counter()
    result=prepare(p,store,integrator=integrator)
    if args.reference_accelerator and verify_accelerator(args.reference_accelerator,args.reference_accelerator_audit,protocol_sha256=digest(args.protocol))!=identity:raise RuntimeError('CPU accelerator identity changed')
    for key,name in (('scene_sha256','_dielectric_b3a_scene.py'),('reference_sha256','_dielectric_b3a_reference.py')):
        if digest(Path(__file__).with_name(name))!=configuration[key]:raise RuntimeError('CPU oracle source changed during integration')
    store.json('cpu-motion-reference-complete.json',dict(complete=result['complete'],all_rois_converged=result['all_rois_converged'],
        wall_seconds=time.perf_counter()-start,reference_backend=identity,actual_gpu_subcaptures=0,storage=store.check()))


if __name__=='__main__':main()
