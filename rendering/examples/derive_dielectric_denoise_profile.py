"""CPU-only global OIDN strength profile from preserved real native/full outputs.

No renderer is opened. Original RGB/AOV/reference samples are immutable links,
not newly acquired samples. Every representative is checked with real OIDN.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from phymeo_rendering.denoising import OIDNDenoiser
from _dielectric_b2_io import CompactStore
from capture_dielectric_b2 import png_bytes
from study_dielectric_denoise_strength import blend


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--oidn-library',type=Path,required=True)
    parser.add_argument('--strength',type=float,required=True)
    args=parser.parse_args()
    if not np.isfinite(args.strength) or not 0<args.strength<=1 or np.float32(args.strength)==0:
        parser.error('profile strength must be finite, positive and within1')
    source=args.source.resolve();store=CompactStore(args.output,maximum_bytes=768*1024*1024)
    original_config=json.loads((source/'static-run-configuration.json').read_text())
    original_manifest=json.loads((source/'static-captures.json').read_text())
    config=copy.deepcopy(original_config);manifest=copy.deepcopy(original_manifest)
    config.update(oidn_strength_requested=args.strength,oidn_strength_float32=float(np.float32(args.strength)),
        denoising_pipeline='real full OIDN outputs reused, then one global FP32 blend before unchanged exposure; no ROI-dependent weights',
        data_acquisition=dict(kind='CPU-derived strength profile',new_gpu_subcaptures=0,reused_original_gpu_subcaptures=2304,
            original_configuration=str(source/'static-run-configuration.json'),original_configuration_sha256=sha(source/'static-run-configuration.json'),
            original_manifest=str(source/'static-captures.json'),original_manifest_sha256=sha(source/'static-captures.json'),
            raw_mean_guides_reference='immutable original archives linked by absolute path, not reacquired',
            neural_outputs='actual original full-strength OIDN reused for all8seeds; actual API equivalence rerun on4 representative complete frames'),
        postprocess_driver_sha256=sha(__file__))
    store.json('static-run-configuration.json',config)
    manifest['data_acquisition']=config['data_acquisition']
    equivalence={};began=time.perf_counter()
    with OIDNDenoiser(args.oidn_library) as oidn:
        for case,metadata in manifest['cases'].items():
            metadata['roi_masks_path']=str(source/(case+'-roi-masks.npz'))
            metadata['roi_masks_sha256']=sha(metadata['roi_masks_path'])
            original_complete=original_manifest['cases'][case]['measurements'][0]['representative']['complete']
            if sha(original_complete['path'])!=original_complete['sha256']:raise ValueError('source representative hash mismatch')
            with np.load(original_complete['path']) as values:
                actual=oidn.denoise(values['mean'][...,:3],albedo=values['mean_guides'][...,:3],normal=values['mean_guides'][...,4:7],strength=args.strength)
                expected=blend(values['mean'][...,:3],values['denoised'],args.strength)
                exact=np.array_equal(actual.rgb,expected)
                if not exact:raise RuntimeError('real OIDN strength API does not exactly match CPU derivation')
                full_hash=hashlib.sha256(values['denoised'].tobytes()).hexdigest()
                if actual.metadata['full_filter_rgb_sha256']!=full_hash:raise RuntimeError('rerun full OIDN differs from original full output')
                equivalence[case]=dict(exact_float32_pixels=True,full_filter_hash_equal=True,new_inference=actual.metadata,
                    original_complete=original_complete,derived_rgb_sha256=hashlib.sha256(expected.tobytes()).hexdigest())
                representative=store.npz(case+'-representative-strength.npz',raw=values['raw'],mean=values['mean'],denoised=expected)
                pictures={}
                for name,image in (('raw',values['raw'][...,:3]),('mean',values['mean'][...,:3]),('denoised',expected)):
                    pictures[name]=store.write(case+'-'+name+'.png',png_bytes(image,metadata['exposure'],metadata['display_transform']))
            for index,receipt in enumerate(metadata['measurements']):
                if sha(receipt['roi']['path'])!=receipt['roi']['sha256']:raise ValueError('source ROI archive hash mismatch')
                with np.load(receipt['roi']['path']) as values:
                    derived=blend(values['mean'],values['denoised'],args.strength)
                archive=store.npz(f'{case}-seed-{receipt["seed"]}-strength-roi.npz',denoised=derived)
                receipt['derived_denoised']=dict(kind='global-fp32-strength-v1',**archive,source_roi_sha256=receipt['roi']['sha256'],
                    strength_float32=float(np.float32(args.strength)),scope='same weight applied pointwise to every native pixel; CPU derivation, zero new GPU samples')
                receipt['original_full_oidn_metadata']=receipt['oidn']
                receipt['oidn']=dict(receipt['oidn'],strength_requested=args.strength,strength=float(np.float32(args.strength)),
                    full_filter_executed_in_original_capture=True,new_inference_for_this_roi=False,
                    strength_formula='float32((1-a)*nativeMean + a*realFullOIDN), global before exposure')
                if index==0:
                    receipt['representative']=dict(complete=representative,png=pictures,
                        guide_arrays_reused_from=original_complete,original_full_oidn_complete=original_complete)
            store.json(case+'-captures.json',metadata)
    store.json('static-captures.json',manifest)
    store.json('actual-api-equivalence.json',dict(schema='phymeo-oidn-strength-api-proof-v1',new_gpu_subcaptures=0,
        new_cpu_oidn_inferences=4,cases=equivalence,wall_seconds=time.perf_counter()-began))
    store.json('static-run-complete.json',dict(completed=True,kind='CPU-derived static profile',new_gpu_subcaptures=0,
        reused_original_gpu_subcaptures=2304,actual_api_equivalence_inferences=4,original_native_binary=config['native_binary'],storage=store.check()))
    print(json.dumps(dict(output=str(store.root),new_gpu_subcaptures=0,actual_api_exact_cases=list(equivalence),storage=store.check())))


if __name__=='__main__':main()
