"""Global, pointwise FP32 strength study from real native/OIDN samples.

No renderer is opened, no ROI mask is changed, and no source image is replaced.
One alpha applies to every pixel of every scene. It is never a spatial patch.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from phymeo_rendering.denoising_quality import (luminance_quality,detail_contrast_quality,edge_displacement)
from _dielectric_b2_io import CompactStore
from _dielectric_quality import slanted_edge_coverage,prism_transmittance_reference
from analyze_dielectric_b2 import read_case
from capture_dielectric_b2 import png_bytes


ALPHAS = (0.,.1,.25,.5,1.)


def blend(mean,filtered,alpha):
    a = np.float32(alpha)
    return (np.asarray(mean,dtype='<f4')*(np.float32(1)-a)+np.asarray(filtered,dtype='<f4')*a).astype('<f4')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--captures',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args();root=args.captures
    store = CompactStore(args.output,maximum_bytes=32*1024*1024)
    original = json.loads((root/'quality-metrics.json').read_text())
    manifest = json.loads((root/'static-captures.json').read_text())
    result = dict(schema='phymeo-global-oidn-strength-study-v1',source_metrics=str(root/'quality-metrics.json'),
        source_metrics_sha256=hashlib.sha256((root/'quality-metrics.json').read_bytes()).hexdigest(),
        native_binary=original['native_binary'],protocol_sha256=original['protocol_sha256'],
        alpha_candidates=ALPHAS,formula='float32((1-a)*nativeMean + a*realFullOIDN), same a on every pixel',
        additional_protection=dict(detail_ensemble_rmse_ratio_max=1.01,detail_gradient_ratio_max=1.01,
            contour='retain original0.5px/B1-band gates and report complete mean/candidate bands for visual review'),
        phases='CPU-only study of actual persisted8seed means and actual full OIDN outputs; no new neural inference or GPU sampling in this study',
        candidates={str(a):dict(strength_requested=a,strength_float32=float(np.float32(a)),original_gates=dict(original['gates']),cases={}) for a in ALPHAS})
    for case,metadata in manifest['cases'].items():
        stages,references,_,masks = read_case(root,case,metadata)
        reference = np.mean(references,axis=0)
        if case in ('opaque_slanted_edge','transparent_slanted_edge'):
            p=metadata['parameters'];h,w=reference.shape[:2]
            expected=p['pixel_intercept']+p['pixel_slope']*(np.arange(h)+.5)
            band=abs(np.arange(w)[None,:]+.5-expected[:,None])<=2.
            if case=='opaque_slanted_edge':
                front=reference[:,:8].mean(axis=(1,2))[:,None];back=reference[:,88:].mean(axis=(1,2))[:,None]
                coverage=lambda image:(back-image.mean(axis=2))/(back-front)
                truth=slanted_edge_coverage(w,h,slope=p['pixel_slope'],intercept=p['pixel_intercept'])
            else:
                y,x=np.indices((h,w));length=.4*np.sqrt(1+((x+.5-p['cx'])/p['fx'])**2+((y+.5-p['cy'])/p['fy'])**2)
                denominator=.5*(1-np.exp(np.log(.0625)*length))
                coverage=lambda image:(.5-image.mean(axis=2))/denominator
                trans=prism_transmittance_reference(width=w,height=h,fx=p['fx'],fy=p['fy'],cx=p['cx'],cy=p['cy'],
                    side_slope=p['side_slope'],side_intercept=p['side_intercept'],samples_per_axis=64)
                truth=(.5-.5*trans)/denominator
        for alpha in ALPHAS:
            candidate=result['candidates'][str(alpha)]
            values=[blend(mean,filtered,alpha) for mean,filtered in zip(stages['mean'],stages['denoised'])]
            average=np.mean(values,axis=0,dtype=np.float64)
            report={}
            if case=='film_frame0':
                for name in ('water_panel','glass_panel','all_highlights','whole_object'):
                    quality=luminance_quality(values,reference,masks[name])
                    quality['noise_std_ratio_to_raw']=quality['noise_rms_standard_deviation']/original['cases'][case]['rois'][name]['stages']['raw']['noise_rms_standard_deviation']
                    report[name]=quality
                    candidate['original_gates'][name+'_denoised_luminance_bias_at_most3percent']=abs(quality['relative_mean_luminance_bias'])<=.03
            if case in ('opaque_slanted_edge','transparent_slanted_edge'):
                report['edge']=edge_displacement(coverage(average),truth,expected,radius=8.)
                report['coverage_band_rmse']=float(np.sqrt(np.mean((coverage(average)[band]-truth[band])**2)))
                prior=original['cases'][case]['contour_band']
                report['native_mean_coverage_band_rmse']=prior['coverage_rmse']['mean']
                report['B1_coverage_band_rmse']=prior['frozen_b1_coverage_rmse']
                report['native_mean_edge_max_shift_px']=original['cases'][case]['edge_positions']['mean']['maximum_absolute_shift_px']
                candidate['original_gates'][case+'_denoised_edge_shift_at_most_half_pixel']=report['edge']['valid'] and report['edge']['maximum_absolute_shift_px']<=.5
                candidate['original_gates'][case+'_denoised_band_rmse_not_worse_than_frozen_B1']=report['coverage_band_rmse']<=report['B1_coverage_band_rmse']
            if case=='detail_glass_checker':
                report['detail']=detail_contrast_quality(average,reference,masks['detail'])
                prior=original['cases'][case]['detail']['mean']
                report['ensemble_rmse_ratio_to_native_mean']=report['detail']['luminance_rmse']/prior['luminance_rmse']
                report['gradient_ratio_to_native_mean']=report['detail']['gradient_error_rms']/prior['gradient_error_rms']
                candidate['original_gates']['refracted_detail_denoised_contrast_at_least90percent']=report['detail']['reference_aligned_contrast_ratio']>=.9
            candidate['cases'][case]=report
        # Representative whole-frame PNGs come from the persisted actual seed0
        # full images, rather than a synthetic reconstruction of ROI-only data.
        representative=metadata['measurements'][0]['representative']['complete']['path']
        with np.load(representative) as full:
            for alpha in ALPHAS:
                candidate=blend(full['mean'][...,:3],full['denoised'],alpha)
                store.write(case+'-alpha-'+str(alpha).replace('.','p')+'.png',png_bytes(candidate,metadata['exposure'],metadata['display_transform']))
    for alpha in ALPHAS:
        candidate=result['candidates'][str(alpha)]
        detail=candidate['cases']['detail_glass_checker']
        candidate['original_numeric_gates_met']=all(candidate['original_gates'].values())
        candidate['detail_protection_met']=detail['ensemble_rmse_ratio_to_native_mean']<=1.01 and detail['gradient_ratio_to_native_mean']<=1.01
        candidate['eligible_numeric']=candidate['original_numeric_gates_met'] and candidate['detail_protection_met']
    eligible=[a for a in ALPHAS if a>0 and result['candidates'][str(a)]['eligible_numeric']]
    result['highest_nonzero_numeric_candidate']=max(eligible) if eligible else None
    result['final_acceptance']='pending contour visual review, explicit public API implementation and original-film300-frame verification; alpha0 is never denoising completion'
    store.json('strength-study.json',result)
    print(json.dumps(dict(report=str(store.root/'strength-study.json'),highest_nonzero_numeric_candidate=result['highest_nonzero_numeric_candidate'],
        candidates={k:dict(eligible=v['eligible_numeric'],detail=v['cases']['detail_glass_checker'],
            contours={case:v['cases'][case] for case in ('opaque_slanted_edge','transparent_slanted_edge')}) for k,v in result['candidates'].items()})))


if __name__=='__main__':main()
