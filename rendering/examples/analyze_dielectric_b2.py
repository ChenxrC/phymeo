"""Measure predeclared B2 ROI samples without editing any beauty image."""
import argparse
import json
from pathlib import Path

import numpy as np
from phymeo_rendering.denoising_quality import (detail_contrast_quality,edge_displacement,
    linear_luminance,luminance_quality)
from _dielectric_b2_io import CompactStore
from _dielectric_quality import slanted_edge_coverage,prism_transmittance_reference
from capture_dielectric_b2 import validate_protocol


def reconstruct(values,indices,height,width):
    image = np.zeros((height*width,3),dtype=np.float64)
    image[indices] = values
    return image.reshape(height,width,3)


def read_case(root,name,metadata):
    width = metadata['camera']['width'];height = metadata['camera']['height']
    with np.load(root/(name+'-roi-masks.npz')) as source:
        indices = source['indices'];masks = {key:source[key].copy() for key in source.files if key!='indices'}
    stages = {name:[] for name in ('raw','mean','denoised')};references = [];halves = []
    for receipt in metadata['measurements']:
        with np.load(receipt['roi']['path']) as source:
            for stage in stages:stages[stage].append(reconstruct(source[stage],indices,height,width))
    for receipt in metadata['references']:
        with np.load(receipt['roi']['path']) as source:
            references.append(reconstruct(source['reference'],indices,height,width))
            halves.append(reconstruct(source['half_reference'],indices,height,width))
    return stages,references,halves,masks


def reference_discrepancy(references,halves,mask):
    n = len(references)//2
    first = np.mean(references[:n],axis=0);second = np.mean(references[n:],axis=0)
    mean = np.mean(references,axis=0);half = np.mean(halves,axis=0)
    return dict(reference_seeds=len(references),
        first_four_vs_last_four_luminance_rms=float(np.sqrt(np.mean((linear_luminance(first)[mask]-linear_luminance(second)[mask])**2))),
        half_batches_vs_full_batches_luminance_rms=float(np.sqrt(np.mean((linear_luminance(half)[mask]-linear_luminance(mean)[mask])**2))),
        interpretation='finite-native-reference discrepancies, not an independent renderer or a statistical confidence interval')


def analyze(root):
    run = json.loads((root/'static-run-configuration.json').read_text())
    protocol = run['protocol']
    validate_protocol(protocol)
    manifest = json.loads((root/'static-captures.json').read_text())
    if manifest.get('pilot'):
        raise ValueError('a one-seed pilot is not B2 image-quality acceptance')
    result = dict(schema='phymeo-b2-quality-v1',native_binary=run['native_binary'],protocol_sha256=run['protocol_sha256'],
        cases={},gates={},limitations=['native high-sample self-reference is finite and not an independent full renderer',
            'CPU OIDN is single-frame spatial denoising; no Q07 temporal reprojection/history',
            'fixed geometric ROI samples reconstructed only for measurement; missing non-ROI pixels are never used as display images'])
    for case,metadata in manifest['cases'].items():
        if [v['seed'] for v in metadata['measurements']] != protocol['seeds'] or [v['seed'] for v in metadata['references']] != protocol['reference_seeds']:
            raise ValueError('measurement/reference seed list differs from predeclared protocol')
        if any(v['batches'] != protocol['uniform_batches'] for v in metadata['measurements']) or any(v['batches'] != protocol['reference_batches'] for v in metadata['references']):
            raise ValueError('capture batch budget differs from protocol')
        stages,references,halves,masks = read_case(root,case,metadata)
        reference = np.mean(references,axis=0)
        averages = {name:np.mean(images,axis=0) for name,images in stages.items()}
        report = dict(rois={},reference_type='8 independent-seed high-sample native means; not an independent complete renderer')
        for name,mask in masks.items():
            roi = dict(stages={stage:luminance_quality(images,reference,mask) for stage,images in stages.items()},
                reference_discrepancy=reference_discrepancy(references,halves,mask))
            raw_std = roi['stages']['raw']['noise_rms_standard_deviation']
            roi['accumulated_to_raw_noise_std_ratio'] = roi['stages']['mean']['noise_rms_standard_deviation']/raw_std if raw_std>1e-12 else None
            roi['denoised_to_raw_noise_std_ratio'] = roi['stages']['denoised']['noise_rms_standard_deviation']/raw_std if raw_std>1e-12 else None
            report['rois'][name] = roi
        if case == 'film_frame0':
            for name in ('water_panel','glass_panel','all_highlights'):
                roi = report['rois'][name]
                ratio = roi['accumulated_to_raw_noise_std_ratio']
                result['gates'][name+'_accumulation_noise_at_least50percent_lower'] = ratio is not None and ratio<=.5
                for stage in ('mean','denoised'):
                    result['gates'][name+'_'+stage+'_luminance_bias_at_most3percent'] = abs(roi['stages'][stage]['relative_mean_luminance_bias'])<=.03
                roi['denoised_minus_accumulated_luminance_rmse'] = roi['stages']['denoised']['mean_luminance_rmse']-roi['stages']['mean']['mean_luminance_rmse']
            for stage in ('mean','denoised'):
                result['gates']['whole_object_'+stage+'_luminance_bias_at_most3percent'] = abs(report['rois']['whole_object']['stages'][stage]['relative_mean_luminance_bias'])<=.03
        if case in ('opaque_slanted_edge','transparent_slanted_edge'):
            p = metadata['parameters'];h,w = reference.shape[:2]
            expected = p['pixel_intercept']+p['pixel_slope']*(np.arange(h)+.5)
            if case == 'opaque_slanted_edge':
                # Frozen geometry guarantees x0..7 foreground and x88..95
                # background. These fixed calibration strips are never moved
                # after observing a denoised result.
                front = reference[:,:8].mean(axis=(1,2))[:,None]
                back = reference[:,88:].mean(axis=(1,2))[:,None]
                coverage = lambda image:(back-image.mean(axis=2))/(back-front)
                truth = slanted_edge_coverage(w,h,slope=p['pixel_slope'],intercept=p['pixel_intercept'])
                report['edge_reference'] = 'independent exact polygon/pixel area; fixed native-reference calibration strips x0..7 and x88..95'
            else:
                y,x = np.indices((h,w));length = .4*np.sqrt(1+((x+.5-p['cx'])/p['fx'])**2+((y+.5-p['cy'])/p['fy'])**2)
                denominator = .5*(1-np.exp(np.log(.0625)*length))
                coverage = lambda image:(.5-image.mean(axis=2))/denominator
                transmittance = prism_transmittance_reference(width=w,height=h,fx=p['fx'],fy=p['fy'],cx=p['cx'],cy=p['cy'],
                    side_slope=p['side_slope'],side_intercept=p['side_intercept'],samples_per_axis=64)
                truth = (.5-.5*transmittance)/denominator
                report['edge_reference'] = 'independent convex intersection/Beer with64-axis pixel quadrature; uniform environment0.5'
            report['edge_positions'] = {name:edge_displacement(coverage(image),truth,expected,radius=8.) for name,image in averages.items()}
            for stage in ('mean','denoised'):
                edge = report['edge_positions'][stage]
                result['gates'][case+'_'+stage+'_edge_shift_at_most_half_pixel'] = edge['valid'] and edge['maximum_absolute_shift_px']<=.5
        if case == 'detail_glass_checker':
            mask = masks['detail']
            report['detail'] = {name:detail_contrast_quality(image,reference,mask) for name,image in averages.items()}
            report['detail_per_seed'] = {name:[detail_contrast_quality(image,reference,mask) for image in images] for name,images in stages.items()}
            result['gates']['refracted_detail_denoised_contrast_at_least90percent'] = report['detail']['denoised']['reference_aligned_contrast_ratio']>=.9
            report['denoised_minus_accumulated_detail_rmse'] = report['detail']['denoised']['luminance_rmse']-report['detail']['mean']['luminance_rmse']
            report['denoised_minus_accumulated_gradient_error'] = report['detail']['denoised']['gradient_error_rms']-report['detail']['mean']['gradient_error_rms']
        result['cases'][case] = report
    result['omitted_predeclared_cases'] = sorted(set(protocol['scenes'])-set(manifest['cases']))
    result['numeric_thresholds_met'] = not result['omitted_predeclared_cases'] and all(result['gates'].values())
    result['final_acceptance'] = 'requires complete300-frame sequence, reference convergence, RMSE/structure review and visual ghosting/flicker check; numeric gates alone are insufficient'
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--captures',type=Path,required=True)
    parser.add_argument('--report-name',default='quality-metrics.json')
    args = parser.parse_args()
    result = analyze(args.captures)
    configuration = json.loads((args.captures/'static-run-configuration.json').read_text())
    store = CompactStore(args.captures,maximum_bytes=configuration.get('maximum_new_bytes',150*1024*1024))
    receipt = store.json(args.report_name,result)
    print(json.dumps(dict(report=receipt,gates=result['gates'],numeric_thresholds_met=result['numeric_thresholds_met'])))


if __name__=='__main__':main()
