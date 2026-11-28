"""Measure B1 captures against explicitly identified reference sources.

No beauty image is filtered. The generated statistics operate on untouched HDR.
High-detail/high-sample native self-references are labelled as such.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from _dielectric_quality import (slanted_edge_coverage,prism_transmittance_reference,
    image_error,seed_noise,interior_gradient_error,temporal_residual)


def load_manifest(path):
    data=json.loads(path.read_text(encoding='utf-8'))
    for shot in data['shots']:
        with np.load(shot['raw_npz']) as source:shot['_rgb']=source['rgba'][...,:3].astype(float)
    return data


def matches(manifest,case,frame=0):
    return [s for s in manifest['shots'] if s['case']==case and s['frame']==frame]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--captures',type=Path,required=True)
    parser.add_argument('--reference',default='reference')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    manifests={p.parent.name:load_manifest(p) for p in sorted(args.captures.glob('*/captures.json'))}
    result=dict(schema='phymeo-b1-image-quality-v1',variants={},reference_types=dict(
        opaque_edge='independent exact projected polygon/pixel area; normalized with captured endpoint radiances',
        prism='independent analytic convex-volume intersection/Beer law with 32/64-axis pixel quadrature',
        sphere='high-detail high-sample native self-reference; not an independent complete renderer'),
        reference_variant=args.reference,limitations=[
            'interior gradient error jointly measures faceting, sampling and MC error',
            'seed variance is not a confidence interval or proof of IID samples',
            'silhouette band error includes real polygonal silhouette differences',
            'B1 is not temporal denoising, full GI or a final photorealism acceptance'])
    reference=manifests.get(args.reference)
    reference_shots=matches(reference,'sphere-high') if reference else []
    sphere_reference=np.mean([s['_rgb'] for s in reference_shots],axis=0) if reference_shots else None
    prism_reference=None
    for label,manifest in manifests.items():
        variant=dict(camera_samples=manifest['camera_samples'],transport_samples=manifest['transport_samples'],
            maximum_configured_paths_per_pixel=manifest['maximum_configured_paths_per_pixel'],
            smooth_optical_normals=manifest['smooth_optical_normals'],legacy=manifest['legacy'],
            library_sha256=manifest['library_sha256'],measurements={})
        edges=matches(manifest,'opaque-edge');full=matches(manifest,'opaque-full');empty=matches(manifest,'opaque-empty')
        if edges and full and empty:
            p=edges[0]['parameters']
            truth=slanted_edge_coverage(p['width'],p['height'],slope=p['pixel_slope'],intercept=p['pixel_intercept'])
            partial=(truth>1e-8)&(truth<1-1e-8)
            if not partial.any():raise RuntimeError('opaque reference contains no partial pixels')
            edge_mean=np.mean([s['_rgb'] for s in edges],axis=0)
            front=np.mean([s['_rgb'] for s in full],axis=0);back=np.mean([s['_rgb'] for s in empty],axis=0)
            denominator=back-front
            if (denominator[partial]<=1e-6).any():raise RuntimeError('opaque edge endpoints lack measurable radiance contrast')
            coverage=np.mean((back-edge_mean)/np.maximum(denominator,1e-12),axis=2)
            variant['measurements']['opaque_edge']=dict(reference=result['reference_types']['opaque_edge'],
                partial_pixel_count=int(partial.sum()),partial_pixels=image_error(coverage,truth,partial),
                coverage_outside_unit_interval=int(((coverage<-.001)|(coverage>1.001)).sum()))
        prisms=matches(manifest,'prism')
        if prisms:
            p=prisms[0]['parameters']
            if prism_reference is None:
                kwargs=dict(width=p['width'],height=p['height'],fx=p['fx'],fy=p['fy'],cx=p['cx'],cy=p['cy'],
                            side_slope=p['side_slope'],side_intercept=p['side_intercept'])
                coarse=prism_transmittance_reference(**kwargs,samples_per_axis=32)
                fine=prism_transmittance_reference(**kwargs,samples_per_axis=64)
                prism_reference=(fine,dict(maximum_absolute_difference=float(np.max(np.abs(fine-coarse))),
                                         mean_absolute_difference=float(np.mean(np.abs(fine-coarse))),quadrature_axes=[32,64]))
            truth,convergence=prism_reference
            mean=np.mean([s['_rgb'] for s in prisms],axis=0)
            target=np.repeat((.5*truth)[...,None],3,axis=2)
            variant['measurements']['prism']=dict(reference=result['reference_types']['prism'],
                quadrature_convergence=convergence,raw_hdr=image_error(mean,target))
        spheres=matches(manifest,'sphere-low')
        if spheres:
            camera=spheres[0]['camera'];h,w=spheres[0]['_rgb'].shape[:2]
            y,x=np.indices((h,w));radius=camera['fx_px']*.6/np.sqrt(3.**2-.6**2)
            radial=np.sqrt((x+.5-camera['cx_px'])**2+(y+.5-camera['cy_px'])**2)
            core=radial<radius*.65;silhouette=(radial>radius*.9)&(radial<radius*1.1)
            mean=np.mean([s['_rgb'] for s in spheres],axis=0)
            measurement=dict(reference=result['reference_types']['sphere'],interior_radius_fraction=.65,
                             silhouette_radius_band=[.9,1.1],projected_ideal_sphere_radius_px=float(radius))
            if len(spheres)>1:measurement['interior_seed_noise']=seed_noise([s['_rgb'] for s in spheres],core)
            if sphere_reference is not None:
                measurement['interior_hdr']=image_error(mean,sphere_reference,core)
                measurement['interior_gradient']=interior_gradient_error(mean,sphere_reference,core)
                measurement['silhouette_band_hdr']=image_error(mean,sphere_reference,silhouette)
                measurement['self_reference_seed_count']=len(reference_shots)
            variant['measurements']['sphere']=measurement
            frame_ids=sorted({s['frame'] for s in manifest['shots'] if s['case']=='sphere-low'})
            if len(frame_ids)>1 and reference:
                values=[];refs=[]
                for frame in frame_ids:
                    moving_reference=matches(reference,'sphere-high',frame)
                    if not moving_reference:break
                    values.append(np.mean([s['_rgb'] for s in matches(manifest,'sphere-low',frame)],axis=0))
                    refs.append(np.mean([s['_rgb'] for s in moving_reference],axis=0))
                if len(values)==len(frame_ids):measurement['matched_motion_residual']=temporal_residual(values,refs)
        times=np.array([s['capture_seconds'] for s in manifest['shots']])
        variant['timing']=dict(capture_count=len(times),mean_seconds=float(times.mean()),p50_seconds=float(np.quantile(times,.5)),p95_seconds=float(np.quantile(times,.95)))
        result['variants'][label]=variant
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(dict(output=str(args.output),variants=list(result['variants']))))


if __name__=='__main__':main()
