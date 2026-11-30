"""B3A scene-linear measurements against predeclared independent references.

No output image is edited. Native64-batch self references remain finite and
separate from CPU pixel integration. Missing data or an inapplicable reduction
cannot make a complete quality pass. L06 energy/BSDF/device contracts are an
external acceptance dependency, not inferred from a pleasant image.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from phymeo_rendering.denoising_quality import detail_contrast_quality,edge_displacement
from _dielectric_b2_io import CompactStore
from _dielectric_b3a_reference import validate_protocol
from _dielectric_quality import slanted_edge_coverage,temporal_residual


LUMA=np.array((.2126,.7152,.0722))
def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verified_npz(receipt):
    path=Path(receipt['path'])
    if sha(path)!=receipt['sha256']:raise ValueError('evidence SHA differs: '+str(path))
    with np.load(path) as loaded:return {key:loaded[key].copy() for key in loaded.files}


def reconstruct(values,indices,height,width):
    result=np.zeros((height*width,3),dtype=float);result[indices]=values[...,:3]
    return result.reshape(height,width,3)


def ratio(value,baseline,*,zero_zero=None):
    if not np.isfinite(value) or not np.isfinite(baseline) or value<0 or baseline<0:raise ValueError('invalid error metric')
    return value/baseline if baseline else (zero_zero if value==0 else None)


def compare_roi(off,on,reference,mask,*,detail=False):
    """Eight-seed means; zero response/baseline have explicit honest outcomes."""
    off=np.asarray(off,dtype=float);on=np.asarray(on,dtype=float);ref=np.asarray(reference,dtype=float)
    mask=np.asarray(mask,dtype=bool)
    if off.shape!=on.shape or off.ndim!=4 or off.shape[0]!=8 or off.shape[1:]!=ref.shape:
        raise ValueError('requires exactly8 paired seeds and matching reference')
    if mask.shape!=ref.shape[:2] or not mask.any() or not all(np.isfinite(v).all() for v in (off,on,ref)):
        raise ValueError('nonfinite or empty frozen comparison')
    means={'off':off.mean(axis=0),'on':on.mean(axis=0)};reports={}
    reference_mean=float((ref@LUMA)[mask].mean())
    for name,images in (('off',off),('on',on)):
        mean=means[name];lum=images@LUMA;delta=mean[mask]-ref[mask]
        observed_mean=float((mean@LUMA)[mask].mean());absolute_bias=abs(observed_mean-reference_mean)
        relative_bias=absolute_bias/abs(reference_mean) if reference_mean else (0. if absolute_bias==0 else None)
        reports[name]=dict(rgb_rmse=float(np.sqrt(np.mean(delta*delta))),mean_linear_luminance=observed_mean,
            reference_mean_linear_luminance=reference_mean,absolute_luminance_bias=absolute_bias,relative_luminance_bias=relative_bias,
            noise_rms_seed_standard_deviation=float(np.sqrt(np.var(lum[:,mask],axis=0,ddof=1).mean())),
            per_seed_rgb_rmse=[float(np.sqrt(np.mean((image[mask]-ref[mask])**2))) for image in images])
    reduction_ratio=ratio(reports['on']['rgb_rmse'],reports['off']['rgb_rmse'])
    gates={'on_brightness_bias_le3percent':reports['on']['relative_luminance_bias'] is not None and reports['on']['relative_luminance_bias']<=.03}
    if detail:
        if float(np.var((ref@LUMA)[mask]))<=1e-16:
            reports['detail_applicable']=False
            reports['detail_inapplicable_reason']='declared resolvable-detail ROI has constant/zero reference response; no contrast proof'
            gates.update(contrast_retained_ge90percent=False,rgb_error_increase_le2percent=False,gradient_error_increase_le2percent=False)
            return dict(stages=reports,gates=gates,rgb_rmse_on_over_off=reduction_ratio,reduction_applicable=False)
        contrasts={name:detail_contrast_quality(image,ref,mask) for name,image in means.items()}
        rmse_ratio=ratio(reports['on']['rgb_rmse'],reports['off']['rgb_rmse'],zero_zero=1.)
        gradient_ratio=ratio(contrasts['on']['gradient_error_rms'],contrasts['off']['gradient_error_rms'],zero_zero=1.)
        gates.update(contrast_retained_ge90percent=contrasts['on']['reference_aligned_contrast_ratio']>=.9,
            rgb_error_increase_le2percent=rmse_ratio is not None and rmse_ratio<=1.02,
            gradient_error_increase_le2percent=gradient_ratio is not None and gradient_ratio<=1.02)
        reports.update(detail=contrasts,detail_rgb_error_ratio=rmse_ratio,detail_gradient_error_ratio=gradient_ratio)
    else:
        gates['alias_rgb_error_reduced_ge20percent']=reduction_ratio is not None and reduction_ratio<=.8
    return dict(stages=reports,rgb_rmse_on_over_off=reduction_ratio,gates=gates,
        reduction_applicable=reports['off']['rgb_rmse']!=0,
        zero_policy='off/on error0/0 is no alias reduction evidence; detail0/0 is equal error and passes; any new error over zero fails',
        exposure='scene-linear before exposure/display; neither primary variant is denoised')


def native_reference_discrepancy(images,halves,mask):
    images=np.asarray(images);mean=images.mean(axis=0);half=np.asarray(halves).mean(axis=0)
    first=images[:4].mean(axis=0);last=images[4:].mean(axis=0)
    return dict(first4_vs_last4_rgb_rms=float(np.sqrt(np.mean((first[mask]-last[mask])**2))),
        half32_vs_full64_rgb_rms=float(np.sqrt(np.mean((half[mask]-mean[mask])**2))),
        identity='finite eight-seed64-batch native self-reference; not an independent full renderer or confidence interval')


def _case_arrays(metadata,p):
    camera=metadata['camera'];h,w=camera['height'],camera['width'];mask_data=verified_npz(metadata['masks'])
    indices=mask_data.pop('indices');masks=mask_data
    if not np.array_equal(indices,np.flatnonzero(np.logical_or.reduce(list(masks.values())))):raise ValueError('ROI union index contract differs')
    result={}
    for variant in ('off','on'):
        shots=metadata['variants'][variant];measurements=[s for s in shots if s['reference'] is False];references=[s for s in shots if s['reference'] is True]
        if [s['seed'] for s in measurements]!=p['seeds'] or [s['seed'] for s in references]!=p['reference_seeds']:raise ValueError('frozen measurement/reference seed set differs')
        if any(s['batches']!=8 or s['variant']!=variant for s in measurements) or any(s['batches']!=64 or s['variant']!=variant for s in references):raise ValueError('off/on sampling budget differs')
        values={key:[] for key in ('raw','mean','reference','half_reference','mean_guides')}
        for shot in measurements:
            data=verified_npz(shot['roi'])
            for key in ('raw','mean'):values[key].append(reconstruct(data[key],indices,h,w))
            values['mean_guides'].append(data['mean_guides'])
        for shot in references:
            data=verified_npz(shot['roi'])
            for key,source in (('reference','mean'),('half_reference','half_reference')):values[key].append(reconstruct(data[source],indices,h,w))
        result[variant]={key:np.asarray(v) for key,v in values.items()}
    if [s['state_sha256'] for s in metadata['variants']['off']]!=[s['state_sha256'] for s in metadata['variants']['on']]:raise ValueError('off/on physical scene state differs')
    return result,masks,indices


def analyze(root,cpu_root):
    run=read_json(root/'static-configuration.json');p=run['protocol'];validate_protocol(p)
    manifest=read_json(root/'static-captures.json');cpu=read_json(cpu_root/'cpu-references.json')
    cpu_run=read_json(cpu_root/'cpu-reference-configuration.json')
    for key in ('protocol_sha256','scene_sha256','reference_sha256'):
        if run[key]!=cpu_run[key]:raise ValueError('CPU reference inputs/protocol/source identity differs: '+key)
    result=dict(schema='phymeo-b3a-static-quality-v1',native_binary=run['native_binary'],protocol_sha256=run['protocol_sha256'],
        analysis_sha256=sha(__file__),cases={},gates={},complete=manifest.get('complete') is True,
        l06_acceptance='independent materials R/T/Jacobian/energy and native device gates required separately; images alone cannot pass L06',
        limitations=['raw/mean HDR only; no OIDN or generated image','CPU reference integrates declared controlled geometry/lighting, not a complete independent renderer',
            'source HDR/cube resampling discrepancy remains; no after-result photometric calibration','native reference finite discrepancy reported, not an independent oracle or CI',
            'GGX/normal-variance approximation failures remain failures; no roughness/seed/ROI/exposure substitution','Q07 temporal history not implemented'])
    for name in p['cases']:
        if name not in manifest.get('cases',{}):
            result['gates'][name+'/required_case_present']=False;continue
        metadata=manifest['cases'][name];arrays,masks,indices=_case_arrays(metadata,p);h,w=next(iter(masks.values())).shape
        report=dict(rois={},native_self_reference={})
        for variant in ('off','on'):
            report['native_self_reference'][variant]={roi:native_reference_discrepancy(arrays[variant]['reference'],arrays[variant]['half_reference'],mask) for roi,mask in masks.items()}
        if name in cpu:
            ref_entry=cpu[name];data=verified_npz(ref_entry['reference'])
            if not np.array_equal(data['indices'],indices):raise ValueError('CPU and native ROI coordinates differ')
            reference=reconstruct(data['fine'],indices,h,w)
            result['gates'][name+'/independent_pixel_reference_converged']=ref_entry['converged'] is True
            report['reference']=ref_entry
            for roi,mask in masks.items():
                selected=mask.reshape(-1)[indices]
                discrepancy=float(np.sqrt(np.mean((data['fine'][selected]-data['coarse'][selected])**2)))
                scale=float(np.sqrt(np.mean(data['fine'][selected]**2)))
                convergence=ratio(discrepancy,scale,zero_zero=0.)
                result['gates'][name+'/'+roi+'/pixel_reference_converged']=convergence is not None and convergence<=.005
                metrics=compare_roi(arrays['off']['mean'],arrays['on']['mean'],reference,mask,detail=roi=='detail')
                metrics['reference_relative_rms_discrepancy']=convergence
                report['rois'][roi]=metrics
                result['gates'].update({name+'/'+roi+'/'+key:value for key,value in metrics['gates'].items()})
        elif name=='geometric_edge':
            exact=slanted_edge_coverage(w,h,slope=.375,intercept=32.125)
            expected=.375*(np.arange(h)+.5)+32.125
            exact_positions={}
            for variant in ('off','on'):
                coverage=np.asarray(arrays[variant]['mean_guides']).mean(axis=0)[:,3].reshape(h,w)
                positions=edge_displacement(coverage,exact,expected)
                yy,xx=np.indices((h,w));band=abs(xx+.5-(.375*(yy+.5)+32.125))<=2
                exact_positions[variant]=dict(edge=positions,contour_band_coverage_rmse=float(np.sqrt(np.mean((coverage[band]-exact[band])**2))),
                    identity='same-sample first opaque terminal coverage on an opaque-only scene; independent exact polygon/pixel area; pixel-centre depth/ID are not substituted')
            report['exact_edge']=exact_positions
            on=exact_positions['on']['edge'];result['gates'][name+'/edge_shift_le_half_pixel']=on['valid'] and on['maximum_absolute_shift_px']<=.5
        elif name=='rough_quartet':
            report['detail_metrics_scope']='diagnostics_only: declared rough_rois use a finite native reference; no detail ROI is declared here; independent BSDF gates remain separate'
            for roi,mask in masks.items():
                ref=arrays['off']['reference'].mean(axis=0)
                # Finite native result is clearly separate; independent CPU
                # BSDF correctness is not inferred from this mean agreement.
                report['rois'][roi]=compare_roi(arrays['off']['mean'],arrays['on']['mean'],ref,mask,detail=True)
                bias=report['rois'][roi]['stages']['on']['relative_luminance_bias']
                result['gates'][name+'/'+roi+'/finite_reference_brightness_le3percent']=bias is not None and bias<=.03
        else:
            result['gates'][name+'/independent_reference_present']=False
        result['cases'][name]=report
    result['q08_numeric_thresholds_met']=bool(result['gates']) and all(result['gates'].values()) and result['complete'] and set(manifest['cases'])==set(p['cases'])
    result['batch_acceptance_complete']=False
    result['batch_acceptance_scope']='root must additionally audit device/optics, product+source identity, full movie decode/resources and motion; this static report cannot publish a complete batch pass'
    return result


def analyze_motion(root):
    run=read_json(root/'motion-configuration.json');p=run['protocol'];validate_protocol(p)
    captures=read_json(root/'motion-captures.json');result=dict(cases={},gates={},complete=captures['complete'] is True and captures.get('actual_subcaptures')==5120 and captures.get('actual_owners')==80,
        interpretation='matched-camera residual changes include finite seed error; physical adjacent movie differences are not pure noise; not Q07')
    for case,data in captures['cases'].items():
        stored=verified_npz(data['roi_indices']);indices=stored.pop('indices');masks=stored;h,w=next(iter(masks.values())).shape
        refs=[verified_npz(item) for item in data['references']]
        if len(refs)!=8 or any(not np.array_equal(v['indices'],indices) for v in refs):raise ValueError('motion requires8 matched reference times/ROI coordinates')
        if len(data['shots'])!=128:raise ValueError('motion must retain all2x8x8 case exposures, without duplicates or extras')
        sequences={variant:[] for variant in ('off','on')}
        for index in range(8):
            paired={}
            identities={}
            for variant in sequences:
                shots=[s for s in data['shots'] if s['index']==index and s['variant']==variant]
                if [s['seed'] for s in shots]!=p['seeds']:raise ValueError('motion requires8 unchanged independent seeds at each time')
                if any(s.get('actual_subcaptures')!=8 for s in shots):raise ValueError('motion eight-batch budget differs')
                for shot in shots:
                    if shot['frame']['key']['revision']!=index or shot['frame']['time_s']!=index/30. or shot['camera']!=data['references'][index]['camera']:
                        raise ValueError('motion receipt physical camera/time differs from independent reference')
                identities[variant]=[s['state_sha256'] for s in shots]
                paired[variant]=[reconstruct(verified_npz(s['roi'])['mean'],indices,h,w) for s in shots]
                sequences[variant].append(np.mean(paired[variant],axis=0))
            if identities['off']!=identities['on']:raise ValueError('motion off/on physical state differs')
            reference=reconstruct(refs[index]['fine'],indices,h,w)
            for roi,mask in masks.items():
                selected=mask.reshape(-1)[indices]
                error=float(np.sqrt(np.mean((refs[index]['fine'][selected]-refs[index]['coarse'][selected])**2)))
                scale=float(np.sqrt(np.mean(refs[index]['fine'][selected]**2)))
                convergence=ratio(error,scale,zero_zero=0.)
                result['gates'][f'{case}/{index}/{roi}/reference_converged']=convergence is not None and convergence<=.005
                comparison=compare_roi(paired['off'],paired['on'],reference,mask,detail=roi=='detail')
                result['cases'].setdefault(case,{}).setdefault('timepoints',[]).append(dict(index=index,roi=roi,**comparison))
                result['gates'].update({f'{case}/{index}/{roi}/{k}':v for k,v in comparison['gates'].items()})
        reference_images=[reconstruct(ref['fine'],indices,h,w) for ref in refs]
        result['cases'][case]['residuals']={variant:{roi:temporal_residual(np.asarray(images)[:,mask],np.asarray(reference_images)[:,mask]) for roi,mask in masks.items()} for variant,images in sequences.items()}
        if case=='environment_hdr':
            result['cases'][case]['motion_scope']='translation-only camera leaves infinite environment directions unchanged: zero true scene motion here; repeated spatial sampling/reset diagnostic only, not additional motion-alias or Q07 evidence'
    required={name for name in p['cases'] if name not in ('rough_quartet','geometric_edge')}
    result['motion_numeric_thresholds_met']=bool(result['gates']) and all(result['gates'].values()) and result['complete'] and set(captures['cases'])==required
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--cpu-reference-root',type=Path);parser.add_argument('--motion',action='store_true')
    args=parser.parse_args()
    if not args.motion and not args.cpu_reference_root:raise ValueError('static analysis requires explicit frozen CPU reference root')
    report=analyze_motion(args.root) if args.motion else analyze(args.root,args.cpu_reference_root)
    run=read_json(args.root/('motion-configuration.json' if args.motion else 'static-configuration.json'))
    store=CompactStore(args.root,maximum_bytes=run['protocol']['retention']['maximum_bytes'],reserve_bytes=run['protocol']['retention']['free_reserve_bytes'])
    receipt=store.json('motion-quality.json' if args.motion else 'static-quality.json',report)
    numeric_met=report.get('motion_numeric_thresholds_met',report.get('q08_numeric_thresholds_met'))
    print(json.dumps(dict(report=receipt,numeric_thresholds_met=numeric_met)))
    if numeric_met is not True:raise SystemExit(1)



if __name__=='__main__':main()
