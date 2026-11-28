"""CPU analytic checker fixtures test consumer gates, not fake GPU/OIDN quality."""
import copy
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

try:
    import numpy as np
    import PIL
except ImportError:
    np = None

sys.path.insert(0,str(Path(__file__).parents[1]/'examples'))
if np is not None:
    from capture_dielectric_b2 import validate_protocol
    from analyze_dielectric_b2 import analyze


def protocol():
    return dict(schema='phymeo-b2-quality-protocol-v1',seeds=[0,7,19,42,59,71,83,97],
        reference_seeds=[113,127,139,151,163,179,191,211],uniform_batches=8,reference_batches=64,
        camera_samples=16,fresnel_paths=8,max_events=32,smooth_normals=True,
        scenes={name:{} for name in ('film_frame0','opaque_slanted_edge','transparent_slanted_edge','detail_glass_checker')},
        animation=dict(output_frames=300,fps=30,seconds=10.,width=960,height=540,batches_per_timepoint=8),
        targets=dict(accumulated_highlight_seed_std_ratio_max=.5,mean_linear_luminance_relative_bias_max=.03,
            edge_shift_px_max=.5,refracted_detail_contrast_reference_ratio_min=.9))


@unittest.skipUnless(np is not None,'B2 example consumers need optional NumPy/Pillow')
class B2DriverContractTests(unittest.TestCase):
    def fixture(self,root,*,erase_detail=False):
        p = protocol();name = 'detail_glass_checker'
        (root/'static-run-configuration.json').write_text(json.dumps(dict(protocol=p,protocol_sha256='CPU-unit-fixture',native_binary={'source':'analytic checker CPU fixture, not native capture'})))
        reference = np.repeat(((np.indices((4,8))[1]//2)%2)[...,None],3,axis=2).astype('<f4')
        indices = np.arange(32,dtype='<u4')
        np.savez_compressed(root/(name+'-roi-masks.npz'),indices=indices,detail=np.ones((4,8),bool))
        records = [];refs = []
        for seed in p['seeds']:
            path = root/f'measure-{seed}.npz'
            denoised = np.full_like(reference,.5) if erase_detail else reference
            np.savez_compressed(path,raw=reference.reshape(-1,3),mean=reference.reshape(-1,3),denoised=denoised.reshape(-1,3))
            records.append(dict(seed=seed,batches=8,roi={'path':str(path)}))
        for seed in p['reference_seeds']:
            path = root/f'reference-{seed}.npz'
            np.savez_compressed(path,reference=reference.reshape(-1,3),half_reference=reference.reshape(-1,3))
            refs.append(dict(seed=seed,batches=64,roi={'path':str(path)}))
        manifest = dict(pilot=False,cases={name:dict(camera={'width':8,'height':4},measurements=records,references=refs)})
        (root/'static-captures.json').write_text(json.dumps(manifest))
        return manifest

    def test_inconsistent_or_weakened_protocol_is_rejected_without_capture(self):
        original = protocol();validate_protocol(original)
        for field,value in (('camera_samples',True),('seeds',[0]*8),('reference_seeds',original['seeds']),('reference_batches',7)):
            value_protocol = copy.deepcopy(original);value_protocol[field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):validate_protocol(value_protocol)
        value_protocol = copy.deepcopy(original);del value_protocol['scenes']['film_frame0']
        with self.assertRaisesRegex(ValueError,'all four'):validate_protocol(value_protocol)
        value_protocol = copy.deepcopy(original);value_protocol['targets']['edge_shift_px_max']=1.
        with self.assertRaisesRegex(ValueError,'threshold'):validate_protocol(value_protocol)

    def test_perfect_partial_case_cannot_become_full_acceptance(self):
        with TemporaryDirectory() as directory:
            root = Path(directory);self.fixture(root)
            result = analyze(root)
            self.assertTrue(result['gates']['refracted_detail_denoised_contrast_at_least90percent'])
            self.assertEqual(len(result['detail_protection_gates']),2)
            self.assertTrue(result['detail_protection_met'])
            self.assertTrue(all(result['detail_protection_gates'].values()))
            self.assertFalse(result['numeric_thresholds_met'])
            self.assertEqual(len(result['omitted_predeclared_cases']),3)

    def test_preserved_checker_contrast_cannot_hide_new_detail_error(self):
        # Both98% contrast examples pass the original90% gate. The first has
        # a perfect mean; the second doubles an existing1% contrast error.
        for mean_contrast in (1.,.99):
            with self.subTest(mean_contrast=mean_contrast),TemporaryDirectory() as directory:
                root=Path(directory);manifest=self.fixture(root)
                for receipt in manifest['cases']['detail_glass_checker']['measurements']:
                    path=Path(receipt['roi']['path'])
                    with np.load(path) as source:reference=source['raw'].copy()
                    mean=reference*mean_contrast+(1-mean_contrast)/2
                    denoised=reference*.98+.01
                    np.savez_compressed(path,raw=reference,mean=mean,denoised=denoised)
                result=analyze(root)
                self.assertTrue(result['gates']['refracted_detail_denoised_contrast_at_least90percent'])
                self.assertFalse(result['detail_protection_met'])
                self.assertFalse(any(result['detail_protection_gates'].values()))
                self.assertFalse(result['numeric_thresholds_met'])

    def test_low_variance_erased_checker_explicitly_fails_detail_gate(self):
        with TemporaryDirectory() as directory:
            root = Path(directory);self.fixture(root,erase_detail=True)
            result = analyze(root)
            self.assertFalse(result['gates']['refracted_detail_denoised_contrast_at_least90percent'])
            detail = result['cases']['detail_glass_checker']
            self.assertGreater(detail['denoised_minus_accumulated_detail_rmse'],0.)
            self.assertGreater(detail['denoised_minus_accumulated_gradient_error'],0.)

    def test_dropped_seed_and_changed_reference_budget_are_rejected(self):
        for change in ('seed','batches'):
            with self.subTest(change=change),TemporaryDirectory() as directory:
                root = Path(directory);manifest = self.fixture(root)
                if change=='seed':manifest['cases']['detail_glass_checker']['measurements'].pop()
                else:manifest['cases']['detail_glass_checker']['references'][0]['batches']=63
                (root/'static-captures.json').write_text(json.dumps(manifest))
                with self.assertRaises(ValueError):analyze(root)

    def test_pilot_is_never_misreported_as_image_quality_acceptance(self):
        with TemporaryDirectory() as directory:
            root = Path(directory);manifest = self.fixture(root);manifest['pilot']=True
            (root/'static-captures.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError,'pilot'):analyze(root)

    def test_derived_profile_cannot_substitute_a_different_pixel_or_mask(self):
        with TemporaryDirectory() as directory:
            root=Path(directory);manifest=self.fixture(root,erase_detail=True)
            config_path=root/'static-run-configuration.json';config=json.loads(config_path.read_text())
            config['oidn_strength_float32']=float(np.float32(.1));config_path.write_text(json.dumps(config))
            metadata=manifest['cases']['detail_glass_checker'];receipt=metadata['measurements'][0]
            original=Path(receipt['roi']['path'])
            with np.load(original) as values:
                a=np.float32(.1);expected=values['mean']*(np.float32(1)-a)+values['denoised']*a
            expected[0,0]+=.01
            override=root/'incorrect-derived.npz';np.savez_compressed(override,denoised=expected)
            receipt['derived_denoised']=dict(kind='global-fp32-strength-v1',path=str(override),
                source_roi_sha256=hashlib.sha256(original.read_bytes()).hexdigest(),strength_float32=float(a))
            (root/'static-captures.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError,'differ from one global'):analyze(root)
            metadata['roi_masks_sha256']='0'*64
            (root/'static-captures.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError,'ROI mask hash'):analyze(root)

    def test_cpu_derived_profile_cannot_fall_back_for_a_missing_seed(self):
        with TemporaryDirectory() as directory:
            root=Path(directory);self.fixture(root)
            config_path=root/'static-run-configuration.json';config=json.loads(config_path.read_text())
            config['data_acquisition']={'kind':'CPU-derived strength profile'}
            config['oidn_strength_float32']=float(np.float32(.1));config_path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError,'every scene/seed'):analyze(root)
            config['oidn_strength_float32']=0.;config_path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError,'finite positive strength'):analyze(root)


if __name__=='__main__':unittest.main()
