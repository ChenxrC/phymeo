"""CPU analytic checker fixtures test consumer gates, not fake GPU/OIDN quality."""
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

try:
    import numpy as np
    import PIL
except ImportError:
    np = None

sys.path.insert(0,str(Path(__file__).parents[1]/'examples'))
if np is not None:
    from capture_dielectric_b2 import capture_batches,summarize_shadow_precision,summarize_main_precision,validate_protocol
    from analyze_dielectric_b2 import analyze
    from _dielectric_b2_io import CompactStore
    from phymeo_rendering.cameras import Camera
    from phymeo_rendering.backends._native_dielectric_guides import guide_frame
    from phymeo_rendering.scene import FrameKey,Pose,SceneFrame


def protocol():
    return dict(schema='phymeo-b2-quality-protocol-v1',seeds=[0,7,19,42,59,71,83,97],
        reference_seeds=[113,127,139,151,163,179,191,211],uniform_batches=8,reference_batches=64,
        camera_samples=16,fresnel_paths=8,max_events=32,smooth_normals=True,
        scenes={name:{} for name in ('film_frame0','opaque_slanted_edge','transparent_slanted_edge','detail_glass_checker')},
        animation=dict(output_frames=300,fps=30,seconds=10.,width=960,height=540,batches_per_timepoint=8),
        targets=dict(accumulated_highlight_seed_std_ratio_max=.5,mean_linear_luminance_relative_bias_max=.03,
            edge_shift_px_max=.5,refracted_detail_contrast_reference_ratio_min=.9))


def precision_info(**changes):
    result=dict(precision_abi_version=1,supported=1,enabled=1,valid=1,error_flags=0,
        ray_budget=4,triangle_budget=65536,hit_budget=64,attempts=0,triangle_tests=0,hits=0,
        budget_failures=0,ambiguous_failures=0,segments_completed=0,node_tests=None,node_budget=None)
    result.update(changes)
    return result


def main_precision_info(**changes):
    result=dict(precision_abi_version=1,supported=1,enabled=1,valid=1,error_flags=0,status_layout_abi=3,
        request_budget=32,query_budget=256,node_budget=16384,triangle_budget=4096,path_query_budget=33,
        requests=0,queries=0,nodes=0,triangle_tests=0,hits=0,budget_failures=0,ambiguous_failures=0,paths_completed=0)
    result.update(changes)
    return result


@unittest.skipUnless(np is not None,'B2 example consumers need optional NumPy/Pillow')
class B2DriverContractTests(unittest.TestCase):
    def test_shadow_precision_batch_passthrough_and_accepted_cost_totals(self):
        key=FrameKey('cpu-precision-receipt','authored',0,0,0,'authored')
        frame=SceneFrame(key,0.,());camera=Camera('view',key,Pose(),2,2,2.,2.,1.,1.,.01,20.)
        draws=[precision_info(precision_abi_version=2,ray_budget=16,node_tests=40,node_budget=16384,
                attempts=1,triangle_tests=10,hits=2,segments_completed=1),
            precision_info(precision_abi_version=2,ray_budget=16,node_tests=80,node_budget=16384,
                attempts=2,triangle_tests=20,hits=3,segments_completed=2)]
        main_draws=[main_precision_info(requests=1,queries=9,nodes=18,triangle_tests=9,hits=1,paths_completed=8),
            main_precision_info(requests=2,queries=18,nodes=36,triangle_tests=18,hits=2,paths_completed=16)]
        history=[0];owner=Mock()
        def capture(*args):
            history[0]+=1
            return SimpleNamespace(planes=(SimpleNamespace(data=b'CPU mock capture only'),))
        owner.capture.side_effect=capture
        owner.diagnostics.side_effect=lambda:{'device':dict(validation_errors=0,validation_warnings=0,
            resident_dielectric_info=dict(fatal_flags=0,paths=1,ray_queries=2,shadow_queries=3,boundary_events=0,
                shadow_boundary_events=0,event_limit_terminations=0,shadow_event_limit_terminations=0,normal_fallbacks=0),
            resident_dielectric_shadow_precision_info=draws[history[0]-1],
            resident_dielectric_main_precision_info=main_draws[history[0]-1])}
        rgba=np.ones((2,2,4),dtype='<f4');packed=np.zeros((2,2,12),dtype='<f4')
        packed[...,:3]=.2;packed[...,3]=1.;packed[...,6]=1.;packed[...,7]=1.
        def rgb(accumulated):
            return dict(width=2,height=2,format='RGBA32F_LE',space='scene-linear-before-exposure',data=rgba.tobytes(),
                batches=history[0] if accumulated else 1,rgb_history_batches=history[0],frame_key=asdict(key),
                time_s=0.,batch_index=history[0]-1,camera_samples_per_pixel=16,fresnel_samples_per_camera=8,
                nominal_fresnel_path_budget_per_pixel=16*8*history[0])
        def guides(*,accumulated):
            value=guide_frame(packed.tobytes(),width=2,height=2,batches=history[0] if accumulated else 1,
                camera_samples=16,fresnel_samples=8,accumulated=accumulated)
            value.update(frame_key=asdict(key),time_s=0.,batch_index=history[0]-1,rgb_history_batches=history[0])
            return value
        owner.read_linear_batch.side_effect=lambda:rgb(False)
        owner.read_linear_mean.side_effect=lambda:rgb(True)
        owner.read_denoising_guides.side_effect=guides
        with TemporaryDirectory() as directory:
            values=capture_batches(owner,frame,camera,2,CompactStore(directory,reserve_bytes=0),'cpu-precision')
            rows=[json.loads(line) for line in (Path(directory)/'batches.jsonl').read_text().splitlines()]
            self.assertEqual([row['shadow_precision'] for row in rows],draws)
            self.assertEqual(values['device']['resident_dielectric_shadow_precision_info'],draws[-1])
            summary=values['aggregate_shadow_precision']
            self.assertEqual(summary['accepted_draws'],2)
            self.assertEqual(summary['counted_draws'],2)
            self.assertTrue(summary['complete_coverage'])
            self.assertEqual(summary['counts'],dict(attempts=3,triangle_tests=30,hits=5,budget_failures=0,
                ambiguous_failures=0,segments_completed=3))
            self.assertEqual(summary['budgets'],[dict(ray_budget_per_draw=16,triangle_budget_per_call=65536,hit_budget_per_call=64)])
            node=summary['node_coverage']
            self.assertEqual(node['counted_draws'],2)
            self.assertEqual(node['node_tests'],120)
            self.assertTrue(node['complete_coverage'])
            self.assertTrue(node['budget_complete_coverage'])
            self.assertEqual(node['budgets'],[dict(node_budget_per_recovered_shadow_call=16384)])
            self.assertEqual(values['aggregate_optical']['ray_queries'],4)
            self.assertEqual(values['aggregate_optical']['shadow_queries'],6)
            self.assertEqual([row['main_precision'] for row in rows],main_draws)
            self.assertEqual(values['device']['resident_dielectric_main_precision_info'],main_draws[-1])
            main=values['aggregate_main_precision']
            self.assertEqual(main['accepted_draws'],2)
            self.assertEqual(main['counted_draws'],2)
            self.assertTrue(main['complete_coverage'])
            self.assertEqual(main['counts'],dict(requests=3,queries=27,nodes=54,triangle_tests=27,hits=3,
                budget_failures=0,ambiguous_failures=0,paths_completed=24))
            self.assertEqual(main['budgets'],[dict(request_budget_per_draw=32,query_budget_per_draw=256,
                node_budget_per_nearest_query=16384,triangle_budget_per_nearest_query=4096,path_query_budget_per_sample=33)])
        self.assertEqual(owner.capture.call_count,2)

    def test_optional_or_invalid_precision_is_never_summed_as_valid_cost(self):
        invalid=precision_info(valid=0,error_flags=1,attempts=999,triangle_tests=999)
        summary=summarize_shadow_precision([None,invalid,precision_info(attempts=1,triangle_tests=10)])
        self.assertEqual(summary['counted_draws'],1)
        self.assertEqual(summary['unavailable_or_invalid_draws'],2)
        self.assertFalse(summary['complete_coverage'])
        self.assertEqual(summary['counts']['attempts'],1)
        self.assertEqual(summary['counts']['triangle_tests'],10)
        self.assertEqual(summary['budgets'][0]['ray_budget_per_draw'],4)
        self.assertIsNone(summary['node_coverage']['node_tests'])
        self.assertFalse(summary['node_coverage']['complete_coverage'])
        self.assertTrue(all(value is None for value in summarize_shadow_precision([None])['counts'].values()))
        new_shadow=summarize_shadow_precision([precision_info(ray_budget=16)])
        self.assertEqual(new_shadow['budgets'][0]['ray_budget_per_draw'],16)

    def test_bvh_node_coverage_keeps_legacy_unknown_and_failed_nodes_separate(self):
        bvh=precision_info(precision_abi_version=2,node_tests=13,node_budget=16384,attempts=2)
        failed=precision_info(precision_abi_version=2,valid=0,error_flags=128,node_tests=999,node_budget=16384,attempts=999)
        zero=precision_info(precision_abi_version=2,node_tests=0,node_budget=16384)
        summary=summarize_shadow_precision([None,precision_info(attempts=1),bvh,failed,zero])
        self.assertEqual(summary['counts']['attempts'],3)
        self.assertEqual(summary['counted_draws'],3)
        node=summary['node_coverage']
        self.assertEqual(node['counted_draws'],2)
        self.assertEqual(node['unavailable_or_invalid_draws'],3)
        self.assertEqual(node['node_tests'],13)
        self.assertFalse(node['complete_coverage'])
        self.assertEqual(node['budget_counted_draws'],2)
        self.assertFalse(node['budget_complete_coverage'])
        known_zero=summarize_shadow_precision([zero])['node_coverage']
        self.assertEqual(known_zero['node_tests'],0)
        self.assertTrue(known_zero['complete_coverage'])
        self.assertIsNone(summarize_shadow_precision([precision_info(),None])['node_coverage']['node_tests'])

    def test_unknown_or_failed_main_precision_cannot_inflate_accepted_software_cost(self):
        invalid=main_precision_info(valid=0,error_flags=512,requests=999,queries=999,nodes=999)
        legacy=main_precision_info(supported=0,enabled=0,valid=0)
        summary=summarize_main_precision([None,invalid,legacy,main_precision_info(requests=1,queries=9,nodes=18)])
        self.assertEqual(summary['counted_draws'],1)
        self.assertEqual(summary['unavailable_or_invalid_draws'],3)
        self.assertFalse(summary['complete_coverage'])
        self.assertEqual(summary['counts']['requests'],1)
        self.assertEqual(summary['counts']['queries'],9)
        self.assertEqual(summary['counts']['nodes'],18)
        self.assertTrue(all(value is None for value in summarize_main_precision([None,legacy])['counts'].values()))

    def test_successful_capture_rejected_by_warning_keeps_actual_failure_evidence(self):
        key=FrameKey('cpu-warning-receipt','authored',0,0,0,'authored')
        frame=SceneFrame(key,0.,());camera=Camera('view',key,Pose(),2,2,2.,2.,1.,1.,.01,20.)
        owner=Mock()
        owner.capture.return_value=object()
        owner.diagnostics.return_value={'device':dict(validation_errors=0,validation_warnings=1,
            resident_dielectric_info={'fatal_flags':0})}
        # A validation warning need not poison native buffers. Record the
        # readable mean truthfully while withholding the driver publication.
        owner.read_linear_mean.return_value={}
        with TemporaryDirectory() as directory:
            store=CompactStore(directory,reserve_bytes=0)
            with self.assertRaisesRegex(RuntimeError,'fatal optical/validation status'):
                capture_batches(owner,frame,camera,8,store,'cpu-warning')
            rows=(Path(directory)/'capture-failures.jsonl').read_text().splitlines()
            self.assertEqual(len(rows),1)
            failure=json.loads(rows[0])
            self.assertEqual(failure['device']['validation_warnings'],1)
            self.assertEqual(failure['device']['validation_errors'],0)
            self.assertEqual(failure['device']['resident_dielectric_info']['fatal_flags'],0)
            self.assertFalse(failure['rgb_published'])
            self.assertEqual(failure['rgb_publication_scope'],'B2 consumer accepted output/evidence only')
            self.assertTrue(failure['native_capture_returned'])
            self.assertEqual(failure['failure_stage'],'status_guard')
            self.assertTrue(failure['old_mean_readable_after_rejection'])
            self.assertEqual(failure['batch_index'],0)
            self.assertFalse((Path(directory)/'batches.jsonl').exists())
        owner.capture.assert_called_once()
        owner.read_linear_mean.assert_called_once()
        owner.read_linear_batch.assert_not_called()
        owner.read_denoising_guides.assert_not_called()

    def test_optical_capture_exception_still_records_unreadable_mean(self):
        key=FrameKey('cpu-optical-receipt','authored',0,0,0,'authored')
        frame=SceneFrame(key,0.,());camera=Camera('view',key,Pose(),2,2,2.,2.,1.,1.,.01,20.)
        owner=Mock()
        owner.capture.side_effect=RuntimeError('strict optical capture rejected')
        owner.diagnostics.return_value={'device':dict(validation_errors=0,validation_warnings=0,
            resident_dielectric_info={'fatal_flags':1,'counters_valid':False},
            resident_dielectric_shadow_precision_info=precision_info(precision_abi_version=2,valid=0,error_flags=1,
                attempts=999,node_tests=999,node_budget=16384),
            resident_dielectric_main_precision_info=main_precision_info(valid=0,error_flags=1,requests=999))}
        owner.read_linear_mean.side_effect=RuntimeError('old mean unavailable')
        with TemporaryDirectory() as directory:
            store=CompactStore(directory,reserve_bytes=0)
            with self.assertRaisesRegex(RuntimeError,'strict optical capture rejected'):
                capture_batches(owner,frame,camera,8,store,'cpu-optical')
            failure=json.loads((Path(directory)/'capture-failures.jsonl').read_text())
            self.assertEqual(failure['device']['resident_dielectric_info']['fatal_flags'],1)
            self.assertEqual(failure['device']['resident_dielectric_shadow_precision_info']['attempts'],999)
            self.assertFalse(failure['device']['resident_dielectric_shadow_precision_info']['valid'])
            self.assertEqual(failure['device']['resident_dielectric_shadow_precision_info']['node_tests'],999)
            self.assertEqual(failure['device']['resident_dielectric_main_precision_info']['requests'],999)
            self.assertFalse(failure['device']['resident_dielectric_main_precision_info']['valid'])
            self.assertFalse(failure['rgb_published'])
            self.assertEqual(failure['rgb_publication_scope'],'B2 consumer accepted output/evidence only')
            self.assertFalse(failure['native_capture_returned'])
            self.assertEqual(failure['failure_stage'],'native_capture')
            self.assertFalse(failure['old_mean_readable_after_rejection'])
            self.assertIn('old mean unavailable',failure['mean_rejection'])
            self.assertFalse((Path(directory)/'batches.jsonl').exists())
        owner.capture.assert_called_once()
        owner.read_linear_mean.assert_called_once()
        owner.read_linear_batch.assert_not_called()
        owner.read_denoising_guides.assert_not_called()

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
