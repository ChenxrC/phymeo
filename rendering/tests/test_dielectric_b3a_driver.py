"""CPU consumer contracts and adversarial numerical guards, never GPU effects."""
from dataclasses import asdict
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

try:
    import numpy as np
    import PIL
except ImportError:
    np=None
sys.path.insert(0,str(Path(__file__).parents[1]/'examples'))
if np is not None:
    from capture_dielectric_b3a import paired_b3_readback,capture_batches,source_product_preflight,merge_precision,summarize_main_precision,summarize_microfacet,summarize_footprint,merge_footprint,checked_owner_close
    from analyze_dielectric_b3a import compare_roi,analyze_motion
    from test_dielectric_b3a import minimal_protocol
    from _dielectric_b3a_accel import verify_accelerator
    from _dielectric_b3a_motion_input import load_motion_reference,expected_camera
    from _dielectric_b2_io import CompactStore
    from phymeo_rendering.scene import FrameKey,SceneFrame,Pose
    from phymeo_rendering.cameras import Camera


def state():
    key=FrameKey('b3-cpu-mock','authored',0,0,0,'authored');frame=SceneFrame(key,0.,())
    return frame,Camera('view',key,Pose(),2,2,2.,2.,1.,1.,.01,20.)


def buffers(frame,camera,*,null=.25,history=1,accumulated=True):
    rgba=np.zeros((2,2,4),dtype='<f4');packed=np.zeros((2,2,16),dtype='<f4')
    packed[...,3]=1-null;packed[...,6]=1-null;packed[...,12]=null
    metadata=dict(width=2,height=2,frame_key=asdict(frame.key),time_s=0.,batch_index=history-1,rgb_history_batches=history)
    rgb=dict(metadata,format='RGBA32F_LE',space='scene-linear-before-exposure',data=rgba.tobytes(),
        batches=history if accumulated else 1,camera_samples_per_pixel=16,fresnel_samples_per_camera=8,
        nominal_fresnel_path_budget_per_pixel=128*(history if accumulated else 1))
    guides=dict(metadata,format='DIELECTRIC_GUIDES64F32_LE',guides_abi_version=2,data=packed.tobytes(),
        record_stride=64,row_stride=128,albedo_offset=0,coverage_offset=12,normal_offset=16,path_distance_offset=28,outcomes_offset=32,
        rough_events_offset=48,null_offset=48,outcome_order=('environment','emitter','truncated','absorbed'),rough_event_order=('null','reserved','reserved','reserved'),
        accumulated=accumulated,batches=history if accumulated else 1,clean_aux=False,noisy=True,camera_samples_per_batch=16,
        fresnel_samples_per_camera=8,nominal_fresnel_paths_per_pixel=128*(history if accumulated else 1))
    return rgb,guides,packed


def footprint_info(*,lod=2.5,work=3):
    import struct
    fields=('rough_interfaces','rough_latent_evaluations','rough_fallbacks','field_k4','field_k16','field_k64',
            'field_full_period','environment_calls','environment_taps','environment_fallbacks','rough_jvp_evaluations')
    bits=struct.unpack('<I',struct.pack('<f',lod))[0] if lod is not None else None
    counts=dict.fromkeys(fields,work)
    if lod is None:counts['environment_calls']=0;counts['environment_taps']=0;counts['environment_fallbacks']=0
    return dict(footprint_abi_version=1,supported=1,enabled=1,valid=1,counters_valid=True,status_layout_abi=5,
        fatal_flags=0,counter_overflow=False,field_samples=16,max_anisotropy=8,derivative_method='CPU contract fixture',
        counts=counts,max_environment_lod=lod,max_environment_lod_bits=bits,counts_units={'environment_taps':'texture fetches'})


@unittest.skipUnless(np is not None,'B3A examples require optional NumPy/Pillow')
class B3ADriverTests(unittest.TestCase):
    def test_execution_partition_preserves_optical_budget_and_control_variant(self):
        from capture_dielectric_b3a import backend
        variants={'off':{'texture_filtering':'legacy','texture_max_anisotropy':8},
                  'on':{'texture_filtering':'footprint','texture_max_anisotropy':8}}
        protocol=dict(variants=variants,dielectric_mode='ggx',camera_samples=16,
                      fresnel_paths=8,max_events=32,smooth_normals=True)
        args=SimpleNamespace(library=Path('fixture.dll'),shader_directory=None,device_index=0)
        with patch('capture_dielectric_b3a.NativeBackend') as native:
            backend(args,protocol,None,0,'on')
            self.assertNotIn('dielectric_camera_samples_per_submit',native.call_args.kwargs)
            self.assertNotIn('dielectric_tile_size',native.call_args.kwargs)
            args.tile_size=32
            args.footprint_samples_per_submit=1
            for variant in variants:
                backend(args,protocol,None,0,variant)
                actual=native.call_args.kwargs
                self.assertEqual((actual['dielectric_camera_samples'],actual['dielectric_samples'],
                                  actual['dielectric_max_events'],actual['dielectric_tile_size']),(16,8,32,32))
                self.assertEqual(actual.get('dielectric_camera_samples_per_submit'),1 if variant=='on' else None)

    def test_failed_analysis_cli_writes_full_reports_before_nonzero_exit(self):
        import os,subprocess
        examples=Path(__file__).parents[1]/'examples';p=minimal_protocol()
        p['retention']=dict(maximum_bytes=10*1024**2,free_reserve_bytes=0)
        with TemporaryDirectory() as directory:
            for motion in (False,True):
                with self.subTest(motion=motion):
                    root=Path(directory)/('motion' if motion else 'static');store=CompactStore(root,reserve_bytes=0)
                    run=dict(protocol=p,protocol_sha256='CPU test',scene_sha256='CPU scene',reference_sha256='CPU oracle',native_binary=None)
                    store.json(('motion' if motion else 'static')+'-configuration.json',run)
                    if motion:
                        store.json('motion-captures.json',dict(complete=False,actual_owners=0,actual_subcaptures=0,cases={}))
                        extra=['--motion'];target=root/'motion-quality.json';key='motion_numeric_thresholds_met'
                    else:
                        cpu=root/'cpu';cpu_store=CompactStore(cpu,reserve_bytes=0)
                        cpu_store.json('cpu-reference-configuration.json',run);cpu_store.json('cpu-references.json',{})
                        store.json('static-captures.json',dict(complete=False,cases={}))
                        extra=['--cpu-reference-root',str(cpu)];target=root/'static-quality.json';key='q08_numeric_thresholds_met'
                    environment=dict(os.environ,PYTHONDONTWRITEBYTECODE='1')
                    command=[sys.executable,'-B',str(examples/'analyze_dielectric_b3a.py'),'--root',str(root),*extra]
                    result=subprocess.run(command,capture_output=True,text=True,env=environment)
                    self.assertEqual(result.returncode,1,result.stdout+result.stderr)
                    report=json.loads(target.read_text());self.assertIs(report[key],False)
                    self.assertIs(report['complete'],False);self.assertIn('gates',report)
                    output=json.loads(result.stdout);self.assertIs(output['numeric_thresholds_met'],False)
                    self.assertEqual(output['report']['path'],str(target))

    def test_numeric_pass_exit_does_not_claim_external_batch_acceptance(self):
        import contextlib,io
        import analyze_dielectric_b3a as analyzer
        with TemporaryDirectory() as directory:
            root=Path(directory);store=CompactStore(root,reserve_bytes=0)
            store.json('static-configuration.json',dict(protocol=dict(retention=dict(maximum_bytes=1024**2,free_reserve_bytes=0))))
            # A transport/CLI unit fixture, not an image-quality measurement.
            numeric=dict(q08_numeric_thresholds_met=True,batch_acceptance_complete=False,gates={'fixture':True})
            with patch.object(analyzer,'analyze',return_value=numeric),patch.object(sys,'argv',['analyze','--root',str(root),'--cpu-reference-root',str(root)]),contextlib.redirect_stdout(io.StringIO()):
                self.assertIsNone(analyzer.main())
            report=json.loads((root/'static-quality.json').read_text())
            self.assertIs(report['q08_numeric_thresholds_met'],True)
            self.assertIs(report['batch_acceptance_complete'],False)

    def test_close_and_resource_check_failures_retain_actual_diagnostics(self):
        for close_raises in (True,False):
            with self.subTest(close_raises=close_raises),TemporaryDirectory() as root:
                owner=Mock();actual=dict(live_contexts=1,live_frames=0,live_resources=9,validation_errors=2,validation_warnings=3)
                owner.diagnostics.return_value={'device':actual}
                if close_raises:owner.close.side_effect=RuntimeError('close failed')
                with patch('capture_dielectric_b3a.checked_close',side_effect=RuntimeError('resources remain')) as check:
                    with self.assertRaises(RuntimeError):checked_owner_close(owner,CompactStore(root,reserve_bytes=0),'cpu-close')
                receipt=json.loads((Path(root)/'closures.jsonl').read_text())
                self.assertIs(receipt['passed'],False);self.assertEqual(receipt['device'],actual)
                self.assertIn('close failed' if close_raises else 'resources remain',receipt['exception'])
                if close_raises:check.assert_not_called()
                else:check.assert_called_once_with(owner)

    def test_precomputed_motion_is_read_only_complete_and_camera_hash_checked(self):
        import hashlib
        p=minimal_protocol();h=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
        examples=Path(__file__).parents[1]/'examples'
        with TemporaryDirectory() as directory:
            root=Path(directory);store=CompactStore(root,reserve_bytes=0)
            config=dict(protocol=p,protocol_sha256='frozen',motion_addendum_sha256='addendum',reference_backend={},
                scene_sha256=h(examples/'_dielectric_b3a_scene.py'),reference_sha256=h(examples/'_dielectric_b3a_reference.py'),driver_sha256=h(examples/'prepare_dielectric_b3a_motion.py'))
            store.json('cpu-motion-reference-configuration.json',config)
            cases={}
            for case in p['cases']:
                if case in ('rough_quartet','geometric_edge'):continue
                w,height=p['cases'][case]['size'];mask=np.zeros((height,w),dtype=bool)
                for name in ('alias','detail'):
                    bounds=p['cases'][case].get(name+'_roi_xyxy')
                    if bounds:a,b,c,d=bounds;mask[b:d,a:c]=True
                indices=np.flatnonzero(mask);values=np.full((len(indices),3),.5)
                receipt=store.npz(case+'.npz',indices=indices,coarse=values,fine=values)
                references=[]
                for index in range(8):
                    camera=expected_camera(p,case,index)
                    references.append(dict(receipt,camera=camera,frame_key=camera['frame_key'],time_s=index/30.))
                cases[case]=dict(references=references)
            manifest=dict(schema='phymeo-b3a-cpu-motion-reference-v1',complete=True,actual_gpu_owners=0,actual_gpu_subcaptures=0,cases=cases)
            path=root/'cpu-motion-references.json';path.write_text(json.dumps(manifest))
            loaded,identity=load_motion_reference(root,p,protocol_sha256='frozen',motion_addendum_sha256='addendum')
            self.assertEqual(len(loaded),5);self.assertEqual(len(identity['files']),40)
            self.assertEqual(identity['actual_new_gpu_reference_subcaptures'],0)
            cases['oblique_npot']['references'][3]['camera']['world_pose']['position_m'][0]+=.001
            path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):load_motion_reference(root,p,protocol_sha256='frozen',motion_addendum_sha256='addendum')
            cases.pop('environment_hdr');path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):load_motion_reference(root,p,protocol_sha256='frozen',motion_addendum_sha256='addendum')

    def test_explicit_cpu_accelerator_rejects_unmatched_audit_or_changed_bytes(self):
        import hashlib
        with TemporaryDirectory() as directory:
            root=Path(directory);library=root/'reference_accel.dll';wrapper=root/'reference_accel.py';source=root/'reference_accel.cpp';oracle=root/'oracle.py'
            for path in (library,wrapper,source,oracle,root/'build_reference_accel.cmd',root/'build.log'):path.write_bytes(b'CPU verification fixture only; never loaded')
            h=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
            audit=dict(schema='phymeo-b3a-cpu-reference-accelerator-audit-v1',passed=True,protocol_sha256='frozen-protocol',
                identity=dict(library=str(library),library_sha256=h(library),wrapper_sha256=h(wrapper),source_sha256=h(source)),input_source_sha256={str(oracle):h(oracle)})
            path=root/'audit.json';path.write_text(json.dumps(audit))
            verified=verify_accelerator(library,path,protocol_sha256='frozen-protocol')
            self.assertEqual(len(verified['files']),5)
            with self.assertRaises(ValueError):verify_accelerator(library,path,protocol_sha256='different')
            library.write_bytes(b'changed')
            with self.assertRaises(ValueError):verify_accelerator(library,path,protocol_sha256='frozen-protocol')

    def test_preflight_rejects_changed_runtime_or_active_source(self):
        import hashlib
        with TemporaryDirectory() as root:
            root=Path(root);library=root/'native.dll';shader=root/'one.spv';active=root/'active.py';frozen=root/'frozen.py'
            for path,data in ((library,b'CPU fake DLL identity only'),(shader,b'CPU fake SPV'),(active,b'example=1'),(frozen,b'example=1')):path.write_bytes(data)
            def entry(path):return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            source=entry(frozen);source['original_path']=str(active)
            manifest=root/'manifest.json';manifest.write_text(json.dumps(dict(files=[entry(library),entry(shader)],source_files=[source])))
            args=SimpleNamespace(manifest=manifest,library=library,shader_directory=root)
            self.assertTrue(source_product_preflight(args)['files'])
            active.write_bytes(b'example=2')
            with self.assertRaises(ValueError):source_product_preflight(args)
            active.write_bytes(b'example=1');shader.write_bytes(b'altered')
            with self.assertRaises(ValueError):source_product_preflight(args)

    def test_motion_partial_cannot_pass_and_wrong_time_camera_is_rejected(self):
        with TemporaryDirectory() as directory:
            store=CompactStore(directory,reserve_bytes=0);root=Path(directory);p=minimal_protocol()
            store.json('motion-configuration.json',dict(protocol=p))
            indices=np.arange(4);masks=store.npz('masks.npz',indices=indices,alias=np.ones((2,2),dtype=bool))
            mean=np.array(((1.,)*4,(.25,)*4,(.25,)*4,(1.,)*4),dtype=np.float32)
            roi=store.npz('mean.npz',mean=mean)
            refs=[]
            for index in range(8):
                ref=store.npz(f'ref-{index}.npz',indices=indices,fine=mean[:,:3],coarse=mean[:,:3])
                ref.update(camera=dict(width=2,height=2,index=index));refs.append(ref)
            shots=[dict(index=index,variant=variant,seed=seed,actual_subcaptures=8,
                camera=refs[index]['camera'],frame=dict(key={'revision':index},time_s=index/30.),state_sha256=f'state-{index}',roi=roi)
                for variant in ('off','on') for seed in p['seeds'] for index in range(8)]
            data=dict(complete=True,actual_owners=80,actual_subcaptures=5120,cases={'oblique_npot':dict(roi_indices=masks,references=refs,shots=shots)})
            target=root/'motion-captures.json';target.write_text(json.dumps(data))
            self.assertFalse(analyze_motion(root)['motion_numeric_thresholds_met'])
            data['cases']['oblique_npot']['shots'][1]['frame']['key']['revision']=0
            target.write_text(json.dumps(data))
            with self.assertRaises(ValueError):analyze_motion(root)

    def test_accepted_capture_preserves_null_and_unknown_cost_is_not_zero(self):
        frame,camera=state();owner=Mock();history=[0]
        def capture(*args):
            history[0]+=1
            return SimpleNamespace(planes=(SimpleNamespace(data=b'explicit CPU contract mock'),))
        owner.capture.side_effect=capture
        owner.diagnostics.side_effect=lambda:{'device':dict(validation_errors=0,validation_warnings=0,resident_dielectric_info=dict(
            fatal_flags=0,paths=4,ray_queries=5,shadow_queries=6,boundary_events=1,shadow_boundary_events=2,event_limit_terminations=0,
            shadow_event_limit_terminations=0,normal_fallbacks=0,reflections=1,transmissions=2,tir=0),
            resident_footprint_info=footprint_info(work=3),
            resident_environment_footprint_info=dict(pixel_environment_abi_version=1,supported=1,loaded=1,image_upload_bytes=128,upload_calls=3))}
        owner.read_linear_batch.side_effect=lambda:buffers(frame,camera,history=history[0],accumulated=False)[0]
        owner.read_linear_mean.side_effect=lambda:buffers(frame,camera,history=history[0],accumulated=True)[0]
        owner.read_denoising_guides.side_effect=lambda accumulated:buffers(frame,camera,history=history[0],accumulated=accumulated)[1]
        with TemporaryDirectory() as root:
            result=capture_batches(owner,frame,camera,2,CompactStore(root,reserve_bytes=0),'cpu-accepted')
            self.assertEqual(result['actual_subcaptures'],2)
            self.assertEqual(result['aggregate_optical']['ray_queries'],10)
            self.assertTrue(np.all(result['mean_guides'][...,12]==.25))
            self.assertFalse(result['aggregate_main_precision']['complete_coverage'])
            self.assertIsNone(result['aggregate_main_precision']['counts']['queries'])
            self.assertEqual(len((Path(root)/'batches.jsonl').read_text().splitlines()),2)
            self.assertEqual(result['aggregate_footprint']['counts']['environment_taps'],6)
            self.assertTrue(result['aggregate_footprint']['complete_coverage'])
            self.assertEqual(result['aggregate_footprint']['max_environment_lod'],2.5)
            receipts=[json.loads(row) for row in (Path(root)/'batches.jsonl').read_text().splitlines()]
            self.assertEqual(receipts[0]['footprint'],footprint_info(work=3))
            self.assertEqual(receipts[1]['pixel_environment_resource']['upload_calls'],3)
            self.assertNotIn('upload_calls',result['aggregate_footprint']['counts'])
        unknown=summarize_main_precision([None]);merged=merge_precision([unknown,unknown])
        self.assertEqual(merged['accepted_draws'],2);self.assertFalse(merged['complete_coverage'])
        self.assertIsNone(merged['counts']['triangle_tests'])

    def test_footprint_counts_require_complete_valid_current_abi_and_lod_is_max(self):
        first=footprint_info(lod=1.25,work=3);second=footprint_info(lod=3.5,work=7)
        wrong_counts=dict(first,counts=dict(first['counts'],field_k16=None))
        draws=[first,second,None,dict(first,valid=0,counts=dict.fromkeys(first['counts'],999)),
            dict(first,footprint_abi_version=2),dict(first,status_layout_abi=4),wrong_counts,
            dict(first,enabled=0),dict(first,counters_valid=False),dict(first,counter_overflow=True)]
        summary=summarize_footprint(draws)
        self.assertEqual(summary['accepted_draws'],10);self.assertEqual(summary['counted_draws'],2)
        self.assertEqual(summary['unavailable_or_invalid_draws'],8);self.assertFalse(summary['complete_coverage'])
        self.assertTrue(all(value==10 for value in summary['counts'].values()))
        self.assertEqual(summary['max_environment_lod'],3.5)
        self.assertEqual(summary['max_environment_lod_bits'],second['max_environment_lod_bits'])
        self.assertNotEqual(summary['max_environment_lod_bits'],first['max_environment_lod_bits']+second['max_environment_lod_bits'])
        self.assertFalse(summary['max_environment_lod_coverage']['complete_coverage'])
        self.assertIsNone(summarize_footprint([None])['counts']['environment_taps'])
        self.assertIsNone(summarize_footprint([None])['max_environment_lod'])
        self.assertNotIn('image_upload_bytes',summary['counts'])
        self.assertEqual(summary['counts_units_observations'],[first['counts_units']])

    def test_footprint_merge_preserves_zero_calls_unknown_lod_and_bit_decode(self):
        first=summarize_footprint([footprint_info(lod=1.25,work=2)])
        second=summarize_footprint([footprint_info(lod=4.,work=5),footprint_info(lod=None,work=1)])
        merged=merge_footprint([first,second])
        self.assertEqual(merged['counts']['rough_interfaces'],8)
        self.assertEqual(merged['counts']['environment_calls'],7)
        self.assertTrue(merged['complete_coverage']);self.assertEqual(merged['accepted_draws'],3)
        self.assertEqual(merged['max_environment_lod'],4.)
        self.assertEqual(merged['max_environment_lod_bits'],footprint_info(lod=4.)['max_environment_lod_bits'])
        self.assertEqual(merged['max_environment_lod_coverage']['valid_draws_without_environment_calls'],1)
        self.assertTrue(merged['max_environment_lod_coverage']['complete_coverage'])
        no_environment=summarize_footprint([footprint_info(lod=None)])
        self.assertIsNone(no_environment['max_environment_lod']);self.assertIsNone(no_environment['max_environment_lod_bits'])
        malformed=summarize_footprint([dict(footprint_info(lod=4.),max_environment_lod=2.)])
        self.assertTrue(malformed['complete_coverage'])  # operation counts remain valid
        self.assertFalse(malformed['max_environment_lod_coverage']['complete_coverage'])
        self.assertIsNone(malformed['max_environment_lod'])
        mixed=merge_footprint([merged,summarize_footprint([None])])
        self.assertFalse(mixed['complete_coverage']);self.assertEqual(mixed['counts']['environment_calls'],7)
        self.assertEqual(mixed['max_environment_lod'],4.)

    def test_footprint_overflow_rejects_before_readback_and_preserves_failure(self):
        frame,camera=state();owner=Mock();owner.capture.return_value=SimpleNamespace(planes=(SimpleNamespace(data=b'CPU mock'),))
        footprint=dict(footprint_info(work=999),counter_overflow=True,counters_valid=False,fatal_flags=32)
        owner.diagnostics.return_value={'device':dict(validation_errors=0,validation_warnings=0,
            resident_dielectric_info=dict(fatal_flags=0),resident_footprint_info=footprint)}
        owner.read_linear_mean.side_effect=RuntimeError('old mean invalidated')
        with TemporaryDirectory() as root:
            with self.assertRaises(RuntimeError):capture_batches(owner,frame,camera,8,CompactStore(root,reserve_bytes=0),'cpu-footprint-overflow')
            failure=json.loads((Path(root)/'failures.jsonl').read_text())
            self.assertEqual(failure['failure_stage'],'footprint_status_guard')
            self.assertTrue(failure['native_capture_returned']);self.assertFalse(failure['counters_valid'])
            self.assertTrue(failure['device']['resident_footprint_info']['counter_overflow'])
            self.assertEqual(failure['device']['resident_footprint_info']['counts']['rough_interfaces'],999)
            self.assertFalse(failure['rgb_published']);self.assertFalse(failure['old_mean_readable_after_rejection'])
            self.assertFalse((Path(root)/'batches.jsonl').exists())
            self.assertEqual(owner.capture.call_count,1);owner.read_linear_batch.assert_not_called()

    def test_microfacet_model_null_cost_is_distinct_from_fatal_and_unknown(self):
        good=dict(microfacet_abi_version=1,supported=1,enabled=1,valid=1,rough_events=20,null_events=3,numerical_failure=0,status_layout_abi=4)
        summary=summarize_microfacet([good,None,dict(good,valid=0,numerical_failure=1,rough_events=100)])
        self.assertEqual(summary['counts'],dict(rough_events=20,null_events=3))
        self.assertEqual(summary['counted_draws'],1);self.assertFalse(summary['complete_coverage'])
        self.assertIsNone(summarize_microfacet([None])['counts']['null_events'])

    def test_guide64_null_preserved_and_old_or_invalid_partition_rejected(self):
        frame,camera=state();rgb,guides,original=buffers(frame,camera)
        color,packed=paired_b3_readback(rgb,guides,frame,camera,history_batches=1,accumulated=True)
        np.testing.assert_array_equal(packed,original)
        self.assertTrue(np.all(packed[...,11]==0))
        self.assertEqual(guides['format'],'DIELECTRIC_GUIDES64F32_LE')
        bad=dict(guides,guides_abi_version=1)
        with self.assertRaises(ValueError):paired_b3_readback(rgb,bad,frame,camera,history_batches=1,accumulated=True)
        broken=original.copy();broken[...,12]=.5
        with self.assertRaises(ValueError):paired_b3_readback(rgb,dict(guides,data=broken.tobytes()),frame,camera,history_batches=1,accumulated=True)
        broken=original.copy();broken[...,13]=.1
        with self.assertRaises(ValueError):paired_b3_readback(rgb,dict(guides,data=broken.tobytes()),frame,camera,history_batches=1,accumulated=True)

    def test_actual_raw_metadata_uses_explicit_camera_fresnel_counts_without_mean_budget_key(self):
        frame,camera=state();rgb,guides,_=buffers(frame,camera,accumulated=False)
        rgb.pop('nominal_fresnel_path_budget_per_pixel')
        paired_b3_readback(rgb,guides,frame,camera,history_batches=1,accumulated=False)
        with self.assertRaises(ValueError):paired_b3_readback(dict(rgb,fresnel_samples_per_camera=16),guides,frame,camera,history_batches=1,accumulated=False)
        with self.assertRaises(ValueError):paired_b3_readback(dict(rgb,nominal_fresnel_path_budget_per_pixel=129),guides,frame,camera,history_batches=1,accumulated=False)

    def test_capture_success_with_warning_records_actual_guard_failure_and_stops(self):
        frame,camera=state();owner=Mock();owner.capture.return_value=SimpleNamespace(planes=(SimpleNamespace(data=b'CPU mock'),))
        device=dict(validation_errors=0,validation_warnings=1,resident_dielectric_info={'fatal_flags':0})
        owner.diagnostics.return_value={'device':device};owner.read_linear_mean.side_effect=RuntimeError('rejected old mean')
        with TemporaryDirectory() as root:
            with self.assertRaises(RuntimeError):capture_batches(owner,frame,camera,8,CompactStore(root,reserve_bytes=0),'cpu-warning')
            failure=json.loads((Path(root)/'failures.jsonl').read_text())
            self.assertEqual(failure['device']['validation_warnings'],1)
            self.assertTrue(failure['native_capture_returned']);self.assertEqual(failure['failure_stage'],'status_guard')
            self.assertFalse(failure['rgb_published']);self.assertFalse(failure['counters_valid'])
            self.assertEqual(owner.capture.call_count,1);owner.read_linear_batch.assert_not_called()
            self.assertFalse((Path(root)/'batches.jsonl').exists())

    def test_native_capture_failure_remains_distinct_and_preserves_diagnostics(self):
        frame,camera=state();owner=Mock();owner.capture.side_effect=RuntimeError('strict optical fatal')
        owner.diagnostics.return_value={'device':dict(validation_errors=0,validation_warnings=0,resident_dielectric_info={'fatal_flags':9})}
        owner.read_linear_mean.side_effect=RuntimeError('poison')
        with TemporaryDirectory() as root:
            with self.assertRaises(RuntimeError):capture_batches(owner,frame,camera,8,CompactStore(root,reserve_bytes=0),'cpu-fatal')
            failure=json.loads((Path(root)/'failures.jsonl').read_text())
            self.assertEqual(failure['device']['resident_dielectric_info']['fatal_flags'],9)
            self.assertFalse(failure['native_capture_returned']);self.assertEqual(failure['failure_stage'],'native_capture')
            self.assertFalse(failure['old_mean_readable_after_rejection']);self.assertEqual(owner.capture.call_count,1)

    def test_successful_native_capture_with_stale_guides_is_consumer_rejection(self):
        frame,camera=state();owner=Mock();owner.capture.return_value=SimpleNamespace(planes=(SimpleNamespace(data=b'CPU contract mock'),))
        owner.diagnostics.return_value={'device':dict(validation_errors=0,validation_warnings=0,resident_dielectric_info=dict(fatal_flags=0))}
        rgb,guides,_=buffers(frame,camera,accumulated=False)
        owner.read_linear_batch.return_value=rgb;owner.read_linear_mean.return_value=rgb
        owner.read_denoising_guides.return_value=dict(guides,batch_index=7)
        with TemporaryDirectory() as root:
            with self.assertRaises(ValueError):capture_batches(owner,frame,camera,8,CompactStore(root,reserve_bytes=0),'cpu-stale-guides')
            receipt=json.loads((Path(root)/'failures.jsonl').read_text())
            self.assertEqual(receipt['failure_stage'],'readback_validation');self.assertTrue(receipt['native_capture_returned'])
            self.assertTrue(receipt['old_mean_readable_after_rejection']);self.assertFalse(receipt['rgb_published'])
            self.assertFalse((Path(root)/'batches.jsonl').exists());self.assertEqual(owner.capture.call_count,1)

    def test_detail_contrast_alone_cannot_hide_new_error(self):
        y,x=np.indices((12,16));checker=np.where((x//3+y//3)%2,1.,.2)[...,None]*np.ones(3)
        perpendicular=np.where(y%2,1.,-1.)[...,None]
        off=np.repeat((checker+perpendicular*.005)[None,...],8,axis=0)
        on=np.repeat((checker+perpendicular*.015)[None,...],8,axis=0)
        report=compare_roi(off,on,checker,np.ones((12,16),dtype=bool),detail=True)
        self.assertTrue(report['gates']['contrast_retained_ge90percent'])
        self.assertTrue(report['gates']['on_brightness_bias_le3percent'])
        self.assertFalse(report['gates']['rgb_error_increase_le2percent'])
        self.assertFalse(report['gates']['gradient_error_increase_le2percent'])

    def test_perfect_case_and_zero_luminance_are_not_divided_into_false_pass(self):
        y,x=np.indices((6,8));ref=np.repeat(np.where((x//2+y//2)%2,1.,.25)[...,None],3,axis=-1)
        eight=np.repeat(ref[None,...],8,axis=0);mask=np.ones((6,8),dtype=bool)
        perfect=compare_roi(eight,eight,ref,mask,detail=True)
        self.assertTrue(all(perfect['gates'].values()))
        no_reduction=compare_roi(eight,eight,ref,mask)
        self.assertFalse(no_reduction['gates']['alias_rgb_error_reduced_ge20percent'])
        self.assertFalse(no_reduction['reduction_applicable'])
        zero=compare_roi(eight*0,eight*0,ref*0,mask)
        self.assertTrue(zero['gates']['on_brightness_bias_le3percent'])
        new_error=compare_roi(eight*0,eight*0+1e-6,ref*0,mask)
        self.assertFalse(new_error['gates']['on_brightness_bias_le3percent'])
        zero_detail=compare_roi(eight*0,eight*0,ref*0,mask,detail=True)
        self.assertFalse(zero_detail['gates']['contrast_retained_ge90percent'])
        self.assertFalse(zero_detail['stages']['detail_applicable'])


if __name__=='__main__':unittest.main()
