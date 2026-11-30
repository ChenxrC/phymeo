"""Portable example configuration/readback tests; never create a GPU owner."""
import argparse
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
EXAMPLES=ROOT/'examples'


class FallingWaterExampleTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.work=Path(self.temp.name)
        sys.path.insert(0,str(EXAMPLES));self.addCleanup(lambda:sys.path.remove(str(EXAMPLES)))
        spec=importlib.util.spec_from_file_location('falling_water_example_under_test',EXAMPLES/'render_falling_water.py')
        self.entry=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.entry)
        self.hdr=self.work/'cpu-only.hdr';self.hdr.write_bytes(b'configuration test, not an HDR decode')
        self.args=argparse.Namespace(library=None,shader_directory=None,device_index=1,hdr=self.hdr,
            hdr_strength=.075,max_events=24,samples=4,smooth_normals=True,seed=0,exposure=4.,
            width=8,height=6,fps=30,samples_per_submit=2,tile_size=64)

    def test_legacy_namespace_keeps_smooth_single_frame_without_new_flags(self):
        import phymeo_rendering.backends.native as native
        calls=[]
        with patch.object(native,'NativeBackend',side_effect=lambda **kw:calls.append(kw)):
            self.entry.backend(self.args,4)
        self.assertEqual(calls[0]['dielectric_mode'],'smooth')
        self.assertEqual(calls[0]['dielectric_camera_samples'],4)
        for key in ('dielectric_accumulation','dielectric_guides','texture_filtering',
                'dielectric_camera_samples_per_submit','dielectric_tile_size'):
            self.assertNotIn(key,calls[0])

    def test_full_profile_constructs_host_without_initializing_vulkan(self):
        self.args.render_profile='full-sliced';backend=self.entry.backend(self.args,4)
        self.assertEqual(backend.dielectric_mode,'ggx')
        self.assertTrue(backend.dielectric_accumulation and backend.dielectric_guides)
        self.assertEqual(backend.texture_filtering,'footprint')
        self.assertEqual(backend.dielectric_camera_samples_per_submit,2)

    def test_three_frame_cli_prepares_real_consecutive_times_before_DLL_required(self):
        target=self.work/'probe'
        run=subprocess.run([sys.executable,'-B',str(EXAMPLES/'render_falling_water.py'),
            '--mode','probe3','--render-profile','full-sliced','--bank-size','1',
            '--hdr',str(self.hdr),'--output',str(target)],capture_output=True,text=True)
        self.assertEqual(run.returncode,2);self.assertIn('--library is required',run.stderr)
        plan=json.loads((target/'plan.json').read_text(encoding='utf-8'))
        self.assertEqual(plan['geometry_times_s'],[0.,1/30,2/30]);self.assertFalse(plan['gpu_executed'])

    def test_baseline_prepare_cli_defaults_preserve_original_size_sampling_and_exposure(self):
        target=self.work/'prepare'
        run=subprocess.run([sys.executable,'-B',str(EXAMPLES/'render_falling_water.py'),
            '--mode','prepare','--hdr',str(self.hdr),'--output',str(target)],capture_output=True,text=True)
        self.assertEqual(run.returncode,0,run.stderr)
        plan=json.loads((target/'plan.json').read_text(encoding='utf-8'));options=plan['options']
        self.assertEqual(plan['render_profile'],'baseline')
        self.assertEqual((options['width'],options['height'],options['camera_samples'],options['samples'],
            options['max_events'],options['exposure']),(960,540,4,4,24,4.))

    def test_full_profile_refuses_incompatible_C1_comparison(self):
        run=subprocess.run([sys.executable,'-B',str(EXAMPLES/'render_falling_water.py'),
            '--mode','compare','--render-profile','full-sliced','--output',str(self.work/'bad')],
            capture_output=True,text=True)
        self.assertEqual(run.returncode,2);self.assertIn('legacy C1 comparison',run.stderr)
        self.assertFalse((self.work/'bad/plan.json').exists())

    def test_full_readback_requires_current_batch_mean_and_GUIDE64(self):
        self.args.render_profile='full-sliced'
        provider=self.entry.build_falling_water_geometry(self.work/'water',self.entry.scene_config())
        scene,parked,_=self.entry.make_bank(provider,self.work/'assets',[0],30)
        frame,_=self.entry.exposure(scene,parked,0,self.args)
        meta=dict(width=8,height=6,frame_key=asdict(frame.key),time_s=0.,batch_index=0,batches=1,rgb_history_batches=1)
        rgba=np.ones((6,8,4),dtype='<f4');guide=np.zeros((6,8,16),dtype='<f4');guide[...,3]=1.
        calls=[]
        class Owner:
            def capture(_,f,r):
                calls.append('capture')
                return SimpleNamespace(planes=[SimpleNamespace(channel=c,data=bytes(8*6*(3 if c is self.entry.Channel.RGB else 1 if c is self.entry.Channel.VALID else 4))) for c in self.entry.Channel])
            def read_linear_batch(_):calls.append('batch');return dict(meta,data=rgba.tobytes())
            def read_linear_mean(_):calls.append('mean');return dict(meta,data=rgba.tobytes())
            def read_denoising_guides(_,*,accumulated):
                calls.append('guide');return dict(meta,data=guide.tobytes(),format='DIELECTRIC_GUIDES64F32_LE',record_stride=64)
            def diagnostics(_):return dict(device=dict(resident_dielectric_info=dict(counters_valid=True,fatal_flags=0),
                resident_footprint_info=dict(valid=1,fatal_flags=0),resident_dielectric_microfacet_info=dict(valid=1,numerical_failure=0),
                resident_work_schedule_info=dict(valid=1,camera_samples_per_submit=2)))
        _,_,row=self.entry.capture(Owner(),scene,parked,0,self.args)
        self.assertEqual(calls,['capture','batch','mean','guide']);self.assertTrue(row['one_independent_batch_per_motion_state'])
        meta['batch_index']=1
        with self.assertRaisesRegex(RuntimeError,'single accepted motion state'):
            self.entry.capture(Owner(),scene,parked,0,self.args)


if __name__=='__main__':unittest.main()
