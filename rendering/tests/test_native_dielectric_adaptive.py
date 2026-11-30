"""Held-out allocation/sequence bounds and partial raw contracts without GPU."""
import ctypes as ct
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
import unittest
from phymeo_rendering.backends import UnsupportedRequestError,BackendUnavailableError
from phymeo_rendering.backends.native import NativeBackend,NativeRenderSession,DielectricAdaptiveSampling
from phymeo_rendering.backends._native_dielectric_adaptive import (
    AdaptiveSettings,AdaptiveInfo,frozen_allocation,scheduled_active,sequence_salt,configure_adaptive,read_sampling)
from phymeo_rendering.backends._native_dielectric_accumulation import DielectricAccumulationHistory
from phymeo_rendering.backends._native_dielectric_guides import guide_frame
from phymeo_rendering.scene import FrameKey,SceneFrame,NodePose,Pose,VisualScene
from phymeo_rendering.cameras import Camera

class AdaptiveContract(unittest.TestCase):
    def test_default_is_disabled_and_existing_paths_remain_available(self):
        self.assertIsNone(NativeBackend().dielectric_adaptive)
        args=dict(resident=True,shadow_mode='ray_query',linear_output=True,dielectric_mode='smooth',dielectric_accumulation=True,dielectric_camera_samples=4,dielectric_samples=8)
        self.assertIsInstance(NativeBackend(**args,dielectric_adaptive=True).dielectric_adaptive,DielectricAdaptiveSampling)
        for extra in (dict(dielectric_accumulation=False),dict(dielectric_samples=2),dict(dielectric_camera_samples=1)):
            with self.assertRaises(UnsupportedRequestError):NativeBackend(**dict(args,**extra),dielectric_adaptive=True)
        for x in (0,1,'on',{},()):
            with self.assertRaises(TypeError):NativeBackend(**args,dielectric_adaptive=x)

    def test_strict_budget_and_preexposure_tolerance_types(self):
        for args in (dict(min_batches=3),dict(max_batches=65),dict(pilot_batches=1),dict(pilot_batches=9),
            dict(exploration_interval=0),dict(min_batches=16,max_batches=8),dict(min_batches=True),
            dict(absolute_error=-.1),dict(relative_error=float('inf')),dict(luminance_floor=0.),
            dict(relative_error=True),dict(absolute_error=0.,relative_error=0.),
            dict(absolute_error=0.,relative_error=2**-126,luminance_floor=2**-126)):
            with self.subTest(args=args),self.assertRaises((ValueError,TypeError)):DielectricAdaptiveSampling(**args)

    def test_abi_sizes_and_optional_missing_library(self):
        self.assertEqual(ct.sizeof(AdaptiveSettings),32);self.assertEqual(ct.sizeof(AdaptiveInfo),192)
        self.assertEqual(AdaptiveInfo.pilot_subcaptures.offset,64)
        self.assertEqual(AdaptiveInfo.stats_readback_bytes.offset,184)
        class Old:_lib=object()
        with self.assertRaises(BackendUnavailableError):configure_adaptive(Old(),DielectricAdaptiveSampling())
        class Untouchable:
            def __getattr__(self,name):raise AssertionError(name)
        self.assertIsNone(configure_adaptive(Untouchable(),None))

    def test_uint_pilot_and_production_domains_are_disjoint_including_zero(self):
        pilots={sequence_salt(i,pilot=True) for i in range(8)}
        production={sequence_salt(i,pilot=False) for i in range(64)}
        self.assertEqual(len(pilots),8);self.assertEqual(len(production),64)
        self.assertFalse(pilots & production);self.assertEqual(sequence_salt(0,pilot=False),0)

    def test_frozen_variance_allocation_has_bounded_finite_extremes(self):
        cfg=DielectricAdaptiveSampling()
        self.assertEqual(frozen_allocation((.5,)*4,cfg),4)
        self.assertEqual(frozen_allocation((0.,0.,1.,0.),cfg),16)
        self.assertEqual(frozen_allocation((0.,1e30,0.,1e30),cfg),16)
        with self.assertRaises(ValueError):frozen_allocation((0.,float('nan'),0.,0.),cfg)

    def test_periodic_exploration_is_counted_and_global_limit_is_finite(self):
        cfg=DielectricAdaptiveSampling();count=0;active=[]
        for index in range(cfg.max_batches):
            used=scheduled_active(count,4,index,cfg);active.append(used);count+=used
        self.assertEqual([i for i,a in enumerate(active) if a],[0,1,2,3,7,11,15])
        self.assertEqual(count,7);self.assertFalse(scheduled_active(count,4,16,cfg))
        self.assertTrue(all(scheduled_active(i,16,i,cfg) for i in range(16)))

    def test_history_limit_resets_on_new_exposure_not_production_observations(self):
        key=FrameKey('scene','world',0,0,0,'authored');frame=SceneFrame(key,0.,(NodePose('node',Pose()),))
        camera=Camera('cam',key,Pose(),8,6,10.,10.,4.,3.,.01,20.)
        h=DielectricAccumulationHistory(4,8);h.adaptive=DielectricAdaptiveSampling(max_batches=8)
        for i in range(8):h.commit(*h.prepare(frame,camera))
        with self.assertRaises(UnsupportedRequestError):h.prepare(frame,camera)
        h.commit(*h.prepare(replace(frame,time_s=1.),camera));self.assertEqual(h.batches,1)

    def test_partial_raw_requires_explicit_opt_in_and_same_history_mask(self):
        key=FrameKey('scene','world',0,0,0,'authored');frame=SceneFrame(key,0.,())
        camera=Camera('cam',key,Pose(),8,6,10.,10.,4.,3.,.01,20.)
        history=DielectricAccumulationHistory(4,8);history.adaptive=DielectricAdaptiveSampling(max_batches=8)
        history.commit(*history.prepare(frame,camera));history.batches=5
        device=SimpleNamespace(_handle=1,_dielectric_batch_read=lambda *args:0,_progressive_read=lambda *args:0)
        delegate=SimpleNamespace(progressive_history=history,device=device,dielectric_info={'camera_samples':4,'samples_per_pixel':8},
            guides_enabled=True,supports=lambda *a:True,capture=lambda *a:None,close=lambda:None,diagnostics=lambda:{})
        owner=NativeRenderSession(VisualScene('scene',(),(),()),delegate)
        info=dict(valid=1,width=8,height=6,production_batches=5,last_active_pixels=0,production_camera_rays=768,pilot_camera_rays=768)
        with patch('phymeo_rendering.backends.native.query_adaptive',return_value=info):
            with self.assertRaises(UnsupportedRequestError):owner.read_linear_batch()
            raw=owner.read_linear_batch(allow_partial=True)
            self.assertTrue(raw['raw_is_partial']);self.assertIn('inactive',raw['alpha'])
            self.assertIsNone(raw['primary_samples_per_pixel'])
            mean=owner.read_linear_mean();self.assertFalse(mean['raw_is_partial'])
            frame_guides=guide_frame(bytes(8*6*48),width=8,height=6,batches=5,camera_samples=4,fresnel_samples=8,accumulated=False)
            with patch('phymeo_rendering.backends.native.read_guides',return_value=frame_guides):
                with self.assertRaises(UnsupportedRequestError):owner.read_denoising_guides(accumulated=False)
                guides=owner.read_denoising_guides(accumulated=False,allow_partial=True)
                self.assertTrue(guides['raw_is_partial']);self.assertIsNone(guides['nominal_fresnel_paths_per_pixel'])
                self.assertEqual(guides['nominal_max_fresnel_paths_per_pixel'],160)

    def test_sampling_read_rejects_mismatched_native_layout(self):
        with patch('phymeo_rendering.backends._native_dielectric_adaptive.query_adaptive',return_value=dict(valid=1,production_batches=1,
            adaptive_abi_version=1,record_bytes=48,width=8,height=6)):
            with self.assertRaises(BackendUnavailableError):read_sampling(object())

if __name__=='__main__':unittest.main()
