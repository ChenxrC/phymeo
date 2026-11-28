"""Independent-exposure keys and optional accumulation admission, without GPU."""
import ctypes as ct
from dataclasses import replace
import unittest
from types import SimpleNamespace
from phymeo_rendering.backends import UnsupportedRequestError,BackendUnavailableError
from phymeo_rendering.backends.native import NativeBackend,NativeRenderSession
from phymeo_rendering.backends._native_linear import LinearHistory
from phymeo_rendering.backends._native_dielectric_accumulation import (
    DielectricAccumulationHistory,DielectricAccumulationInfo,configure_accumulation)
from phymeo_rendering.scene import FrameKey,SceneFrame,NodePose,Pose,VisualScene
from phymeo_rendering.cameras import Camera

class DielectricAccumulationContract(unittest.TestCase):
    def setUp(self):
        self.key=FrameKey('scene','world',0,1,1,'authored')
        self.frame=SceneFrame(self.key,1.,(NodePose('body',Pose()),))
        self.camera=Camera('cam',self.key,Pose(),8,6,10.,10.,4.,3.,.01,20.)
        self.history=DielectricAccumulationHistory(4,8)

    def accept(self,frame=None,camera=None,lights=()):
        key,reasons=self.history.prepare(frame or self.frame,camera or self.camera,lights)
        self.history.commit(key,reasons);return reasons

    def test_prepare_is_readonly_and_publication_advances_only_once(self):
        key,reasons=self.history.prepare(self.frame,self.camera)
        self.assertEqual(self.history.batches,0)
        self.assertEqual(reasons,['new_session'])
        self.history.commit(key,reasons)
        self.assertEqual(self.accept(),[])
        info=self.history.diagnostics()
        self.assertEqual(info['batches'],2)
        self.assertEqual(info['primary_samples_per_pixel'],8)
        self.assertEqual(info['nominal_fresnel_path_budget_per_pixel'],64)
        self.assertFalse(info['temporal_reprojection'])

    def test_complete_exposure_changes_invalidate_even_equal_poses(self):
        for frame in (replace(self.frame,time_s=2.),replace(self.frame,key=replace(self.key,revision=2)),
                      replace(self.frame,key=replace(self.key,tick=2)),replace(self.frame,key=replace(self.key,epoch=1))):
            with self.subTest(frame=frame):
                self.history=DielectricAccumulationHistory(4,8);self.accept()
                self.assertTrue(self.accept(frame=frame));self.assertEqual(self.history.batches,1)

    def test_camera_transforms_lights_and_extent_invalidate(self):
        self.accept()
        for camera in (replace(self.camera,width=10),replace(self.camera,fx_px=11.),replace(self.camera,world_pose=Pose((.1,0.,0.)))):
            self.assertIn('camera' if camera.width==8 else 'extent',self.accept(camera=camera))
        moved=replace(self.frame,nodes=(NodePose('body',Pose((1.,0.,0.))),))
        self.assertIn('transforms',self.accept(frame=moved))
        self.assertIn('lights',self.accept(frame=moved,lights=((1.,2.,3.),)))

    def test_maximum_budget_allows_changed_exposure_to_restart(self):
        self.accept();self.history.batches=4096
        with self.assertRaises(UnsupportedRequestError):self.history.prepare(self.frame,self.camera)
        self.accept(frame=replace(self.frame,time_s=3.))
        self.assertEqual(self.history.batches,1)

    def test_explicit_and_failed_capture_resets_discard_history(self):
        self.accept();self.accept();self.history.reset('failed_capture')
        self.assertEqual(self.history.batches,0);self.assertIsNone(self.history.key)
        self.assertEqual(self.accept(),['failed_capture'])
        self.assertEqual(self.history.batches,1)

    def test_configuration_is_opt_in_strict_and_abi_optional(self):
        self.assertFalse(NativeBackend().dielectric_accumulation)
        args=dict(resident=True,shadow_mode='ray_query',linear_output=True,dielectric_mode='smooth')
        self.assertTrue(NativeBackend(**args,dielectric_accumulation=True).dielectric_accumulation)
        with self.assertRaises(UnsupportedRequestError):NativeBackend(dielectric_accumulation=True)
        for value in (1,None,'yes'):
            with self.assertRaises(TypeError):NativeBackend(**args,dielectric_accumulation=value)
        class Old: _lib=object()
        with self.assertRaisesRegex(BackendUnavailableError,'accumulation ABI'):
            configure_accumulation(Old(),4,8)

    def test_public_rgb_reads_have_one_consistent_exposure_identity(self):
        scene=VisualScene('scene',(),(),())
        device=SimpleNamespace(_handle=1,_progressive_read=lambda *args:0,_dielectric_batch_read=lambda *args:0)
        single=LinearHistory();single.commit(*single.prepare(self.frame,self.camera))
        delegate=SimpleNamespace(progressive_history=single,device=device,dielectric_info=None,exposure=1.,supports=lambda *args:True,capture=lambda *args:None,close=lambda:None,diagnostics=lambda:{})
        owner=NativeRenderSession(scene,delegate)
        raw=owner.read_linear_frame()
        self.assertEqual(raw['frame_key']['revision'],self.key.revision)
        self.assertEqual(raw['time_s'],self.frame.time_s)
        delegate.progressive_history=self.history
        self.accept();self.accept()
        batch=owner.read_linear_batch();mean=owner.read_linear_mean()
        for field in ('frame_key','time_s','batch_index','rgb_history_batches','camera_samples_per_batch','fresnel_samples_per_camera'):
            self.assertEqual(batch[field],mean[field],field)
        self.assertEqual(batch['batches'],1);self.assertEqual(mean['batches'],2)
        self.assertEqual(batch['rgb_history_batches'],2)

    def test_exact_optional_abi_layout(self):
        self.assertEqual(ct.sizeof(DielectricAccumulationInfo),64)
        self.assertEqual(DielectricAccumulationInfo.rgb_captures.offset,32)
        self.assertEqual(DielectricAccumulationInfo.raw_readback_bytes.offset,56)

if __name__=='__main__':unittest.main()
