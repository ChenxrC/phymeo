"""Single-frame HDR admission/history; no synthetic GPU color oracle."""
from dataclasses import replace
import unittest
from phymeo_rendering.backends import UnsupportedRequestError
from phymeo_rendering.backends.native import NativeBackend
from phymeo_rendering.backends._native_linear import LinearHistory
import test_native_progressive as progressive


class LinearContract(unittest.TestCase):
    def test_explicit_admission_and_legacy_default(self):
        self.assertFalse(NativeBackend().linear_output)
        self.assertTrue(NativeBackend(resident=True,linear_output=True).linear_output)
        for value in (None,1,'yes'):
            with self.assertRaises(TypeError):NativeBackend(linear_output=value)
        for opts in ({}, {'resident':True,'msaa_samples':4},
                     {'resident':True,'shadow_mode':'ray_query'},
                     {'resident':True,'progressive':True},
                     {'resident':True,'shared_cuda_device':0}):
            with self.assertRaises(UnsupportedRequestError):NativeBackend(linear_output=True,**opts)

    def test_each_rgb_is_one_frame_and_prepare_is_read_only(self):
        helper=progressive.ProgressiveContract()
        history=LinearHistory()
        frame,camera=helper.fixture()
        key,reasons=history.prepare(frame,camera)
        self.assertEqual(history.batches,0)
        history.commit(key,reasons)
        for tick in (0,1,4097):
            key,reasons=history.prepare(*helper.fixture(tick))
            self.assertEqual(reasons,['single_frame'])
            history.commit(key,reasons)
            self.assertEqual(history.batches,1)
        self.assertEqual(history.rgb_captures,4)
        self.assertEqual(history.key['frame_key'].tick,4097)
        self.assertEqual(history.key['time_s'],4097.)
        self.assertFalse(history.diagnostics()['accumulation'])
        self.assertEqual(history.diagnostics()['primary_visibility_samples'],1)

    def test_failed_publication_has_no_retained_exposure(self):
        history=LinearHistory()
        history.commit(*history.prepare(*progressive.ProgressiveContract().fixture()))
        history.reset('failed_capture')
        self.assertFalse(history.diagnostics()['retained_rgb_exposure'])
        self.assertIsNone(history.key)

if __name__=='__main__':unittest.main()
