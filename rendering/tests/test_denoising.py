"""Contract checks plus opt-in real OIDN CPU execution, never a fake filter."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from phymeo_rendering.denoising import DenoisingError, DenoisingUnavailableError, OIDNDenoiser

try:
    import numpy as np
except ImportError:
    np = None


class DenoisingDependencyTests(unittest.TestCase):
    def test_missing_dependency_is_explicit_and_never_a_filter_fallback(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(DenoisingUnavailableError, 'provide library_path'):
                OIDNDenoiser()
        with self.assertRaisesRegex(DenoisingUnavailableError, 'does not exist'):
            OIDNDenoiser(Path(__file__).parent/'missing-OIDN-library.dll')

    def test_device_configuration_is_validated_before_loading(self):
        for value in (True,0,-1,257,1.5):
            with self.subTest(threads=value),self.assertRaisesRegex(ValueError,'num_threads'):
                OIDNDenoiser('missing.dll',num_threads=value)
        for value in (True,0.,-1.,float('nan'),float('inf'),1e100,1e-100):
            with self.subTest(scale=value),self.assertRaisesRegex(ValueError,'input_scale'):
                OIDNDenoiser('missing.dll',input_scale=value)


@unittest.skipUnless(np is not None and os.environ.get('PHYMEO_OIDN_LIBRARY'),
    'set PHYMEO_OIDN_LIBRARY to explicitly run the actual OIDN CPU tests')
class ActualOIDNTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.denoiser = OIDNDenoiser(os.environ['PHYMEO_OIDN_LIBRARY'],num_threads=4)

    @classmethod
    def tearDownClass(cls):
        cls.denoiser.close()

    def test_constant_hdr_is_linear_separate_and_has_real_cpu_identity(self):
        image = np.full((48,64,3),4.,dtype='<f4')
        before = image.copy()
        result = self.denoiser.denoise(image)
        np.testing.assert_array_equal(image,before)
        self.assertFalse(np.shares_memory(image,result.rgb))
        self.assertTrue(np.isfinite(result.rgb).all())
        self.assertLess(abs(float(result.rgb.mean())-4.),.04)
        self.assertGreater(float(result.rgb.min()),1.)  # not tone mapped/clipped
        self.assertEqual(result.metadata['device_type'],1)
        self.assertGreaterEqual(result.metadata['runtime_version'],20000)
        self.assertEqual(len(result.metadata['library_sha256']),64)
        self.assertFalse(result.metadata['exposure_applied'])
        self.assertFalse(result.metadata['temporal_history'])

    def test_known_noisy_step_reduces_reference_error_without_erasing_edge(self):
        reference = np.full((64,96,3),.2,dtype='<f4');reference[:,48:] = .8
        noisy = np.maximum(0.,reference+np.random.default_rng(17).normal(0.,.06,reference.shape)).astype('<f4')
        normal = np.zeros_like(noisy);normal[...,2] = -1.
        output = self.denoiser.denoise(noisy,albedo=reference,normal=normal).rgb
        before = np.sqrt(np.mean((noisy-reference)**2))
        after = np.sqrt(np.mean((output-reference)**2))
        self.assertLess(after,before*.5)
        self.assertGreater(float(output[:,56:].mean()-output[:,:40].mean()),.54)
        self.assertLess(abs(float(output.mean()-reference.mean())),.015)

    def test_strided_terminal_means_and_missing_surface_zero_remain_unchanged(self):
        packed = np.zeros((48,64,12),dtype='<f4')
        packed[:,:,:3] = .3;packed[:,:,6] = -.5;packed[:,:,3] = .5
        color = np.full((48,64,3),.5,dtype='<f4')
        packed[:,0:8,:] = 0.
        before = packed.copy()
        result = self.denoiser.denoise(color,albedo=packed[:,:,:3],normal=packed[:,:,4:7])
        np.testing.assert_array_equal(packed,before)
        self.assertTrue(np.isfinite(result.rgb).all())
        self.assertFalse(result.metadata['clean_aux'])
        self.assertIn('no coverage division',result.metadata['guide_policy'])

    def test_aux_prefilter_executes_real_filters_and_is_distinctly_labelled(self):
        color = np.full((48,64,3),.5,dtype='<f4')
        albedo = np.full_like(color,.4)
        normal = np.zeros_like(color);normal[:,:,2] = 1.
        output = self.denoiser.denoise(color,albedo=albedo,normal=normal,prefilter_aux=True)
        self.assertTrue(np.isfinite(output.rgb).all())
        self.assertTrue(output.metadata['auxiliary_prefiltered'])
        self.assertTrue(output.metadata['clean_aux'])
        np.testing.assert_array_equal(albedo,np.full_like(color,.4))

    def test_invalid_hdr_or_guides_never_reach_filter(self):
        valid = np.ones((8,8,3),dtype='<f4')
        for color in (np.ones((8,8,4)),np.full((8,8,3),float('nan')),-valid):
            with self.subTest(color_shape=color.shape),self.assertRaises(ValueError):
                self.denoiser.denoise(color)
        with self.assertRaisesRegex(ValueError,'shape must match'):
            self.denoiser.denoise(valid,albedo=np.ones((4,4,3)))
        with self.assertRaisesRegex(ValueError,'normal guidance requires'):
            self.denoiser.denoise(valid,normal=valid)
        with self.assertRaisesRegex(ValueError,'albedo values'):
            self.denoiser.denoise(valid,albedo=valid*2)
        with self.assertRaisesRegex(ValueError,'normal values'):
            self.denoiser.denoise(valid,albedo=valid,normal=valid*2)

    def test_strength_is_global_fp32_linear_blend_with_exact_endpoints(self):
        image = np.full((48,64,3),.5,dtype='<f4')
        image = np.maximum(0.,image+np.random.default_rng(29).normal(0.,.04,image.shape)).astype('<f4')
        full = self.denoiser.denoise(image)
        explicit = self.denoiser.denoise(image,strength=1.)
        np.testing.assert_array_equal(full.rgb,explicit.rgb)
        zero = self.denoiser.denoise(image,strength=0.)
        np.testing.assert_array_equal(zero.rgb,image)
        self.assertFalse(np.shares_memory(zero.rgb,image))
        self.assertTrue(zero.metadata['full_filter_executed'])
        mixed = self.denoiser.denoise(image,strength=.1)
        a = np.float32(.1)
        expected = image*(np.float32(1)-a)+full.rgb*a
        np.testing.assert_array_equal(mixed.rgb,expected)
        self.assertEqual(mixed.metadata['strength'],float(a))
        self.assertEqual(mixed.metadata['full_filter_rgb_sha256'],full.metadata['full_filter_rgb_sha256'])
        self.assertFalse(mixed.metadata['exposure_applied'])

    def test_invalid_strength_is_rejected_without_silent_zero(self):
        image = np.ones((8,8,3),dtype='<f4')
        for strength in (True,'0.1',-.1,1.01,float('nan'),float('inf'),1e-100):
            with self.subTest(strength=strength),self.assertRaises((ValueError,TypeError)):
                self.denoiser.denoise(image,strength=strength)


if __name__ == '__main__':
    unittest.main()
