"""Hand-computable quality metrics: low variance cannot hide lost structure."""
import math
import unittest

try:
    import numpy as np
except ImportError:
    np = None

from phymeo_rendering.denoising_quality import (linear_luminance,luminance_quality,
    detail_contrast_quality,edge_locations,edge_displacement)


@unittest.skipUnless(np is not None,'quality measurements require optional NumPy')
class DenoisingQualityTests(unittest.TestCase):
    def test_rec709_primaries_and_gray_without_display_exposure(self):
        values = np.array([[[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],[4.,4.,4.]]])
        np.testing.assert_allclose(linear_luminance(values),[[.2126,.7152,.0722,4.]])

    def test_seed_variance_and_mean_bias_have_analytic_values(self):
        reference = np.ones((3,4,3));roi = np.ones((3,4),dtype=bool)
        result = luminance_quality([reference-.1,reference+.1],reference,roi)
        self.assertAlmostEqual(result['noise_rms_standard_deviation'],math.sqrt(.02))
        self.assertAlmostEqual(result['relative_mean_luminance_bias'],0.)
        self.assertAlmostEqual(result['mean_luminance_rmse'],0.)
        biased = luminance_quality([reference*1.04]*2,reference,roi)
        self.assertAlmostEqual(biased['relative_mean_luminance_bias'],.04)
        self.assertAlmostEqual(biased['noise_rms_standard_deviation'],0.)

    def test_dark_reference_and_insufficient_seed_sets_are_inapplicable(self):
        image = np.zeros((2,2,3));roi = np.ones((2,2),dtype=bool)
        with self.assertRaisesRegex(ValueError,'zero-luminance'):
            luminance_quality([image,image],image,roi)
        with self.assertRaisesRegex(ValueError,'at least two'):
            luminance_quality([image],image+1,roi)

    def test_fixed_roi_includes_error_and_does_not_choose_bright_pixels(self):
        reference = np.ones((2,2,3));image = reference.copy();image[0,0] = 2.
        roi = np.array([[True,False],[False,False]])
        result = luminance_quality([image,image],reference,roi)
        self.assertAlmostEqual(result['relative_mean_luminance_bias'],1.)
        with self.assertRaisesRegex(ValueError,'boolean mask'):
            luminance_quality([image,image],reference,roi.astype(int))

    def test_contrast_reports_true_modulation_and_blur_loss(self):
        reference = np.zeros((4,8,3));reference[:,2:4] = 1.;reference[:,6:8] = 1.
        roi = np.ones((4,8),bool)
        retained = reference*.9+.07
        result = detail_contrast_quality(retained,reference,roi)
        self.assertAlmostEqual(result['reference_aligned_contrast_ratio'],.9)
        erased = detail_contrast_quality(np.full_like(reference,.5),reference,roi)
        self.assertAlmostEqual(erased['reference_aligned_contrast_ratio'],0.)
        self.assertGreater(erased['luminance_rmse'],result['luminance_rmse'])
        self.assertGreater(erased['gradient_error_rms'],result['gradient_error_rms'])

    def test_detail_contrast_needs_actual_reference_structure(self):
        image = np.ones((3,4,3))
        with self.assertRaisesRegex(ValueError,'nonconstant reference'):
            detail_contrast_quality(image,image,np.ones((3,4),bool))

    def test_subpixel_edge_shift_matches_analytic_ramp(self):
        x = np.arange(64)+.5
        reference = np.tile(np.clip((x-30.)/4.+.5,0.,1.),(5,1))
        shifted = np.tile(np.clip((x-30.25)/4.+.5,0.,1.),(5,1))
        result = edge_displacement(shifted,reference,np.full(5,30.))
        self.assertTrue(result['valid'])
        self.assertAlmostEqual(result['maximum_absolute_shift_px'],.25)
        self.assertAlmostEqual(result['mean_signed_shift_px'],.25)

    def test_no_crossing_or_double_edge_cannot_silently_pass(self):
        reference = np.tile(np.arange(32)>=16,(2,1)).astype(float)
        result = edge_displacement(np.zeros_like(reference),reference,np.full(2,16.))
        self.assertFalse(result['valid'])
        self.assertEqual(result['invalid_rows'],[0,1])
        two = reference.copy();two[:,19:21] = 0.
        crossings = edge_locations(two,np.full(2,16.),radius=8.)
        self.assertEqual(crossings['invalid_rows'][0]['crossings'],3)


if __name__ == '__main__':
    unittest.main()
