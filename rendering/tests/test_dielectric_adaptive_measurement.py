"""CPU anchors for the predeclared independent Q04 measurement, no GPU mocks."""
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
    from measure_dielectric_adaptive import declared_protocol,fixture,quality


@unittest.skipUnless(np is not None,'Q04 measurement examples require optional NumPy/Pillow')
class AdaptiveMeasurementTests(unittest.TestCase):
    def test_seed_pooling_does_not_hide_opposite_signed_error(self):
        reference = np.ones((2,3,3));mask = np.ones((2,3),bool)
        result = quality([reference-.1,reference+.1],reference,mask)
        self.assertAlmostEqual(result['pooled_seed_rgb_rmse'],.1)
        self.assertAlmostEqual(result['mean_image_rgb_rmse'],0.)
        self.assertAlmostEqual(result['relative_mean_luminance_bias'],0.)

    def test_background_and_sphere_rois_are_fixed_by_geometry(self):
        with TemporaryDirectory() as root:
            _,_,camera,studio,masks = fixture(root)
        self.assertEqual((camera.width,camera.height),(128,96))
        self.assertTrue(all(mask.shape==(96,128) and mask.dtype==bool and mask.any() for mask in masks.values()))
        self.assertFalse((masks['object']&masks['background']).any())
        self.assertFalse((masks['object']&masks['edge']).any())
        self.assertIsNone(studio.environment_map)
        self.assertGreater(masks['background'].sum(),9000)

    def test_pilot_and_reference_budgets_and_seed_domains_are_predeclared(self):
        p = declared_protocol()
        self.assertEqual(len(p['seeds']),8);self.assertEqual(len(p['reference_seeds']),8)
        self.assertFalse(set(p['seeds'])&set(p['reference_seeds']))
        self.assertEqual(p['adaptive']['pilot_batches'],4)
        self.assertEqual(p['adaptive']['max_batches'],16)
        self.assertEqual(p['reference_batches'],64)
        self.assertIn('include adaptive pilot and production',p['uniform_match'])


if __name__=='__main__':unittest.main()
