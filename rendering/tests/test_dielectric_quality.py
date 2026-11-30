"""Hand-checkable geometric and statistical anchors for quality measurements."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np

spec=importlib.util.spec_from_file_location('dielectric_quality',Path(__file__).parents[1]/'examples/_dielectric_quality.py')
quality=importlib.util.module_from_spec(spec);spec.loader.exec_module(quality)


class DielectricQualityTests(unittest.TestCase):
    def test_diagonal_half_pixel_and_total_triangle_area(self):
        a=quality.slanted_edge_coverage(4,4,slope=1.,intercept=0.)
        np.testing.assert_allclose(np.diag(a),.5,atol=1e-14)
        self.assertEqual(a.sum(),8.)
        self.assertEqual(a[0,3],0.);self.assertEqual(a[3,0],1.)

    def test_quarter_pixel_vertical_strip(self):
        a=quality.slanted_edge_coverage(4,4,slope=0.,intercept=.25)
        np.testing.assert_allclose(a[:,0],.25)
        np.testing.assert_array_equal(a[:,1:],0.)
        self.assertEqual(a.sum(),1.)

    def test_polygon_outside_film_does_not_create_coverage(self):
        np.testing.assert_array_equal(quality.exact_pixel_coverage([(-2,-2),(-1,-2),(-1,-1)],3,3),0.)
        np.testing.assert_array_equal(quality.exact_pixel_coverage([(-1,-1),(4,-1),(4,4),(-1,4)],3,3),1.)

    def test_analytic_box_length_and_parallel_miss(self):
        planes=[((1,0,0),1),((-1,0,0),1),((0,1,0),1),((0,-1,0),1),((0,0,1),-1),((0,0,-1),2)]
        d=np.array([[0.,0.,-1.],[1.,0.,0.],[0.,0.,1.]])
        np.testing.assert_allclose(quality.halfspace_path_length(d,planes),(1.,0.,0.))
        np.testing.assert_allclose(quality.halfspace_path_length(d[:1],planes,origin=(0,0,-1.5)),(.5,))

    def test_oblique_box_path_is_metres_not_forward_depth(self):
        planes=[((1,0,0),10),((-1,0,0),10),((0,1,0),10),((0,-1,0),10),((0,0,1),-1),((0,0,-1),2)]
        np.testing.assert_allclose(quality.halfspace_path_length(np.array([[.6,0.,-.8]]),planes),(1.25,))

    def test_matched_ior_absorption_reference_hits_known_normal_ray(self):
        a=quality.prism_transmittance_reference(1,1,fx=1.,fy=1.,cx=.5,cy=.5,
            side_slope=0.,side_intercept=1.,front=-2.,back=-2.5,attenuation=.25,samples_per_axis=1)
        self.assertAlmostEqual(a[0,0],.5)

    def test_empty_volume_has_unit_transmittance(self):
        a=quality.prism_transmittance_reference(2,2,fx=10.,fy=10.,cx=1.,cy=1.,
            side_slope=0.,side_intercept=-10.,samples_per_axis=4)
        np.testing.assert_array_equal(a,1.)

    def test_error_and_noise_are_separate_quantities(self):
        base=np.ones((3,4,3));offset=.2*np.ones_like(base)
        error=quality.image_error(base+offset,base)
        self.assertAlmostEqual(error['rmse'],.2)
        self.assertAlmostEqual(quality.seed_noise([base+offset,base+offset])['rms_standard_deviation'],0.)
        self.assertAlmostEqual(quality.seed_noise([base-offset,base+offset])['rms_standard_deviation'],.2)

    def test_matched_motion_is_not_mislabeled_as_flicker(self):
        motion=np.arange(4)[:,None,None,None]*np.ones((4,2,2,3))
        result=quality.temporal_residual(motion+.1,motion)
        self.assertAlmostEqual(result['residual_rms'],.1)
        self.assertLess(result['residual_change_rms'],1e-14)

    def test_gradient_error_does_not_hide_noise_interpretation(self):
        base=np.zeros((3,3,3));step=base.copy();step[:,1:]=1.
        result=quality.interior_gradient_error(step,base,np.ones((3,3),bool))
        self.assertGreater(result['gradient_error_rms'],0.)
        self.assertIn('MC',result['interpretation'])


if __name__=='__main__':unittest.main()
