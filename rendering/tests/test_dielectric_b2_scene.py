"""B2 scene/mask checks run before any observed denoising result."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

try:
    import numpy as np
except ImportError:
    np = None

sys.path.insert(0,str(Path(__file__).parents[1]/'examples'))
from _dielectric_b2_scene import detail_scene,detail_exposure,rectangle_roi,film_object_roi,detail_board_x
from _dielectric_scene import exposure
from phymeo_rendering.dielectric_geometry import analyze_dielectric_boundary
from phymeo_rendering.mesh_data import load_mesh
from phymeo_rendering.scene import Pose


class B2SceneTests(unittest.TestCase):
    def test_plate_is_real_closed_mesh_with_fixed_ior_and_camera(self):
        with TemporaryDirectory() as root:
            scene = detail_scene(root)
            plate = next(m for m in scene.meshes if m.id=='detail-glass')
            report = analyze_dielectric_boundary(load_mesh(plate))
            self.assertTrue(report.valid)
            self.assertEqual(scene.materials[0].ior,1.5)
            _,camera = detail_exposure(scene)
            self.assertEqual((camera.width,camera.height,camera.fx_px),(256,192,200.))

    def test_analytic_refracted_check_width_is_at_least_two_pixels(self):
        # In the frozen x=80..176 ROI, one pixel moves <.015m on the board;
        # therefore a declared .03m cell cannot project narrower than2px.
        increments = [detail_board_x(x+1)-detail_board_x(x) for x in range(80,176)]
        self.assertLess(max(increments),.015)
        self.assertGreater(min(.03/step for step in increments),2.)

    @unittest.skipUnless(np is not None,'ROI checks require optional NumPy')
    def test_rectangles_and_analytic_sphere_mask_are_image_independent(self):
        with TemporaryDirectory() as root:
            scene = detail_scene(root)
            _,camera = exposure(scene,width=960,height=540,camera_pose=Pose())
            full = film_object_roi(camera,silhouette_margin_px=0.)
            eroded = film_object_roi(camera,silhouette_margin_px=2.)
            self.assertTrue(eroded.any())
            self.assertTrue((full|~eroded).all())
            self.assertLess(eroded.sum(),full.sum())
            self.assertFalse(full[0,0]);self.assertFalse(full[270,480])
            mask = rectangle_roi(960,540,[216,332,264,368])
            self.assertEqual(int(mask.sum()),48*36)
            with self.assertRaises(ValueError):rectangle_roi(16,16,[0,0,17,16])


if __name__=='__main__':
    unittest.main()
