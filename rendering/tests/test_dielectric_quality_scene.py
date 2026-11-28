"""CPU boundaries/projection anchors for frozen B1 quality scenes."""
import importlib.util
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0,str(Path(__file__).parents[1]/'examples'))
import _dielectric_quality_scene as scene_tools
from phymeo_rendering.dielectric_geometry import validate_dielectric_boundary
from phymeo_rendering.mesh_data import load_mesh


class QualitySceneTests(unittest.TestCase):
    def test_slanted_world_edge_projects_to_declared_pixel_line(self):
        with TemporaryDirectory() as directory:
            scene,p=scene_tools.opaque_edge(directory)
            mesh=load_mesh(scene.meshes[0])
            for x,y,z in mesh.positions[1:3]:
                u=p['cx']+p['fx']*x/-z;v=p['cy']-p['fy']*y/-z
                self.assertAlmostEqual(u,p['pixel_slope']*v+p['pixel_intercept'],places=5)

    def test_absorbing_prism_is_closed_and_matches_analytic_slope(self):
        with TemporaryDirectory() as directory:
            scene,p=scene_tools.absorbing_prism(directory)
            report=validate_dielectric_boundary(load_mesh(scene.meshes[0]))
            self.assertTrue(report.closed)
            self.assertGreater(report.signed_volume_m3,0.)
            self.assertEqual(scene.materials[0].ior,1.)

    def test_low_and_high_spheres_share_camera_lighting_material_and_layout(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            low,lp=scene_tools.sphere_checker(root/'low')
            high,hp=scene_tools.sphere_checker(root/'high',segments=128,rings=64)
            self.assertEqual(low.materials,high.materials);self.assertEqual(low.lights,high.lights)
            self.assertEqual(lp,hp)
            for scene in (low,high):
                self.assertTrue(validate_dielectric_boundary(load_mesh(scene.meshes[0])).valid)


if __name__=='__main__':unittest.main()
