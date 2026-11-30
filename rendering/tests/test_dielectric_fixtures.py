"""CPU-only validation of independently authored native optics fixtures."""
import importlib.util
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from phymeo_rendering.assets import DielectricMaterial
from phymeo_rendering.dielectric_geometry import validate_dielectric_boundary
from phymeo_rendering.mesh_data import load_mesh
from phymeo_rendering.scene import validate_scene_frame
from phymeo_rendering.cameras import validate_exposure

spec=importlib.util.spec_from_file_location('dielectric_fixture',Path(__file__).parents[1]/'examples/_dielectric_scene.py')
fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)


class DielectricFixtureTests(unittest.TestCase):
    def test_box_has_exact_seams_outward_winding_and_analytic_volume(self):
        with TemporaryDirectory() as directory:
            mesh=fixture.box(directory,'box',(-1.,-2.,-3.),(1.,2.,3.))
            report=validate_dielectric_boundary(load_mesh(mesh))
            self.assertEqual((report.vertex_count,report.topology_vertex_count,report.face_count),(24,8,12))
            self.assertEqual(report.signed_volume_m3,48.)

    def test_sphere_uses_closed_shared_poles_and_no_degenerate_triangles(self):
        with TemporaryDirectory() as directory:
            report=validate_dielectric_boundary(load_mesh(fixture.sphere(directory,'sphere',radius=.5)))
            self.assertEqual(report.component_count,1)
            self.assertTrue(report.closed)
            self.assertLess(abs(report.signed_volume_m3/(4*math.pi*.5**3/3)-1),.01)

    def test_all_fixture_refractors_pass_the_boundary_policy_and_camera_contract(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            scenes=[fixture.slab_scene(root/'slab'),fixture.refraction_scene(root/'snell'),
                    fixture.nested_scene(root/'nested'),fixture.offscreen_scene(root/'offscreen'),fixture.tir_scene(root/'tir'),
                    fixture.demo_scene(root/'demo')[0]]
            for scene in scenes:
                with self.subTest(scene=scene.key):
                    meshes={m.id:load_mesh(m) for m in scene.meshes}
                    materials={m.id:m for m in scene.materials}
                    for instance in scene.instances:
                        material=materials[instance.material_id]
                        if isinstance(material,DielectricMaterial):
                            self.assertTrue(validate_dielectric_boundary(meshes[instance.mesh_id],thin_walled=material.thin_walled).valid)
                    frame,camera=fixture.exposure(scene)
                    validate_scene_frame(scene,frame);validate_exposure(frame,camera)
                    self.assertEqual((camera.cx_px,camera.cy_px),(64.5,48.5))

    def test_background_cut_is_strictly_between_snell_and_unrefracted_paths(self):
        with TemporaryDirectory() as directory:
            scene=fixture.refraction_scene(directory)
            left=load_mesh(next(m for m in scene.meshes if m.id=='left'))
            cut=max(p[0] for p in left.positions)
            # A 0.4 camera slope refracts to tan(theta_t)=~0.2555 inside n=1.5.
            expected=1.+.5*(.4/math.sqrt(1+.4**2)/1.5)/math.sqrt(1-(.4/math.sqrt(1+.4**2)/1.5)**2)
            self.assertLess(expected,cut)
            self.assertLess(cut,1.2)

    def test_reflected_target_is_behind_the_original_camera(self):
        with TemporaryDirectory() as directory:
            scene=fixture.offscreen_scene(directory)
            target=load_mesh(next(m for m in scene.meshes if m.id=='target'))
            self.assertTrue(all(p[2]==1. for p in target.positions))
            self.assertTrue(all(n==(0.,0.,-1.) for n in target.normals))


if __name__=='__main__':unittest.main()
