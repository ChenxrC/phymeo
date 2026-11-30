"""CPU controlled-input/reference tests; no native device or mocked quality."""
import copy
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

try:
    import numpy as np
    import PIL
except ImportError:
    np=None

sys.path.insert(0,str(Path(__file__).parents[1]/'examples'))
if np is not None:
    from _dielectric_b3a_scene import fixture,controlled_film_scene,texture_bytes,analytic_panels
    from _dielectric_b3a_reference import bilinear,srgb_linear,fresnel,pixel_reference,point_radiance,ray_directions,bounded_ratio,validate_protocol
    from phymeo_rendering.mesh_data import load_mesh
    from phymeo_rendering.dielectric_geometry import validate_dielectric_boundary
    from phymeo_rendering.assets import DielectricMaterial,TexturedMaterial


def minimal_protocol():
    # The committed fixture definitions require only these physical fields.
    cases={}
    for case in ('oblique_npot','parallel_glass','tir_reflection','normal_hdr','environment_hdr','rough_quartet','geometric_edge'):
        cases[case]=dict(size=[256,144],focal_px=220.,alias_roi_xyxy=[20,32,104,112],detail_roi_xyxy=[160,32,224,112],alias_uv_cycles_per_m=4.,detail_uv_cycles_per_m=.1)
    cases['oblique_npot'].update(plane_tilt_degrees=55.,detail_uv_cycles_per_m=.015)
    cases['parallel_glass'].update(glass_front_z_m=-1.,glass_back_z_m=-1.4,board_z_m=-3.,ior=1.5)
    cases['tir_reflection'].update(glass_front_z_m=-1.,glass_back_z_m=1.,board_z_m=.75,ior=1.5,camera_yaw_degrees=60.,camera_media=[7],focal_px=480.,alias_uv_cycles_per_m=8.)
    cases['environment_hdr']=dict(size=[128,96],focal_px=24.,alias_roi_xyxy=[40,24,88,72])
    cases['rough_quartet'].update(roughness=[0.,.05,.15,.3],plate_centers_x_m=[-.9,-.3,.3,.9],rough_rois_xyxy=[[48,48,72,96],[92,48,116,96],[136,48,160,96],[180,48,204,96]])
    cases['geometric_edge']=dict(size=[96,64],focal_px=128.)
    return dict(schema='phymeo-b3a-quality-protocol-v1',status='frozen-before-first-B3-capture',cases=cases,
        seeds=[0,7,19,42,59,71,83,97],reference_seeds=[113,127,139,151,163,179,191,211],camera_samples=16,
        fresnel_paths=8,uniform_batches=8,reference_batches=64,max_events=32,adaptive=False,accumulation=True,
        guides=True,smooth_normals=True,dielectric_mode='ggx',roughness_controls=[0.,.05,.15,.3],
        variants={'off':dict(texture_filtering='legacy',texture_max_anisotropy=8),'on':dict(texture_filtering='footprint',texture_max_anisotropy=8)},
        targets=dict(alias_rgb_rmse_on_over_off_max=.8,mean_linear_luminance_relative_bias_max=.03,
            resolvable_detail_contrast_reference_ratio_min=.9,detail_rgb_rmse_on_over_off_max=1.02,
            detail_gradient_error_on_over_off_max=1.02,edge_shift_px_max=.5,single_scatter_power_energy_max=1.02))


@unittest.skipUnless(np is not None,'B3A reference examples need optional NumPy/Pillow')
class B3AReferenceTests(unittest.TestCase):
    def test_actual_uv_npot_and_closed_roughness_inputs(self):
        p=minimal_protocol()
        with TemporaryDirectory() as root:
            for case in p['cases']:
                scene,frame,camera,studio,masks,extra=fixture(case,Path(root)/case,p)
                for mesh in scene.meshes:load_mesh(mesh)
                for instance in scene.instances:
                    material=next(m for m in scene.materials if m.id==instance.material_id)
                    mesh=next(m for m in scene.meshes if m.id==instance.mesh_id)
                    if isinstance(material,DielectricMaterial):validate_dielectric_boundary(load_mesh(mesh))
                    if isinstance(material,TexturedMaterial):self.assertIsNotNone(load_mesh(mesh).texcoords)
                self.assertTrue(all(mask.any() for mask in masks.values()))
                if case=='rough_quartet':
                    self.assertEqual([m.roughness for m in scene.materials if isinstance(m,DielectricMaterial)],[0.,.05,.15,.3])
            self.assertEqual(texture_bytes('color').shape,(193,257,3))

    def test_srgb_before_bilinear_and_periodic_negative_uv(self):
        image=srgb_linear(np.array([[[0,0,0],[255,255,255]]],dtype=np.uint8))
        np.testing.assert_allclose(bilinear(image,np.array([[.5,.5]])),.5)
        self.assertGreater(.5-float(srgb_linear(127.5)),.28)
        points=np.array([[.173,-.317],[-1.012,2.37]])
        actual=srgb_linear(texture_bytes('color'))
        np.testing.assert_allclose(bilinear(actual,points),bilinear(actual,points+np.array((3.,-2.))),atol=1e-12)

    def test_normal_incidence_slab_against_geometric_series(self):
        p=minimal_protocol()
        with TemporaryDirectory() as root:
            _,_,camera,_,_,extra=fixture('parallel_glass',root,p)
            with patch('_dielectric_b3a_reference.texture_bytes',return_value=np.full((3,5,3),255,dtype=np.uint8)):
                measured=point_radiance('parallel_glass',camera,extra,np.array([128.]),np.array([72.]))
            F=.04;opaque_direct=.96+.04/4
            # Two normal shadow boundaries and the independent all-round-trip
            # transmission series, not sample/eval/PDF division.
            expected=opaque_direct*(1-F)**2*(1-F)/(1+F)
            np.testing.assert_allclose(measured,expected,rtol=1e-13,atol=1e-13)
            self.assertAlmostEqual(float(fresnel(1.,1.,1.5)),.04,places=15)

    def test_tir_roi_includes_corner_pixel_footprints(self):
        p=minimal_protocol()
        with TemporaryDirectory() as root:
            _,_,camera,_,masks,extra=fixture('tir_reflection',root,p)
            for mask in masks.values():
                y,x=np.nonzero(mask)
                for offset in (0.,1.):
                    d=ray_directions(camera,x+offset,y+offset)
                    self.assertTrue(np.all(fresnel(-d[...,2],1.5,1.)==1.))
            at_center=ray_directions(camera,np.array([128.]),np.array([72.]))[0]
            self.assertAlmostEqual(-at_center[0]/at_center[2],-math.tan(math.pi/3),places=13)

    def test_bounded_slab_tail_matches_all16_terms_with_declared_error_bound(self):
        with TemporaryDirectory() as root:
            _,_,camera,_,_,extra=fixture('parallel_glass',root,minimal_protocol())
            panels=analytic_panels(extra);work={}
            x=np.array([20.25,73.125,180.75,223.99]);y=np.array([32.125,71.3,82.5,111.99])
            full=point_radiance('parallel_glass',camera,extra,x,y,dict(panels=panels,force_all_slab_terms=True))
            fast=point_radiance('parallel_glass',camera,extra,x,y,dict(panels=panels,work=work))
            self.assertLessEqual(float(np.max(abs(full-fast))),work['max_omitted_absolute_rgb_bound']+2e-16)
            self.assertLessEqual(work['max_omitted_absolute_rgb_bound'],1e-12)
            self.assertLess(work['minimum_evaluated_slab_terms'],16)

    def test_off_axis_uploaded_f32_interface_shift_has_analytic_anchor(self):
        with TemporaryDirectory() as root:
            _,_,camera,_,_,extra=fixture('parallel_glass',root,minimal_protocol())
            self.assertEqual(extra['glass_back_z_m'],float(np.float32(-1.4)))
            x=np.array([180.25]);y=np.array([72.]);d=ray_directions(camera,x,y)[0]
            slope=d[0]/-d[2];inside_slope=(d[0]/1.5)/math.sqrt(1-(d[0]/1.5)**2)
            F=float(fresnel(-d[2],1.,1.5));delta=float(np.float32(-1.4))+1.4
            expected=delta*(1-F)**2*(slope/(1-F*F)-inside_slope*(1+F*F)/(1-F*F)**2)
            def board_x(origin,direction,panels,**kwargs):
                hit=origin+(origin[...,2]+3.)[...,None]/(-direction[...,2,None])*direction
                return np.repeat(hit[...,:1],3,axis=-1)
            prepared=dict(panels=analytic_panels(extra),force_all_slab_terms=True)
            with patch('_dielectric_b3a_reference._panel_radiance',side_effect=board_x):
                actual=point_radiance('parallel_glass',camera,extra,x,y,prepared)
                nominal=point_radiance('parallel_glass',camera,dict(extra,glass_back_z_m=-1.4),x,y,prepared)
            self.assertGreater(abs(expected),1e-10)
            np.testing.assert_allclose(actual-nominal,expected,rtol=0,atol=2e-16)

    def test_pixel_integrator_has_exact_polynomial_anchor(self):
        with TemporaryDirectory() as root:
            _,_,camera,_,_,extra=fixture('oblique_npot',root,minimal_protocol())
            def polynomial(case,camera,extra,x,y,prepared):
                return np.stack((x*x,y,x*y),axis=-1)
            with patch('_dielectric_b3a_reference.point_radiance',side_effect=polynomial):
                actual=pixel_reference('oblique_npot',camera,extra,[2+3*camera.width],axis=2)
            np.testing.assert_allclose(actual,[[19/3,3.5,2.5*3.5]],rtol=1e-14)

    def test_resolvable_checker_width_is_at_least_two_pixels_before_gpu(self):
        p=minimal_protocol()
        with TemporaryDirectory() as root:
            for case in ('oblique_npot','parallel_glass','tir_reflection'):
                _,_,camera,_,masks,extra=fixture(case,Path(root)/case,p)
                # World-to-UV derivatives measured analytically from this
                # controlled plane path, not inferred from a captured image.
                y,x=np.nonzero(masks['detail']);x=x+.5;y=y+.5
                def hit_xy(px,py):
                    d=ray_directions(camera,px,py)
                    if case=='oblique_npot':
                        panel=analytic_panels(extra)[1];t=(panel['point']@panel['normal'])/(d@panel['normal']);P=t[:,None]*d
                        delta=P-panel['point'];st=np.stack((delta@panel['e1'],delta@panel['e2']),axis=-1)@panel['inv_gram'].T
                        return panel['uv0']+st[:,:1]*panel['uv1']+st[:,1:]*panel['uv2']
                    if case=='parallel_glass':
                        q=d[:,:2]/1.5;dz=-np.sqrt(1-(q*q).sum(axis=1))
                        P=2.6*d[:,:2]/(-d[:,2,None])+.4*q/(-dz[:,None])
                    else:P=2.75*d[:,:2]/(-d[:,2,None])
                    return P*.1
                a=hit_xy(x,y);dx=(hit_xy(x+.5,y)-hit_xy(x-.5,y))*np.array((257,193));dy=(hit_xy(x,y+.5)-hit_xy(x,y-.5))*np.array((257,193))
                max_rate=np.maximum(np.linalg.norm(dx,axis=1),np.linalg.norm(dy,axis=1)).max()
                self.assertGreaterEqual(2/max_rate,2.,case)

    def test_frozen_protocol_and_zero_baseline_have_explicit_failure(self):
        p=minimal_protocol();validate_protocol(p)
        broken=copy.deepcopy(p);broken['cases'].pop('normal_hdr')
        with self.assertRaises(ValueError):validate_protocol(broken)
        broken=copy.deepcopy(p);broken['uniform_batches']=16
        with self.assertRaises(ValueError):validate_protocol(broken)
        self.assertIsNone(bounded_ratio(0.,0.))
        self.assertEqual(bounded_ratio(0.,0.,zero_zero=1.),1.)
        self.assertTrue(math.isinf(bounded_ratio(.01,0.)))

    def test_controlled_movie_has_actual_normal_and_four_roughness_values(self):
        from film_native_dielectric import demo_exposure
        with TemporaryDirectory() as root:
            scene,poses=controlled_film_scene(root)
            self.assertEqual({m.roughness for m in scene.materials if isinstance(m,DielectricMaterial)},{0.,.05,.15,.3})
            self.assertTrue(any(isinstance(m,TexturedMaterial) and m.normal_map is not None for m in scene.materials))
            for index in (0,48,58,85,152,299):
                frame,camera=demo_exposure(scene,poses,index,fps=30,total_frames=300,width=960,height=540)
                phase=2*math.pi*index/300
                np.testing.assert_allclose(camera.world_pose.position_m,(.20*math.sin(phase),.10*math.cos(phase),.06*math.sin(phase*.5)),rtol=0,atol=2e-16)
                self.assertEqual(frame.time_s,index/30)
                self.assertEqual(frame.key.revision,index)


if __name__=='__main__':unittest.main()
