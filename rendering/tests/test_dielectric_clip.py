"""Primary clipping admission with real polygons; no renderer or GPU is loaded.

Open triangles isolate clipping geometry. Closed-boundary topology is admitted
separately before this per-frame check; the underwater fixture is a full box.
"""
import ctypes as ct
from dataclasses import replace
import math
import unittest
from unittest.mock import patch

from phymeo_rendering.assets import DielectricMaterial, Material, Mesh
from phymeo_rendering.backends import UnsupportedRequestError
from phymeo_rendering.backends import _dielectric_clip as clipping
from phymeo_rendering.backends._dielectric_clip import validate_dielectric_clipping
from phymeo_rendering.backends._native_device import Parameters, validate_parameters
from phymeo_rendering.mesh_data import TriangleMesh
from phymeo_rendering.scene import Instance, VisualScene

IDENTITY = (1.,0.,0.,0., 0.,1.,0.,0., 0.,0.,1.,0., 0.,0.,0.,1.)


def parameters(*, near=.1, far=3., cx=50., cy=50., view=IDENTITY):
    result = Parameters()
    result.view[:] = view
    result.intrinsics[:] = (100.,100.,cx,cy)
    result.clipping[:] = (100.,100.,near,far)
    result.options[:] = (1.,1e-5,0.,0.)
    result.counts[2] = 1
    validate_parameters(result)
    return result


def triangle(depth=1., *, x=0., y=0., radius=.01):
    return ((x-radius,y-radius,-depth), (x+radius,y-radius,-depth), (x,y+radius,-depth))


def fixture(points, *, faces=((0,1,2),), opaque=False):
    mesh = TriangleMesh(tuple(points), ((0.,0.,1.),)*len(points), tuple(faces), 'a'*64)
    surface = (Material('surface',(1.,)*3,0.,0.) if opaque else
               DielectricMaterial('surface',(1.,)*3,0.,0.,ior=1.333))
    scene = VisualScene('clip-fixture',(Mesh('mesh','unloaded.gltf'),),(surface,),
                        (Instance(7,'mesh','surface','node'),))
    return scene, {'mesh':mesh}


def matrices(*values):
    return (ct.c_float*(16*len(values)))(*(c for matrix in values for c in matrix))


def box_fixture(*, front=1., back=1., width=1.):
    points = ((-width,-width,-front),(width,-width,-front),(width,width,-front),(-width,width,-front),
              (-width,-width,back),(width,-width,back),(width,width,back),(-width,width,back))
    faces = ((0,2,1),(0,3,2),(4,5,6),(4,6,7),(0,1,5),(0,5,4),
             (3,7,6),(3,6,2),(0,4,7),(0,7,3),(1,2,6),(1,6,5))
    return fixture(points,faces=faces)


def sphere_fixture(*, radius=.58, segments=48, rings=24):
    points = [(0.,0.,radius)]
    for i in range(1,rings):
        theta = math.pi*i/rings
        points.extend((radius*math.sin(theta)*math.cos(2*math.pi*j/segments),
                       radius*math.sin(theta)*math.sin(2*math.pi*j/segments),
                       radius*math.cos(theta)) for j in range(segments))
    south = len(points);points.append((0.,0.,-radius))
    faces = [(0,1+j,1+(j+1)%segments) for j in range(segments)]
    for i in range(rings-2):
        a,b = 1+i*segments,1+(i+1)*segments
        for j in range(segments):
            k = (j+1)%segments
            faces.extend(((a+j,b+j,b+k),(a+j,b+k,a+k)))
    a = 1+(rings-2)*segments
    faces.extend((a+j,south,a+(j+1)%segments) for j in range(segments))
    return fixture(points,faces=faces)


def rigid(angle, translation):
    c,s = math.cos(angle),math.sin(angle)
    return (c,0.,-s,0., 0.,1.,0.,0., s,0.,c,0., *translation,1.)


class DielectricClipTests(unittest.TestCase):
    def admit(self, data, *, params=None, world=IDENTITY, camera_media=()):
        scene, decoded = data
        return validate_dielectric_clipping(scene,decoded,matrices(world),params or parameters(),
                                            camera_media=camera_media)

    def test_visible_unclipped_boundary_is_accepted(self):
        self.assertIsNone(self.admit(fixture(triangle(1.))))

    def test_entire_visible_boundary_before_near_is_rejected(self):
        with self.assertRaisesRegex(UnsupportedRequestError, 'before or cuts primary near'):
            self.admit(fixture(triangle(.05)))

    def test_triangle_cutting_near_is_rejected(self):
        points = ((-.01,-.01,-.05),(.01,-.01,-.2),(0.,.01,-.2))
        with self.assertRaisesRegex(UnsupportedRequestError, 'near'):
            self.admit(fixture(points))

    def test_exact_near_and_far_touches_are_conservatively_rejected(self):
        for depth, name in ((.1,'near'),(3.,'far')):
            with self.subTest(depth=depth), self.assertRaisesRegex(UnsupportedRequestError,name):
                self.admit(fixture(triangle(depth)))

    def test_triangle_cutting_far_is_rejected(self):
        points = ((-.01,-.01,-2.5),(.01,-.01,-3.5),(0.,.01,-3.5))
        with self.assertRaisesRegex(UnsupportedRequestError, 'far'):
            self.admit(fixture(points))

    def test_nonseed_boundary_entirely_past_far_remains_secondary_geometry(self):
        self.assertIsNone(self.admit(fixture(triangle(4.))))

    def test_seed_entirely_past_far_is_rejected_before_sky_can_bypass_transport(self):
        with self.assertRaisesRegex(UnsupportedRequestError, 'camera medium.*every vertex before far'):
            self.admit(fixture(triangle(4.)),camera_media=(7,))

    def test_seed_requires_even_offscreen_vertices_to_be_before_far(self):
        points = ((10.,0.,-2.),(11.,0.,-4.),(10.,1.,-2.))
        self.assertIsNone(self.admit(fixture(points)))
        with self.assertRaisesRegex(UnsupportedRequestError, 'camera medium'):
            self.admit(fixture(points),camera_media=(7,))

    def test_front_back_and_side_faces_of_a_legal_underwater_box_are_accepted(self):
        self.assertIsNone(self.admit(box_fixture(),camera_media=(7,)))

    def test_wide_underwater_box_is_not_rejected_from_its_aabb_near_overlap(self):
        self.assertIsNone(self.admit(box_fixture(width=10.),camera_media=(7,)))

    def test_underwater_box_with_primary_front_wall_cut_by_far_is_rejected(self):
        with self.assertRaisesRegex(UnsupportedRequestError, 'camera medium'):
            self.admit(box_fixture(front=4.),camera_media=(7,))

    def test_underwater_box_with_primary_front_wall_before_near_is_rejected(self):
        with self.assertRaisesRegex(UnsupportedRequestError, 'near'):
            self.admit(box_fixture(front=.05),camera_media=(7,))

    def test_true_side_polygon_clipping_allows_eye_depth_crossing_sidewall(self):
        # The triangle spans forward depths -1..3, but x=1 enters the side
        # frustum only at depth 2. An AABB near test would wrongly reject it.
        points = ((1.,-1.,1.),(1.,1.,1.),(1.,0.,-3.))
        self.assertIsNone(self.admit(fixture(points),params=parameters(far=4.)))

    def test_side_only_near_and_far_geometry_is_not_rejected(self):
        self.assertIsNone(self.admit(fixture(triangle(.05,x=10.))))
        points = ((10.,-.1,-2.),(10.,.1,-4.),(11.,0.,-4.))
        self.assertIsNone(self.admit(fixture(points)))

    def test_behind_camera_geometry_is_allowed_for_secondary_reflections(self):
        for depth in (-.05,-1.,-10.):
            self.assertIsNone(self.admit(fixture(triangle(depth))))

    def test_offaxis_horizontal_principal_point_controls_actual_side_planes(self):
        points = triangle(.05,x=.075,radius=.005)
        self.assertIsNone(self.admit(fixture(points)))
        with self.assertRaisesRegex(UnsupportedRequestError, 'near'):
            self.admit(fixture(points),params=parameters(cx=-100.))
        self.assertIsNone(self.admit(fixture(triangle(.05,radius=.005)),params=parameters(cx=-100.)))

    def test_offaxis_vertical_principal_point_matches_native_y_sign(self):
        points = triangle(.05,y=-.075,radius=.005)
        self.assertIsNone(self.admit(fixture(points)))
        with self.assertRaisesRegex(UnsupportedRequestError, 'near'):
            self.admit(fixture(points),params=parameters(cy=-100.))

    def test_projection_cancellation_at_viewport_edge_has_a_conservative_margin(self):
        # At cx=width the rewritten right-plane depth coefficient is zero.
        # Native clip-x still adds a depth-sized term before comparing with w.
        data = fixture(triangle(.05,x=1e-10,radius=1e-11))
        with self.assertRaisesRegex(UnsupportedRequestError,'near'):
            self.admit(data,params=parameters(cx=100.))

    def test_column_major_world_translation_changes_forward_depth(self):
        world = (*IDENTITY[:14],-2.,1.)
        self.assertIsNone(self.admit(fixture(triangle(.05)),world=world))
        view = (*IDENTITY[:14],2.,1.)
        with self.assertRaisesRegex(UnsupportedRequestError,'near'):
            self.admit(fixture(triangle(.05)),world=world,params=parameters(view=view))

    def test_world_and_inverse_view_rigid_rotation_are_applied_in_native_order(self):
        world = (0.,0.,-1.,0., 0.,1.,0.,0., 1.,0.,0.,0., 0.,0.,-2.,1.)
        inverse = (0.,0.,1.,0., 0.,1.,0.,0., -1.,0.,0.,0., -2.,0.,0.,1.)
        data = fixture(triangle(.05))
        self.assertIsNone(self.admit(data,world=world))
        with self.assertRaisesRegex(UnsupportedRequestError,'near'):
            self.admit(data,world=world,params=parameters(view=inverse))

    def test_instance_matrix_slot_follows_full_scene_order_including_opaque(self):
        scene,decoded = fixture(triangle(.05))
        plain = Material('opaque',(1.,)*3,0.,1.)
        scene = replace(scene,materials=(*scene.materials,plain),
                        instances=(Instance(1,'mesh','opaque','other'),*scene.instances))
        deep = (*IDENTITY[:14],-1.,1.)
        self.assertIsNone(validate_dielectric_clipping(scene,decoded,matrices(IDENTITY,deep),parameters()))
        with self.assertRaisesRegex(UnsupportedRequestError,'instance 7'):
            validate_dielectric_clipping(scene,decoded,matrices(deep,IDENTITY),parameters())

    def test_opaque_or_unbound_dielectric_does_not_probe_optical_clipping(self):
        self.assertIsNone(self.admit(fixture(triangle(.05),opaque=True)))
        scene,decoded = fixture(triangle(.05))
        scene = replace(scene,instances=())
        self.assertIsNone(validate_dielectric_clipping(scene,decoded,(),None))

    def test_fp32_boundary_margin_is_conservative_but_not_a_global_aabb_epsilon(self):
        with self.assertRaisesRegex(UnsupportedRequestError,'near'):
            self.admit(fixture(triangle(.10000003)))
        self.assertIsNone(self.admit(fixture(triangle(.10001))))
        self.assertIsNone(self.admit(fixture(triangle(2.9999))))

    def test_invalid_matrix_extent_and_nonfinite_transform_fail_explicitly(self):
        scene,decoded = fixture(triangle())
        with self.assertRaisesRegex(ValueError,'one column-major matrix'):
            validate_dielectric_clipping(scene,decoded,(),parameters())
        bad = list(IDENTITY);bad[14]=float('inf')
        with self.assertRaisesRegex(UnsupportedRequestError,'FP32'):
            self.admit((scene,decoded),world=bad)

    def test_safe_detailed_sphere_uses_bounded_corner_work_without_polygon_clipping(self):
        data = sphere_fixture()
        world = rigid(.37,(-.72,.1,-3.))
        with patch.object(clipping,'_matvec',wraps=clipping._matvec) as transform:
            with patch.object(clipping,'_clip_side',side_effect=AssertionError('unexpected detailed clipping')):
                self.assertIsNone(self.admit(data,world=world,params=parameters(far=20.)))
        # Work depends on eight bounds corners, not the sphere's 1106 vertices.
        self.assertLess(transform.call_count,len(data[1]['mesh'].positions)//10)

    def test_fast_and_detailed_agree_for_rotated_translated_closed_sphere_and_box(self):
        for data in (sphere_fixture(),box_fixture()):
            for angle,translation in ((0.,(-.72,0.,-3.)),(.37,(.72,.2,-5.)),(1.4,(2.,-.5,-7.))):
                for camera in (IDENTITY,rigid(-.17,(.1,-.2,.3))):
                    with self.subTest(vertices=len(data[1]['mesh'].positions),angle=angle,camera=camera):
                        params = parameters(far=20.,view=camera)
                        world = rigid(angle,translation)
                        self.assertIsNone(self.admit(data,world=world,params=params))
                        with patch.object(clipping,'_safe_depth_box',return_value=False):
                            self.assertIsNone(self.admit(data,world=world,params=params))

    def test_unsafe_aabb_does_not_reject_underwater_or_secondary_sidewall(self):
        for data,params,seed in ((box_fixture(),parameters(),(7,)),
                                (fixture(((1.,-1.,1.),(1.,1.,1.),(1.,0.,-3.))),parameters(far=4.),())):
            with patch.object(clipping,'_clip_side',wraps=clipping._clip_side) as polygons:
                self.assertIsNone(self.admit(data,params=params,camera_media=seed))
            self.assertGreater(polygons.call_count,0)

    def test_synthetic_aabb_corner_overflow_falls_back_instead_of_rejecting(self):
        # x=y=3e38 is only an AABB corner; the actual triangle never contains it.
        # A 45-degree rotation overflows that synthetic sum but actual vertices
        # have finite FP32 transforms. The optimization must defer to detail.
        data = fixture(((3e38,0.,-1.),(0.,3e38,-1.),(0.,0.,-1.)))
        c = math.sqrt(.5)
        world = (c,c,0.,0., -c,c,0.,0., 0.,0.,1.,0., 0.,0.,0.,1.)
        params = parameters();params.intrinsics[:]=(1.,1.,50.,50.)
        with patch.object(clipping,'_clip_side',wraps=clipping._clip_side) as polygons:
            self.assertIsNone(self.admit(data,world=world,params=params))
        self.assertGreater(polygons.call_count,0)


if __name__ == '__main__':
    unittest.main()
