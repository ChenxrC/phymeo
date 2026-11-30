"""Admission, exact optional ABI layout and CPU consumers of smooth transport."""
from dataclasses import replace
from pathlib import Path
import ctypes as ct
import unittest
from unittest.mock import patch,Mock

from phymeo_rendering.assets import DielectricMaterial,Material,Mesh
from phymeo_rendering.backends import UnsupportedRequestError,BackendUnavailableError
from phymeo_rendering.backends.native import NativeBackend
from phymeo_rendering.backends._native_dielectric import (
    ResidentDielectric,ResidentDielectricInfo,pack_dielectrics,validate_options,
    validate_scene_declaration,bind_dielectrics,
)
from phymeo_rendering.mesh_data import load_mesh
from phymeo_rendering.scene import VisualScene,Instance
from phymeo_rendering.scene import FrameKey,SceneFrame,NodePose,Pose
from phymeo_rendering.cameras import Camera
from phymeo_rendering.outputs import Channel
from phymeo_rendering.pipeline import CaptureRequest,RenderPath


def water(**kw):
    return DielectricMaterial('water',(1.,1.,1.),0.,0.,ior=1.333,**kw)


class NativeDielectricContractTests(unittest.TestCase):
    def setUp(self):
        self.mesh=Mesh('box',(Path(__file__).parent/'fixtures/g1/block.gltf').resolve().as_uri())
        self.decoded={'box':load_mesh(self.mesh)}

    def scene(self,*materials):
        return VisualScene('optics',(self.mesh,),materials,
                           tuple(Instance(7+i,'box',m.id,'node'+str(i)) for i,m in enumerate(materials)))

    def test_abi_layout_is_exact_and_disabled_records_zero(self):
        self.assertEqual((ct.sizeof(ResidentDielectric),ct.sizeof(ResidentDielectricInfo)),(32,128))
        self.assertEqual(ResidentDielectric.attenuation.offset,16)
        self.assertEqual(ResidentDielectricInfo.fatal_flags.offset,48)
        self.assertEqual(ResidentDielectricInfo.reserved.offset,112)
        upload=pack_dielectrics(self.scene(Material('paint',(.3,)*3,0.,.4)),self.decoded)
        self.assertEqual(bytes(upload.records),bytes(32))
        self.assertEqual(upload.declaration['instances'],[])

    def test_optical_coefficients_and_none_distance_sentinel(self):
        m=water(attenuation_color=(.25,.5,1.),attenuation_distance=2.)
        upload=pack_dielectrics(self.scene(m),self.decoded)
        self.assertEqual(tuple(upload.records[0].optical),(ct.c_float(1.333).value,1.,1.,1.))
        self.assertEqual(tuple(upload.records[0].attenuation),(.25,.5,1.,2.))
        self.assertEqual(pack_dielectrics(self.scene(water()),self.decoded).records[0].attenuation[3],0.)
        self.assertEqual(upload.declaration['geometry']['box']['validation'],'uploaded FP32 positions')

    def test_camera_seed_uses_boundary_instance_slots_in_outer_to_inner_order(self):
        outer=water()
        bubble=DielectricMaterial('bubble',(1.,)*3,0.,0.,ior=1.,exterior_ior=1.333,medium_id='air')
        scene=self.scene(outer,bubble)
        upload=pack_dielectrics(scene,self.decoded,camera_media=(7,8))
        self.assertEqual(upload.camera_slots,(0,1))
        for seed in ((8,7),(8,),(9,),(7,7)):
            with self.subTest(seed=seed),self.assertRaises(ValueError):
                pack_dielectrics(scene,self.decoded,camera_media=seed)

    def test_camera_cannot_seed_an_opaque_boundary(self):
        with self.assertRaisesRegex(ValueError,'not dielectric'):
            pack_dielectrics(self.scene(Material('paint',(1.,)*3,0.,0.)),self.decoded,camera_media=(7,))

    def test_declared_unsupported_materials_fail_before_library_probe(self):
        base=water()
        for m in (replace(base,roughness=.1),replace(base,thin_walled=True),
                  replace(base,base_color=(.8,1.,1.)),replace(base,transmission=.5)):
            with self.subTest(material=m),patch('phymeo_rendering.backends.native.require_library') as probe:
                backend=NativeBackend(resident=True,shadow_mode='ray_query',linear_output=True,dielectric_mode='smooth')
                with self.assertRaises(UnsupportedRequestError):backend.open_scene(self.scene(m))
                probe.assert_not_called()

    def test_none_mode_still_rejects_dielectric_instead_of_opaque_fallback(self):
        with self.assertRaisesRegex(UnsupportedRequestError,'dielectric'):
            validate_scene_declaration(self.scene(water()),'none')

    def test_smooth_mode_requires_declared_complete_configuration(self):
        good=dict(resident=True,shadow_mode='ray_query',linear_output=True,dielectric_mode='smooth')
        self.assertEqual(NativeBackend(**good).dielectric_samples,16)
        for extra in ({'resident':False},{'shadow_mode':'software'},{'linear_output':False},
                      {'progressive':True},{'msaa_samples':4},{'indirect_mode':'diffuse_bounce'},
                      {'reflection_mode':'single_bounce'}):
            with self.subTest(extra=extra),self.assertRaises((UnsupportedRequestError,ValueError)):
                NativeBackend(**(good|extra))

    def test_options_are_bounded_and_never_silently_ignored(self):
        for args,error in (
            (('oops',16,16,0,()),ValueError),((True,16,16,0,()),TypeError),
            (('smooth',True,16,0,()),TypeError),(('smooth',1,16,0,()),ValueError),
            (('smooth',33,16,0,()),ValueError),(('smooth',16,0,0,()),ValueError),
            (('smooth',16,65,0,()),ValueError),(('smooth',16,16,-1,()),ValueError),
            (('smooth',16,16,2**32,()),ValueError),(('smooth',16,16,0,[]),TypeError),
            (('smooth',16,16,0,(True,)),ValueError),(('smooth',16,16,0,tuple(range(1,10))),ValueError),
            (('none',16,32,0,()),UnsupportedRequestError),
        ):
            with self.subTest(args=args),self.assertRaises(error):validate_options(*args)

    def test_absorption_underflow_or_nearwhite_loss_is_explicit(self):
        for m in (water(attenuation_distance=1e-100),
                  water(attenuation_distance=1e-40),
                  water(attenuation_color=(1e-100,1.,1.),attenuation_distance=1.),
                  water(attenuation_color=(1-1e-12,)*3,attenuation_distance=1e-12)):
            with self.subTest(material=m),self.assertRaisesRegex(ValueError,'FP32'):
                pack_dielectrics(self.scene(m),self.decoded)

    def test_ior_contrast_cannot_silently_round_away(self):
        m=DielectricMaterial('tiny-contrast',(1.,)*3,0.,0.,ior=1+1e-12)
        with self.assertRaisesRegex(ValueError,'contrast'):
            pack_dielectrics(self.scene(m),self.decoded)

    def test_same_medium_identity_cannot_have_conflicting_coefficients(self):
        a=replace(water(),medium_id='shared-water')
        b=replace(a,id='water-copy',attenuation_distance=2.,attenuation_color=(.5,)*3)
        with self.assertRaisesRegex(ValueError,'conflicting'):
            pack_dielectrics(self.scene(a,b),self.decoded)

    def test_uploaded_fp32_boundary_is_validated_not_only_original_doubles(self):
        mesh=self.decoded['box']
        moved=replace(mesh,positions=tuple((x+1e8,y,z) for x,y,z in mesh.positions))
        with self.assertRaises(ValueError):
            pack_dielectrics(self.scene(water()),{'box':moved})

    def test_older_native_dll_without_optional_abi_is_not_a_fallback(self):
        class Device:
            _lib=object()
        with self.assertRaisesRegex(BackendUnavailableError,'ABI unavailable'):
            bind_dielectrics(Device())

    def clipping_consumer(self,channels):
        from phymeo_rendering.backends.native import _NativeDelegate
        scene=self.scene(water())
        key=FrameKey(scene.key,'world',0,0,0,'accepted_endpoint')
        frame=SceneFrame(key,0.,(NodePose('node0',Pose()),))
        camera=Camera('cam',key,Pose(),1,1,1.,1.,.5,.5,.05,20.)
        delegate=object.__new__(_NativeDelegate)
        delegate.scene=scene;delegate.meshes=self.decoded;delegate.resident=True
        delegate.triangles=12;delegate.exposure=1.;delegate.effective_lights=()
        delegate.dielectric_info={'camera_medium_instances':[]}
        delegate.progressive_history=None
        delegate.limits={}
        delegate.device=Mock()
        delegate.device.render.side_effect=RuntimeError('native draw reached')
        return delegate,frame,CaptureRequest(camera,RenderPath.RASTER,channels)

    def test_clipped_rgb_is_rejected_before_native_draw(self):
        delegate,frame,request=self.clipping_consumer((Channel.RGB,))
        with patch('phymeo_rendering.backends.native.validate_dielectric_clipping',
                   side_effect=UnsupportedRequestError('clipped medium')) as preflight:
            with self.assertRaisesRegex(UnsupportedRequestError,'clipped medium'):
                delegate.capture(frame,request)
        preflight.assert_called_once()
        delegate.device.render.assert_not_called()

    def test_sensor_only_draw_does_not_apply_rgb_transport_clip_policy(self):
        delegate,frame,request=self.clipping_consumer((Channel.FORWARD_DEPTH,))
        with patch('phymeo_rendering.backends.native.validate_dielectric_clipping',
                   side_effect=UnsupportedRequestError('clipped medium')) as preflight:
            with self.assertRaisesRegex(RuntimeError,'native draw reached'):
                delegate.capture(frame,request)
        preflight.assert_not_called()
        delegate.device.render.assert_called_once()


if __name__=='__main__':unittest.main()
