"""Pre-device support/ABI gates for the explicit rough dielectric mode."""
from dataclasses import replace
import ctypes as ct
import struct
import unittest
from types import SimpleNamespace

from phymeo_rendering.assets import DielectricMaterial,Mesh
from phymeo_rendering.scene import VisualScene,Instance
from phymeo_rendering.backends import UnsupportedRequestError
from phymeo_rendering.backends.native import NativeBackend
from phymeo_rendering.backends._native_dielectric import validate_scene_declaration
from phymeo_rendering.backends._native_dielectric_guides import guide_frame
from phymeo_rendering.backends._native_microfacet import MicrofacetInfo


def scene(*materials):
    return VisualScene('rough-domain',(Mesh('shape','missing.gltf'),),materials,
                       tuple(Instance(i+1,'shape',m.id,str(i)) for i,m in enumerate(materials)))


class NativeMicrofacetHost(unittest.TestCase):
    def test_r0_domain_remains_old_domain_and_new_mode_is_explicit(self):
        glass=DielectricMaterial('glass',(1,1,1),0,roughness=0,ior=100.)
        validate_scene_declaration(scene(glass),'smooth')
        validate_scene_declaration(scene(glass),'ggx')
        validate_scene_declaration(scene(replace(glass,roughness=.1,ior=1.5)),'ggx')
        with self.assertRaises(UnsupportedRequestError):
            validate_scene_declaration(scene(replace(glass,roughness=.1,ior=1.5)),'smooth')
        NativeBackend(resident=True,shadow_mode='ray_query',linear_output=True,dielectric_mode='ggx')

    def test_near_matched_or_unrepresentable_rough_request_rejected_pre_io(self):
        for ni,nt in ((1.,1.00000001),(1.42500001,1.5),(1.04500002,ct.c_float(1.1).value)):
            m=DielectricMaterial('glass',(1,1,1),0,roughness=.1,ior=nt,exterior_ior=ni)
            with self.assertRaisesRegex(UnsupportedRequestError,'contrast'):
                validate_scene_declaration(scene(m),'ggx')

    def test_declared_matched_pair_cannot_hide_near_matched_actual_air(self):
        m=DielectricMaterial('near-air',(1,1,1),0,roughness=.1,ior=1.000005,exterior_ior=1.000005)
        with self.assertRaisesRegex(UnsupportedRequestError,'surrounding'):
            validate_scene_declaration(scene(m),'ggx')

    def test_independent_glass_objects_not_rejected_as_fictitious_nested_pair(self):
        first=DielectricMaterial('a',(1,1,1),0,roughness=.1,ior=1.5)
        second=DielectricMaterial('b',(1,1,1),0,roughness=.2,ior=1.51)
        self.assertEqual(len(validate_scene_declaration(scene(first,second),'ggx')),2)
        # A legal exterior match makes the near-contrast nested pair relevant.
        inner=replace(second,exterior_ior=1.5)
        with self.assertRaisesRegex(UnsupportedRequestError,'contrast'):
            validate_scene_declaration(scene(first,inner),'ggx')

    def test_thin_transmission_and_tint_do_not_gain_silent_rough_approximations(self):
        material=DielectricMaterial('glass',(1,1,1),0,roughness=.1)
        for m in (replace(material,thin_walled=True),replace(material,transmission=.5),replace(material,base_color=(.8,1,1))):
            with self.assertRaises(UnsupportedRequestError):validate_scene_declaration(scene(m),'ggx')

    def test_rough_footprint_is_explicitly_declared_and_adaptive_remains_pending(self):
        base=dict(resident=True,shadow_mode='ray_query',linear_output=True,dielectric_mode='ggx')
        configured=NativeBackend(**base,texture_filtering='footprint')
        self.assertEqual(configured.texture_field_sampling,'stratified')
        with self.assertRaisesRegex(UnsupportedRequestError,'stratified'):
            NativeBackend(**base,texture_filtering='footprint',texture_field_sampling='gauss')
        with self.assertRaisesRegex(UnsupportedRequestError,'adaptive'):
            NativeBackend(**base,dielectric_adaptive=True)

    def test_smooth_normals_flag_admits_mixed_ggx_scene_before_native_io(self):
        from unittest.mock import patch
        glass=DielectricMaterial('glass',(1,1,1),0,roughness=.15)
        backend=NativeBackend(resident=True,shadow_mode='ray_query',linear_output=True,dielectric_mode='ggx',dielectric_smooth_normals=True)
        with patch('phymeo_rendering.backends.native.require_library',side_effect=RuntimeError('native IO reached')) as guard:
            with self.assertRaisesRegex(RuntimeError,'native IO reached'):backend.open_scene(scene(glass))
            guard.assert_called_once()

    def test_guide64_metadata_is_explicit_and_keeps_null_outside_absorption(self):
        fields=(.375,.15,.075,.75,0,0,.75,1.5,0,0,0,0,.25,0,0,0)
        raw=struct.pack('<16f',*fields)
        frame=guide_frame(raw,width=1,height=1,batches=2,camera_samples=4,fresnel_samples=8,accumulated=True,guides_abi_version=2)
        self.assertEqual(frame['format'],'DIELECTRIC_GUIDES64F32_LE')
        self.assertEqual((frame['guides_abi_version'],frame['record_stride'],frame['row_stride'],frame['null_offset']),(2,64,64,48))
        self.assertEqual(frame['rough_events_offset'],48)
        values=struct.unpack('<16f',frame['data'])
        self.assertEqual(values[3]+sum(values[8:12])+values[12],1)
        self.assertEqual(values[11],0)
        with self.assertRaises(ValueError):
            guide_frame(raw,width=1,height=1,batches=2,camera_samples=4,fresnel_samples=8,accumulated=True)
        self.assertEqual(ct.sizeof(MicrofacetInfo),32)


if __name__=='__main__':unittest.main()
