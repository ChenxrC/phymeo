"""Opaque resident filtering contracts at the Python/native boundary, without a GPU."""
import ctypes as ct
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from phymeo_rendering.assets import TextureChannel
from phymeo_rendering.backends import BackendUnavailableError, UnsupportedRequestError
from phymeo_rendering.backends._native_device import NativeDevice
from phymeo_rendering.backends._native_filtering import FilteredConfig, FilteringInfo
from phymeo_rendering.backends._native_resident import ResidentDevice
from phymeo_rendering.backends._native_texture import TextureUpload
from phymeo_rendering.backends.native import NativeBackend
from test_native_resident import Recorder
from test_native_texture import fixture


def mapped_scene():
    scene, mesh, data = fixture()
    paint, plain = scene.materials
    paint = replace(paint, normal_map=paint.base_color_map,
                    roughness_map=TextureChannel(paint.base_color_map, 'g'))
    return replace(scene, materials=(paint, plain)), mesh, data


class OpaqueFilteringTests(unittest.TestCase):
    def open_scene(self, scene, mesh, data, device, **options):
        with patch('phymeo_rendering.backends.native.require_library'), \
             patch('phymeo_rendering.mesh_data.load_mesh', return_value=mesh), \
             patch('phymeo_rendering.texture_data.load_texture', return_value=data), \
             patch('phymeo_rendering.backends.native.ResidentDevice', return_value=device):
            return NativeBackend(resident=True, **options).open_scene(scene)

    def test_public_opaque_upload_binds_color_and_normal_as_semantic_abi1(self):
        device = Recorder()
        device._handle, device._uploaded, device._has_captured = 1, False, False
        device.upload = lambda *args: setattr(device, '_uploaded', True)
        device._filtering_getter = self.getter(1, True)
        device._filtering_setter = Mock(return_value=0)
        owner = self.open_scene(*mapped_scene(), device, texture_filtering='footprint',
                                texture_max_anisotropy=4)
        try:
            diagnostics = owner.diagnostics()
            calls = device._filtering_setter.call_args_list
            self.assertEqual(len(calls), 2)
            for kind, (key, semantic) in enumerate((
                ('texture_assets', 'linear_color_roughness4'),
                ('normal_maps', 'normal_mean_second_moment'),
            )):
                handle, config, records, mips, rgba, size, uv, vertices, slots, count = calls[kind].args
                cfg = ct.cast(config, ct.POINTER(FilteredConfig)).contents
                self.assertEqual((handle, cfg.abi_version, cfg.kind, cfg.reserved), (1, 1, kind, 0))
                self.assertEqual((cfg.max_anisotropy, cfg.mip_count, records[0].mip_count), (4, 2, 2))
                self.assertEqual((vertices, count, tuple(slots)), (3, 3, (0, 0, 2**32 - 1)))
                self.assertEqual(size, ct.sizeof(rgba))
                self.assertEqual(diagnostics[key]['semantic'], semantic)
                self.assertEqual(diagnostics[key]['atlas_bytes'], size)
                self.assertIsNone(diagnostics[key]['field_samples'])
                tail = 4 * (mips[1].y * cfg.array_width + mips[1].x)
                self.assertAlmostEqual(rgba[tail + 3], 1. if kind else .5)
        finally:
            owner.close()

    @staticmethod
    def getter(version, supported):
        def query(handle, target):
            info = ct.cast(target, ct.POINTER(FilteringInfo)).contents
            info.filtering_abi_version, info.supported = version, int(supported)
            return 0
        return query

    def test_missing_marker_and_field_abis_fail_before_upload_and_close(self):
        for version, supported in ((1, False), (2, True), (3, True)):
            with self.subTest(version=version):
                device = Recorder()
                device._handle, device._uploaded, device._has_captured = 1, True, False
                device._lib = SimpleNamespace(pr_resident_filtering_field_samples=Mock(return_value=16))
                device._filtering_getter = self.getter(version, supported)
                device._filtering_setter = Mock()
                device.set_textures = Mock()
                with self.assertRaisesRegex(BackendUnavailableError, 'shader'):
                    self.open_scene(*mapped_scene(), device, texture_filtering='footprint')
                device._filtering_setter.assert_not_called()
                device.set_textures.assert_not_called()
                self.assertTrue(device.closed)

    def test_default_and_explicit_legacy_keep_rgba8_without_filtering_exports(self):
        for options in ({}, {'texture_filtering': 'legacy'}):
            with self.subTest(options=options):
                device = Recorder()
                device.set_textures = Mock()
                owner = self.open_scene(*fixture(), device, **options)
                try:
                    upload, = device.set_textures.call_args.args
                    self.assertIsInstance(upload, TextureUpload)
                    self.assertEqual(ct.sizeof(upload.rgba), 16)
                    self.assertNotIn('filtering_abi_version', owner.diagnostics()['texture_assets'])
                finally:
                    owner.close()

    def test_opaque_variant_names_and_dielectric_separation(self):
        scene = mapped_scene()[0]
        ray = dict(shadow_mode='ray_query')
        rough = dict(**ray, reflection_mode='rough_specular')
        cases = (
            (dict(msaa_samples=4), 'resident_normal_footprint'),
            (dict(linear_output=True), 'resident_normal_footprint_linear'),
            (dict(**rough, msaa_samples=4, area_light_grid=8, secondary_area_light_grid=2),
             'resident_rayquery_normal_footprint_reflection_area8_secondary2'),
            (dict(**rough, indirect_mode='diffuse_bounce', progressive=True, spatial_filter='guided'),
             'resident_rayquery_normal_footprint_reflection_indirect_progressive'),
            (dict(**ray, linear_output=True, dielectric_mode='smooth'),
             'resident_rayquery_normal_dielectric_footprint_field_stratified_full_pano'),
        )
        with patch.object(NativeDevice, '__init__', return_value=None):
            for options, name in cases:
                with self.subTest(variant=name):
                    backend = NativeBackend(resident=True, texture_filtering='footprint', **options)
                    device = backend._scene_device(scene)
                    self.assertEqual(device._shader_filename('frag'), name + '.frag.spv')
                    self.assertNotIn('footprint', device._shader_filename('vert'))
                    if options.get('progressive'):
                        self.assertEqual(device._spatial_guide_filename(),
                                         'resident_rayquery_normal_footprint.frag.spv')
            legacy = NativeBackend(resident=True)._scene_device(scene)
            self.assertEqual(legacy._shader_filename('frag'), 'resident_normal.frag.spv')
        with self.assertRaisesRegex(UnsupportedRequestError, 'dielectric'):
            ResidentDevice(footprint=True, field_filtering=True)

    def test_shader_and_native_loader_agree_on_both_named_markers(self):
        # Source contract only. Runtime GPU coverage uses compiled shader bundles.
        root = Path(__file__).resolve().parents[1] / 'src/phymeo_rendering/backends'
        native = (root / '_native/renderer.cpp').read_text(encoding='utf-8')
        for shader, spec_id, marker in (
            ('resident_raster_footprint.glsl', 119, 'PR_RASTER_FOOTPRINT_ABI'),
            ('resident_texture_filtering.glsl', 89, 'PR_TEXTURE_FOOTPRINT_ABI'),
        ):
            source = (root / '_shaders' / shader).read_text(encoding='utf-8')
            self.assertRegex(source, rf'constant_id\s*=\s*{spec_id}\)\s+const uint {marker}\s*=\s*1u')
            self.assertRegex(native, rf'named_shader_marker\(frag,\s*frag_bytes,\s*{spec_id},\s*"{marker}"')


if __name__ == '__main__':
    unittest.main()
