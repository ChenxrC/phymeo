"""Host contracts for distinct FP32 semantic-map ABI and default compatibility."""
import ctypes as ct
import hashlib
import struct
import unittest
from types import SimpleNamespace

from phymeo_rendering.backends import BackendUnavailableError, UnsupportedRequestError
from phymeo_rendering.backends._native_filtering import (
    FilteredConfig, FilteredTexture, FilteredMip, FilteringInfo, filtered_upload,
    validate_filtering, set_filtered_maps,
)
from phymeo_rendering.backends._native_texture import ResidentTexture, ResidentUV, TextureUpload
from phymeo_rendering.backends.native import NativeBackend


def source(rough=False):
    records = (ResidentTexture * 1)(ResidentTexture(3, 1, 0, int(rough)))
    rgba = (ct.c_uint8 * 12)(0, 0, 0, 1 if rough else 255, 255, 255, 255, 255, 128, 128, 128, 128 if rough else 255)
    return TextureUpload(records, rgba, (ResidentUV * 3)(ResidentUV(0, 0), ResidentUV(2, 0), ResidentUV(0, 1)),
                         (ct.c_uint32 * 1)(0), dict(source='synthetic'), rough)


class FilteringHostTests(unittest.TestCase):
    def test_extreme_eigenvector_and_normal_derivatives_are_scale_invariant(self):
        import math
        from phymeo_rendering.ray_differentials import footprint_axes,_normalized_derivative
        axes=footprint_axes((1e-30,1),(0,4),1,1)
        self.assertTrue(all(math.isfinite(v) for v in axes['axis_uv']))
        self.assertAlmostEqual(axes['major'],math.sqrt(17))
        self.assertAlmostEqual(axes['axis_uv'][1],math.sqrt(17))
        for scale in (1e-25,1.,1e25):
            n,d=_normalized_derivative((0,0,scale),(scale,0,0))
            for actual,expected in zip((*n,*d),(0,0,1,1,0,0),strict=True):
                self.assertAlmostEqual(actual,expected,delta=2e-15)

    def test_functional_checker_fixture_really_reaches_one_texel_tail(self):
        # Project a .5px C4 stratum to z=-2 at fx=8, UV512 over world20,
        # then to a 2x2 checker. Both singular axes are 6.4 source texels.
        from phymeo_rendering.ray_differentials import camera_differential,intersect_plane,project_uv,footprint_axes
        ray=camera_differential((0,0,0),0,0,8,8,camera_samples=4)
        _,_,dx,dy=intersect_plane(ray,(0,0,-2),(0,0,1))
        ux,uy=project_uv(dx,dy,(20,0,0),(0,-20,0),(512,0),(0,512))
        value=footprint_axes(ux,uy,2,2)
        self.assertAlmostEqual(value['major'],6.4)
        self.assertAlmostEqual(value['minor'],6.4)
        self.assertGreater(value['lod'],1) # 2x2 chain ends at logical level1.

    def test_binary_structures_are_separate_from_original_opaque_abi(self):
        self.assertEqual(tuple(map(ct.sizeof, (FilteredConfig, FilteredTexture, FilteredMip, FilteringInfo))), (32, 16, 16, 64))
        self.assertEqual(ct.sizeof(ResidentTexture), 16)
        self.assertEqual([n for n, _ in FilteredMip._fields_], ['x', 'y', 'width', 'height'])

    def test_pack_keeps_uv_slots_and_rgba32f_semantics(self):
        old = source(True)
        packed = filtered_upload(old, max_anisotropy=4)
        self.assertEqual((packed.config.abi_version, packed.config.kind, packed.config.texture_count, packed.config.mip_count), (1, 0, 1, 2))
        self.assertEqual(packed.config.max_anisotropy, 4)
        self.assertIs(packed.uv, old.uv)
        self.assertIs(packed.slots, old.slots)
        self.assertEqual((packed.records[0].width, packed.records[0].height, packed.records[0].first_mip, packed.records[0].mip_count), (3, 1, 0, 2))
        self.assertEqual(packed.diagnostics['atlas_sha256'], hashlib.sha256(bytes(packed.rgba)).hexdigest())
        x, y = packed.mips[0].x, packed.mips[0].y
        at = (y * packed.config.array_width + x) * 4
        self.assertAlmostEqual(packed.rgba[at + 3], (1 / 255) ** 4, delta=1e-17)
        # Second texel is true unit radiance; fourth channel is NOT colour alpha.
        self.assertEqual(tuple(packed.rgba[at + 4:at + 8]), (1, 1, 1, 1))

    def test_legacy_default_requires_no_new_mode_and_unsupported_scope_is_explicit(self):
        backend = NativeBackend()
        self.assertEqual(backend.texture_filtering, 'legacy')
        self.assertEqual(backend.texture_max_anisotropy, 8)
        with self.assertRaisesRegex(UnsupportedRequestError, 'smooth'):
            NativeBackend(texture_filtering='footprint')
        for invalid in (True, 0, 3, 32, 8.):
            with self.assertRaises(UnsupportedRequestError):
                validate_filtering('footprint', invalid)

    def test_missing_optional_export_or_marker_is_rejected_before_upload(self):
        device = SimpleNamespace(_handle=1, _uploaded=True, _has_captured=False)
        with self.assertRaisesRegex(BackendUnavailableError, 'export'):
            set_filtered_maps(device, filtered_upload(source()))
        device._filtering_setter = lambda *args: self.fail('must not call setter')
        with self.assertRaisesRegex(BackendUnavailableError, 'shader'):
            set_filtered_maps(device, filtered_upload(source()))

    def test_normal_maps_have_separate_kind_and_no_srgb_transfer(self):
        packed = filtered_upload(source(), normals=True)
        self.assertEqual(packed.config.kind, 1)
        self.assertEqual(packed.diagnostics['semantic'], 'normal_mean_second_moment')
        self.assertIn('RGBA32F', packed.diagnostics['image_encoding'])
        self.assertEqual(packed.diagnostics['logical_mip_levels'], [2])


if __name__ == '__main__':
    unittest.main()
