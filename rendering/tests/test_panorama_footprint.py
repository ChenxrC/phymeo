"""Source-HDR mip resources: exact rational bilinear-area CPU oracles."""
from dataclasses import replace
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from phymeo_rendering.environment import RadianceEnvironment, load_environment
from phymeo_rendering.panorama_footprint import (
    PanoramaEnvironmentData, panorama_environment_mips,
)


def write_hdr(root, pixels, *, strength=1., yaw=0.):
    """Authored raw RGBE fixture, then use its actual public decoded FP32 input."""
    pixels = np.asarray(pixels, dtype=np.float32)
    maximum = pixels.max(axis=-1)
    _, exponents = np.frexp(maximum)
    mantissa = np.floor(np.ldexp(pixels, 8 - exponents[..., None])).astype(np.uint8)
    exponent_byte = np.where(maximum == 0, 0, exponents + 128).astype(np.uint8)
    rgbe = np.concatenate((mantissa, exponent_byte[..., None]), axis=-1)
    height, width = pixels.shape[:2]
    path = Path(root) / 'authored.hdr'
    path.write_bytes(f'#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {height} +X {width}\n'.encode() + rgbe.tobytes())
    return RadianceEnvironment(str(path), hashlib.sha256(path.read_bytes()).hexdigest(),
                               strength=strength, yaw_degrees=yaw)


def levels(data):
    start = 0
    values = []
    for width, height in data.diagnostics['level_sizes']:
        end = start + width * height * 16
        values.append(np.frombuffer(data.rgba_f32le[start:end], dtype='<f4').reshape(height, width, 4))
        start = end
    if start != len(data.rgba_f32le):
        raise AssertionError('test fixture did not consume the complete resource')
    return values


def rational_field_at(pixels, u, v, channel):
    """Independent piecewise bilinear interpolation, using exact fractions."""
    height, width = pixels.shape[:2]
    x = u * width - Fraction(1, 2)
    y = min(max(v * height - Fraction(1, 2), 0), height - 1)
    ix = math.floor(x)
    iy = math.floor(y)
    tx, ty = x - ix, y - iy
    def value(xx, yy):
        return Fraction(float(pixels[min(yy, height - 1), xx % width, channel]))
    a = (1 - tx) * value(ix, iy) + tx * value(ix + 1, iy)
    b = (1 - tx) * value(ix, iy + 1) + tx * value(ix + 1, iy + 1)
    return (1 - ty) * a + ty * b


def rational_uv_box(pixels, x, y, width, height, channel):
    """Split at source-center knots. Bilinear patches integrate at their center.

    No tent antiderivative or production weights are used. All arithmetic and
    areas are exact until the final binary64/FP32 conversion in the assertion.
    """
    source_h, source_w = pixels.shape[:2]
    u0, u1 = Fraction(x, width), Fraction(x + 1, width)
    v0, v1 = Fraction(y, height), Fraction(y + 1, height)
    us = [u0] + [Fraction(2 * i + 1, 2 * source_w) for i in range(source_w)
                 if u0 < Fraction(2 * i + 1, 2 * source_w) < u1] + [u1]
    vs = [v0] + [Fraction(2 * i + 1, 2 * source_h) for i in range(source_h)
                 if v0 < Fraction(2 * i + 1, 2 * source_h) < v1] + [v1]
    integral = Fraction()
    for a, b in zip(us, us[1:]):
        for c, d in zip(vs, vs[1:]):
            integral += (b - a) * (d - c) * rational_field_at(pixels, (a + b) / 2, (c + d) / 2, channel)
    return integral / ((u1 - u0) * (v1 - v0))


class PanoramaFootprintTests(unittest.TestCase):
    def test_mip0_preserves_public_decoded_rgb_bits_and_alpha_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            pixels = np.arange(4 * 8 * 3, dtype=np.float32).reshape(4, 8, 3) / 8
            env = write_hdr(tmp, pixels)
            source = load_environment(env)
            data = panorama_environment_mips(env)
            base = levels(data)[0]
            self.assertEqual(base[..., :3].tobytes(), source.astype('<f4').tobytes())
            self.assertTrue(np.all(base[..., 3] == 1))
            self.assertEqual(data.diagnostics['source_rgb_sha256'], hashlib.sha256(source.tobytes()).hexdigest())
            self.assertEqual(data.diagnostics['mip0_sha256'], hashlib.sha256(base.tobytes()).hexdigest())
            self.assertEqual(data.diagnostics['rgba_sha256'], hashlib.sha256(data.rgba_f32le).hexdigest())

    def test_strength_is_applied_once_and_yaw_is_metadata_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = write_hdr(tmp, np.full((2, 4, 3), (4., 2., 1.)), strength=.25, yaw=25.)
            a = panorama_environment_mips(env)
            b = panorama_environment_mips(replace(env, yaw_degrees=-335.))
            self.assertEqual(a.rgba_f32le, b.rgba_f32le)
            self.assertEqual(a.yaw_degrees, 25.)
            self.assertFalse(a.diagnostics['yaw_baked'])
            self.assertTrue(a.diagnostics['strength_applied_once'])
            for level in levels(a):
                np.testing.assert_array_equal(level[..., :3], np.broadcast_to((1., .5, .25), level[..., :3].shape))
            zero = panorama_environment_mips(replace(env, strength=0.))
            self.assertTrue(all(np.all(level[..., :3] == 0) for level in levels(zero)))

    def test_periodic_u_seam_has_independent_hand_computed_contribution(self):
        with tempfile.TemporaryDirectory() as tmp:
            pixels = np.zeros((2, 4, 3), dtype=np.float32)
            pixels[:, -1, 0] = 16.
            data = panorama_environment_mips(write_hdr(tmp, pixels))
            # The first half-domain box weights source columns 3,0,1,2 by
            # 1/16,7/16,7/16,1/16. A raw 2x2 mean would incorrectly yield 0.
            self.assertEqual(float(levels(data)[1][0, 0, 0]), 1.)
            self.assertEqual(float(levels(data)[-1][0, 0, 0]), 4.)

    def test_v_clamps_instead_of_wrapping_and_poles_keep_uv_measure(self):
        with tempfile.TemporaryDirectory() as tmp:
            pixels = np.zeros((4, 8, 3), dtype=np.float32)
            pixels[0, :, 0] = 16.
            data = panorama_environment_mips(write_hdr(tmp, pixels))
            first = levels(data)[1]
            # The top box has 1/2 of row0, 7/16 of row1, 1/16 of row2.
            self.assertTrue(np.all(first[0, :, 0] == 8.))
            self.assertTrue(np.all(first[1, :, 0] == 0.))
            self.assertEqual(float(levels(data)[-1][0, 0, 0]), 4.)
            self.assertIn('not a spherical average', data.diagnostics['limitations'])

    def test_all_npot_levels_match_exact_fraction_bilinear_area_oracle(self):
        with tempfile.TemporaryDirectory() as tmp:
            y, x = np.indices((5, 10))
            pixels = np.stack(((x * x + 3 * y) / 4, (x + 2 * y) / 2, (3 * x + y * y) / 4), axis=-1)
            env = write_hdr(tmp, pixels)
            source = load_environment(env)
            data = panorama_environment_mips(env)
            self.assertEqual(data.diagnostics['level_sizes'], [[10, 5], [5, 2], [2, 1], [1, 1]])
            for level in levels(data)[1:]:
                height, width = level.shape[:2]
                for y in range(height):
                    for x in range(width):
                        for channel in range(3):
                            expected = np.float32(float(rational_uv_box(source, x, y, width, height, channel)))
                            self.assertEqual(level[y, x, channel], expected)
                self.assertTrue(np.all(level[..., 3] == 1.))

    def test_coarsest_npot_is_original_uv_mean_and_midlevel_is_not_raw_box(self):
        with tempfile.TemporaryDirectory() as tmp:
            y, x = np.indices((3, 6))
            pixels = np.stack((x * x + y, x + 4 * y, (x + y) % 3), axis=-1).astype(np.float32)
            env = write_hdr(tmp, pixels)
            source = load_environment(env)
            data = panorama_environment_mips(env)
            middle = levels(data)[1][..., :3]
            # A later level must integrate original mip0, not the already
            # reconstructed (and rounded) previous level's field.
            final = levels(data)[-1][0, 0, :3]
            expected = np.array([float(rational_uv_box(source, 0, 0, 1, 1, c)) for c in range(3)], dtype=np.float32)
            np.testing.assert_array_equal(final, expected)
            # Preserve a separate anchor whose intermediate box differs from
            # a raw sample group; the full-domain means can happen to agree.
            self.assertNotEqual(float(middle[0, 0, 0]), float(source[:, :2, 0].mean()))

    def test_local_hdr_sums_do_not_lose_dim_regions_to_large_prefix_cancellation(self):
        with tempfile.TemporaryDirectory() as tmp:
            pixels = np.full((8, 16, 3), np.float32(2. ** -70))
            pixels[:, :4] = 100.
            env = write_hdr(tmp, pixels)
            data = panorama_environment_mips(env)
            self.assertEqual(float(levels(data)[1][0, 5, 0]), 2. ** -70)

    def test_resource_layout_and_metadata_are_json_serializable(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = write_hdr(tmp, np.ones((3, 6, 3), dtype=np.float32))
            data = panorama_environment_mips(env)
            self.assertEqual(data.mip_levels, 3)
            self.assertEqual(len(data.rgba_f32le), (6 * 3 + 3 * 1 + 1) * 16)
            self.assertEqual(json.loads(data.provenance), data.diagnostics)
            self.assertEqual(data.diagnostics['source_rgb_bytes'], 6 * 3 * 12)

    def test_invalid_resource_contract_is_rejected_without_resize_or_clamp(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = panorama_environment_mips(write_hdr(tmp, np.ones((2, 4, 3), dtype=np.float32)))
            bad_values = [dict(width=True), dict(height=3), dict(mip_levels=True), dict(mip_levels=1),
                          dict(rgba_f32le=b''), dict(yaw_degrees=float('nan')), dict(yaw_degrees=True),
                          dict(provenance='[]'), dict(provenance='not json')]
            for changes in bad_values:
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    replace(data, **changes)
            for channel, value in ((0, np.nan), (0, -1.), (1, 101.), (3, 0.)):
                values = np.frombuffer(data.rgba_f32le, dtype='<f4').copy()
                values[channel] = value
                with self.subTest(value=value), self.assertRaises(ValueError):
                    replace(data, rgba_f32le=values.tobytes())

    def test_bad_public_input_and_out_of_profile_decoded_data_reject(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = write_hdr(tmp, np.ones((2, 4, 3), dtype=np.float32))
            with self.assertRaises(TypeError):
                panorama_environment_mips(object())
            with self.assertRaises(ValueError):
                panorama_environment_mips(replace(env, sha256='0' * 64))
            invalid = [np.ones((2, 4, 3), dtype=np.float64), np.ones((2, 5, 3), dtype=np.float32),
                       np.ones((2, 4, 4), dtype=np.float32), np.full((2, 4, 3), np.nan, dtype=np.float32),
                       np.full((2, 4, 3), -1., dtype=np.float32), np.full((2, 4, 3), 101., dtype=np.float32)]
            for values in invalid:
                with self.subTest(shape=values.shape, dtype=values.dtype), patch(
                        'phymeo_rendering.panorama_footprint.load_environment', return_value=values):
                    with self.assertRaises(ValueError):
                        panorama_environment_mips(env)


if __name__ == '__main__':
    unittest.main()
