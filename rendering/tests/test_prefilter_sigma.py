"""Opaque periodic prefiltering, checked independently from the mip implementation."""
import hashlib
import math
import struct
import unittest
from unittest.mock import patch

from phymeo_rendering import texture_filtering as filtering
from phymeo_rendering.backends import UnsupportedRequestError
from phymeo_rendering.backends._native_filtering import filtered_upload
from phymeo_rendering.texture_data import TextureData
from test_native_filtering import source


def image(w, h, pixels):
    raw = bytes(pixels)
    return TextureData(w, h, raw, hashlib.sha256(raw).hexdigest())


def texels(level):
    return list(struct.iter_unpack('<4f', level.rgba32f))


def average(level):
    return tuple(math.fsum(channel) / (level.width * level.height)
                 for channel in zip(*texels(level)))


def oracle(level, sigma):
    """Direct 2-D wrapped convolution of decoded moments, including repeated visits."""
    src = texels(level)
    radius = math.ceil(3 * sigma)
    cells = range(-radius, radius + 1)
    taps = [(dx, dy, math.exp(-(dx * dx + dy * dy) / (2 * sigma ** 2)))
            for dx in cells for dy in cells]
    total = math.fsum(w for _, _, w in taps)
    for y in range(level.height):
        for x in range(level.width):
            yield tuple(math.fsum(
                src[((y + dy) % level.height) * level.width + (x + dx) % level.width][c] * w
                for dx, dy, w in taps) / total for c in range(4))


class PeriodicPrefilterTests(unittest.TestCase):
    def test_default_exactly_preserves_opaque_and_field_atlas(self):
        for kwargs in ({}, {'normals': True}, {'field_samples': 4},
                       {'field_samples': 4, 'field_sampling': 'stratified', 'normals': True}):
            with self.subTest(options=kwargs):
                original = filtered_upload(source(True), **kwargs)
                disabled = filtered_upload(source(True), prefilter_sigma=0, **kwargs)
                self.assertEqual(bytes(original.rgba), bytes(disabled.rgba))
                self.assertEqual(original.diagnostics['prefilter_sigma'], 0.)

    def test_wrapped_oracle_and_moment_conservation_across_mips(self):
        for w, h, sigma in ((1, 1, 4.), (1, 5, 4.), (6, 1, .8), (7, 5, .65), (8, 4, 1.2)):
            src = image(w, h, [(37 * i + 13) % 256 for i in range(w * h * 3)])
            for builder, args in ((filtering.color_mips, (src, src)), (filtering.normal_mips, (src,))):
                original = builder(*args).levels[0]
                expected = tuple(oracle(original, sigma))
                for np in (None, filtering._numpy()):
                    with self.subTest(size=(w, h), mode=builder.__name__, numpy=np is not None):
                        with patch.object(filtering, '_numpy', return_value=np):
                            chain = builder(*args, prefilter_sigma=sigma)
                        for actual, target in zip(texels(chain.levels[0]), expected, strict=True):
                            for value, ref in zip(actual, target, strict=True):
                                self.assertAlmostEqual(value, ref, delta=1.e-7)
                        for level in chain.levels:
                            for value, ref in zip(average(level), average(original), strict=True):
                                self.assertAlmostEqual(value, ref, delta=1.e-7)

    def test_high_frequency_moments_survive_with_the_expected_mean(self):
        alternating = image(8, 1, (0, 0, 0, 255, 255, 255) * 4)
        chain = filtering.color_mips(alternating, alternating, prefilter_sigma=1.5)
        for rgb_r4 in texels(chain.levels[0]):
            for v in rgb_r4:
                self.assertAlmostEqual(v, .5, delta=.002)
        normals = filtering.normal_mips(alternating, prefilter_sigma=1.5)
        for x, y, z, second in texels(normals.levels[0]):
            self.assertLess(math.hypot(x, y, z), .005)
            self.assertEqual(second, 1.)

    def test_upload_keeps_abi_uv_and_guard_pixels_and_reports_sigma(self):
        for normals in (False, True):
            raw = source(True)
            upload = filtered_upload(raw, normals=normals, prefilter_sigma=.9)
            self.assertEqual(upload.config.abi_version, 1)
            self.assertEqual(upload.diagnostics['prefilter_sigma'], .9)
            self.assertIs(upload.uv, raw.uv)
            self.assertIs(upload.slots, raw.slots)
            self.assertNotEqual(bytes(upload.rgba), bytes(filtered_upload(raw, normals=normals).rgba))
            row = upload.mips[0]
            at = 4 * (row.y * upload.config.array_width + row.x)
            end = at + row.width * 4
            self.assertEqual(upload.rgba[at - 4:at], upload.rgba[end - 4:end])
            self.assertEqual(upload.rgba[end:end + 4], upload.rgba[at:at + 4])

    def test_invalid_or_incompatible_prefilters_rejected(self):
        sample = image(1, 1, [1, 2, 3])
        for sigma in (None, True, -1.e-9, 4.01, '1', math.inf, math.nan):
            with self.assertRaisesRegex(ValueError, 'prefilter_sigma'):
                filtering.color_mips(sample, prefilter_sigma=sigma)
            with self.assertRaisesRegex(ValueError, 'prefilter_sigma'):
                filtering.normal_mips(sample, prefilter_sigma=sigma)
            with self.assertRaisesRegex(UnsupportedRequestError, 'prefilter_sigma'):
                filtered_upload(source(), prefilter_sigma=sigma)
        for mode in ('gauss', 'stratified'):
            with self.assertRaisesRegex(UnsupportedRequestError, 'opaque ABI1'):
                filtered_upload(source(), prefilter_sigma=.2, field_samples=16, field_sampling=mode)
        # Very small but positive widths must behave like a single central tap.
        self.assertEqual(filtering.normal_mips(sample, prefilter_sigma=5.e-324),
                         filtering.normal_mips(sample))
