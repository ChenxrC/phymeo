"""Exercise both mip builders against identical sources, including fractional cells."""
import hashlib
import struct
import unittest
from unittest.mock import patch

from phymeo_rendering import texture_filtering as filtering
from phymeo_rendering.texture_data import TextureData


def image(width, height, seed):
    raw = bytes((seed + pixel * 37 + pixel // 3 * 13) % 256 for pixel in range(width * height * 3))
    return TextureData(width, height, raw, hashlib.sha256(raw).hexdigest())


class RasterMipTests(unittest.TestCase):
    def test_optional_numpy_matches_reference_including_npot_and_wrapped_edges(self):
        np = filtering._numpy()
        if np is None:
            self.skipTest("NumPy acceleration unavailable")
        sources = [(image(w, h, 97), image(w, h, 31))
                   for w, h in ((32, 16), (29, 19), (10, 5), (1, 17), (14, 1), (1, 1))]

        def generate():
            colors = [filtering.color_mips(rgb, rough, channel='b') for rgb, rough in sources]
            normals = [filtering.normal_mips(rgb) for rgb, _ in sources]
            return filtering.mip_atlas(colors), filtering.mip_atlas(normals)

        with patch.object(filtering, '_numpy', return_value=None):
            expected = generate()
        for fast, reference in zip(generate(), expected, strict=True):
            with self.subTest(semantic=reference.semantic):
                self.assertEqual(fast.rectangles, reference.rectangles)
                self.assertEqual(fast.semantic, reference.semantic)
                np.testing.assert_allclose(np.frombuffer(fast.rgba32f, '<f4'),
                                           np.frombuffer(reference.rgba32f, '<f4'),
                                           rtol=1.2e-7, atol=1e-15)

    def test_legacy_and_accelerated_moments_do_not_normalize_coarse_normals(self):
        opposed = TextureData(2, 1, bytes((255, 128, 128, 0, 127, 127)), '0' * 64)
        for implementation in (None, filtering._numpy()):
            with patch.object(filtering, '_numpy', return_value=implementation):
                chain = filtering.normal_mips(opposed)
                self.assertEqual(struct.unpack('<4f', chain.levels[-1].rgba32f), (0, 0, 0, 1))
                rough = filtering.color_mips(None, opposed, channel='r')
                self.assertEqual(struct.unpack('<4f', rough.levels[-1].rgba32f), (1, 1, 1, .5))
                with self.assertRaisesRegex(ValueError, 'nonfinite'):
                    filtering.MipLevel(1, 1, struct.pack('<4f', 1, 1, float('nan'), 1))

    def test_raster_budget_is_opt_in_and_does_not_extend_field_limits(self):
        texture = image(1, 1, 17)
        colors = filtering.color_mips(texture)
        field = filtering.field_color_mips(texture)
        budget = 256 * 1024 * 1024
        self.assertEqual(filtering.mip_atlas((colors,), max_bytes=budget).layers, 1)
        with self.assertRaisesRegex(ValueError, '128 MiB'):
            filtering.mip_atlas((field,), max_bytes=budget)
        with self.assertRaisesRegex(ValueError, '256 MiB'):
            filtering.mip_atlas((colors,), max_bytes=budget + 1)
