"""Independent area-integral and semantic-oracle tests for explicit mip data."""
from array import array
from fractions import Fraction
import hashlib
import math
import struct
import unittest

from phymeo_rendering.texture_data import TextureData
from phymeo_rendering.texture_filtering import color_mips, normal_mips, mip_atlas


def image(w, h, pixels):
    raw = bytes(pixels)
    return TextureData(w, h, raw, hashlib.sha256(raw).hexdigest())


def floats(raw):
    return struct.unpack('<' + 'f' * (len(raw) // 4), raw)


class SemanticMipTests(unittest.TestCase):
    def test_black_white_averages_radiance_not_srgb_code_values(self):
        chain = color_mips(image(2, 1, (0, 0, 0, 255, 255, 255)))
        self.assertEqual(floats(chain.levels[-1].rgba32f), (.5, .5, .5, 1))
        # A code-value average of 127.5 would decode to only ~.214 radiance.
        self.assertGreater(floats(chain.levels[-1].rgba32f)[0], .49)

    def test_npot_levels_match_independent_fractional_cell_integrals(self):
        w, h = 7, 5
        data = [255 if ((x * 3 + y * 7) % 5 < 2) else 0 for y in range(h) for x in range(w)]
        source = image(w, h, [v for value in data for v in (value,) * 3])
        chain = color_mips(source)
        self.assertEqual([(l.width, l.height) for l in chain.levels], [(7, 5), (3, 2), (1, 1)])
        for level in chain.levels:
            actual = floats(level.rgba32f)
            for y in range(level.height):
                for x in range(level.width):
                    left, right = Fraction(x, level.width), Fraction(x + 1, level.width)
                    top, bottom = Fraction(y, level.height), Fraction(y + 1, level.height)
                    integral = Fraction()
                    for sy in range(h):
                        oy = max(Fraction(), min(bottom, Fraction(sy + 1, h)) - max(top, Fraction(sy, h)))
                        for sx in range(w):
                            ox = max(Fraction(), min(right, Fraction(sx + 1, w)) - max(left, Fraction(sx, w)))
                            integral += ox * oy * Fraction(data[sy * w + sx], 255)
                    expected = float(integral / ((right - left) * (bottom - top)))
                    self.assertAlmostEqual(actual[4 * (y * level.width + x)], expected, delta=4e-8)

    def test_roughness_uses_fourth_parameter_moment_without_unorm_quantization(self):
        rough = image(2, 1, (0, 1, 0, 0, 255, 0))
        chain = color_mips(None, rough, channel='g')
        base = floats(chain.levels[0].rgba32f)
        expected = (1 / 255) ** 4
        self.assertGreater(base[3], 0)
        self.assertAlmostEqual(base[3], expected, delta=expected * 1e-7)
        self.assertAlmostEqual(floats(chain.levels[-1].rgba32f)[3], (1 + expected) / 2, places=7)
        # Material r=.02 remains representable after r^4 multiplication.
        self.assertGreater(base[3] * .02 ** 4, 1e-20)

    def test_normal_mips_retain_unresolved_variance_and_linear_channels(self):
        normal = image(2, 1, (255, 128, 128, 0, 127, 127))
        chain = normal_mips(normal)
        mean = floats(chain.levels[-1].rgba32f)
        for v in mean[:3]:
            self.assertAlmostEqual(v, 0, delta=1e-7)
        self.assertEqual(mean[3], 1)
        self.assertAlmostEqual(mean[3] - sum(v * v for v in mean[:3]), 1)
        base = floats(chain.levels[0].rgba32f)
        self.assertAlmostEqual(math.hypot(*base[:3]), 1, places=7)

    def test_every_npot_and_degenerate_level_has_independent_periodic_guards(self):
        chains = [color_mips(image(w, h, [v for p in range(w * h) for v in ((p * 19) % 256, (p * 37) % 256, (p * 53) % 256)]))
                  for w, h in ((7, 5), (1, 11), (9, 1), (1, 1))]
        atlas = mip_atlas(chains)
        occupied = set()
        for layer, (chain, rectangles) in enumerate(zip(chains, atlas.rectangles, strict=True)):
            for level, (x0, y0, w, h) in zip(chain.levels, rectangles, strict=True):
                for y in range(-1, h + 1):
                    for x in range(-1, w + 1):
                        key = layer, x0 + x, y0 + y
                        self.assertNotIn(key, occupied)
                        occupied.add(key)
                        offset = (((layer * atlas.height + y0 + y) * atlas.width) + x0 + x) * 16
                        source = ((y % h) * w + x % w) * 16
                        self.assertEqual(atlas.rgba32f[offset:offset + 16], level.rgba32f[source:source + 16])

    def test_mixed_semantics_and_resource_overflow_reject_instead_of_resize(self):
        source = image(2, 2, (128, 128, 255) * 4)
        with self.assertRaisesRegex(ValueError, 'semantics'):
            mip_atlas((color_mips(source), normal_mips(source)))
        with self.assertRaisesRegex(ValueError, 'exceeds'):
            mip_atlas((color_mips(source),), max_bytes=1)
        with self.assertRaisesRegex(ValueError, 'identical'):
            color_mips(source, image(1, 1, (255, 255, 255)))

    def test_single_texel_semantics_survive_atlas_without_extra_mips(self):
        chain = color_mips(image(1, 1, (128, 64, 255)))
        atlas = mip_atlas((chain,))
        self.assertEqual((atlas.width, atlas.height, atlas.layers), (3, 3, 1))
        self.assertEqual(atlas.rgba32f, chain.levels[0].rgba32f * 9)
        self.assertEqual(atlas.rectangles, (((1, 1, 1, 1),),))


if __name__ == '__main__':
    unittest.main()
