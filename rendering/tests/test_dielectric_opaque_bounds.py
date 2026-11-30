"""Small independent exact world-box oracle shared by native regression tests."""

import itertools
import math
import struct
import unittest
from fractions import Fraction


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def exact_world_box(low, high, world):
    """Exact rational bounds from original binary32 corners, row-major matrix."""
    lo = list(map(f32, low))
    hi = list(map(f32, high))
    m = [[f32(x) for x in row] for row in world]
    values = lo + hi + [x for row in m[:3] for x in row]
    if any(not math.isfinite(x) or 0 < abs(x) < 2**-126 for x in values) or any(
        a > b for a, b in zip(lo, hi)
    ):
        return None
    corners = [
        [sum(Fraction(m[k][j]) * Fraction(p[j]) for j in range(3)) + Fraction(m[k][3]) for k in range(3)]
        for p in itertools.product(*zip(lo, hi))
    ]
    return tuple((min(p[k] for p in corners), max(p[k] for p in corners)) for k in range(3))


def exact_possible(opaque, medium):
    if opaque is None or medium is None:
        return True
    return not any(a[1] < b[0] or b[1] < a[0] for a, b in zip(opaque, medium))


class OpaqueBoundsReferenceTests(unittest.TestCase):
    def test_external_inside_touch_and_unknown(self):
        I = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))
        water = exact_world_box((-1,) * 3, (1,) * 3, I)
        for low, high, expected in [
            ((3, 3, 3), (4, 4, 4), False),
            ((-0.5,) * 3, (0.5,) * 3, True),
            ((1, -0.5, -0.5), (2, 0.5, 0.5), True),
        ]:
            self.assertEqual(exact_possible(exact_world_box(low, high, I), water), expected)
        tiny = struct.unpack("<f", struct.pack("<I", 1))[0]
        self.assertIsNone(exact_world_box((tiny, -1, -1), (1, 1, 1), I))
        self.assertTrue(exact_possible(None, water))

    def test_rotation_and_large_translation_remain_exact(self):
        rotate = ((0, -1, 0, 2), (1, 0, 0, -3), (0, 0, 1, 100000), (0, 0, 0, 1))
        box = exact_world_box((-2, -1, -0.5), (2, 1, 0.5), rotate)
        self.assertEqual(
            box,
            (
                (Fraction(1), Fraction(3)),
                (Fraction(-5), Fraction(-1)),
                (Fraction(199999, 2), Fraction(200001, 2)),
            ),
        )


if __name__ == "__main__":
    unittest.main()
