"""Analytic and independent finite-difference path-footprint oracles."""
import math
import unittest
from phymeo_rendering.ray_differentials import (
    RayDifferential, camera_differential, intersect_plane, project_uv,
    specular_differential, footprint_axes,
)


def normalized(v):
    n = math.hypot(*v)
    return tuple(x / n for x in v)


def scatter(d, n, ni, nt, reflected):
    c = -sum(x * y for x, y in zip(d, n))
    if reflected:
        return normalized(tuple(x + 2 * c * y for x, y in zip(d, n)))
    eta = ni / nt
    ct = math.sqrt(1 - eta * eta * (1 - c * c))
    return normalized(tuple(eta * x + (eta * c - ct) * y for x, y in zip(d, n)))


class RayDifferentialTests(unittest.TestCase):
    def assertVector(self, a, b, delta=1e-9):
        for x, y in zip(a, b, strict=True):
            self.assertAlmostEqual(x, y, delta=delta)

    def test_camera_cell_is_inverse_sqrt_camera_samples_and_batch_independent(self):
        full = camera_differential((0, 0, 0), 0, 0, 100, 200)
        cell = camera_differential((0, 0, 0), 0, 0, 100, 200, camera_samples=16)
        self.assertVector(cell.direction_dx, (0.0025, 0, 0))
        self.assertVector(cell.direction_dy, (0, -.00125, 0))
        self.assertVector(full.direction_dx, tuple(4 * x for x in cell.direction_dx))
        self.assertNotIn('batches', cell.__dataclass_fields__)

    def test_parallel_glass_slab_preserves_direction_but_changes_projected_footprint(self):
        ray = camera_differential((0, 0, 0), 0, 0, 100, 100, camera_samples=16)
        _, p, dx, dy = intersect_plane(ray, (0, 0, -1), (0, 0, 1))
        inside = specular_differential(ray, p, (0, 0, 1), dx, dy, eta_i=1, eta_t=1.5)
        _, p, dx, dy = intersect_plane(inside, (0, 0, -2), (0, 0, 1))
        outside = specular_differential(inside, p, (0, 0, 1), dx, dy, eta_i=1.5, eta_t=1)
        self.assertVector(outside.direction, ray.direction)
        self.assertVector(outside.direction_dx, ray.direction_dx)
        _, _, dx, dy = intersect_plane(outside, (0, 0, -5), (0, 0, 1))
        self.assertVector(dx, ((1 + 1 / 1.5 + 3) / 400, 0, 0))
        self.assertVector(dy, (0, -(1 + 1 / 1.5 + 3) / 400, 0))

    def test_mirror_terminal_footprint_matches_virtual_camera_distance(self):
        ray = camera_differential((0, 0, 0), .1, .05, 120, 150)
        _, p, dx, dy = intersect_plane(ray, (0, 0, -2), (0, 0, 1))
        reflected = specular_differential(ray, p, (0, 0, 1), dx, dy, reflection=True)
        _, _, dx, dy = intersect_plane(reflected, (0, 0, 1), (0, 0, 1))
        self.assertVector(dx, (5 / 120, 0, 0))
        self.assertVector(dy, (0, -5 / 150, 0))

    def test_optical_direction_derivatives_match_independent_finite_differences(self):
        d = normalized((.23, -.17, -1))
        n = normalized((.1, .03, 1))
        dd = (.02, .01, .0029)
        dd = tuple(x - d[i] * sum(a * b for a, b in zip(d, dd)) for i, x in enumerate(dd))
        dn = (.03, -.01, -.0027)
        dn = tuple(x - n[i] * sum(a * b for a, b in zip(n, dn)) for i, x in enumerate(dn))
        ray = RayDifferential((0, 0, 0), d, (0, 0, 0), (0, 0, 0), dd, (0, 0, 0))
        for reflected, ni, nt in ((True, 1, 1.5), (False, 1, 1.5), (False, 1.33, 1)):
            result = specular_differential(ray, (0, 0, -1), n, (0, 0, 0), (0, 0, 0), normal_dx=dn, eta_i=ni, eta_t=nt, reflection=reflected)
            step = 1e-5
            plus = scatter(normalized(tuple(x + step * v for x, v in zip(d, dd))), normalized(tuple(x + step * v for x, v in zip(n, dn))), ni, nt, reflected)
            minus = scatter(normalized(tuple(x - step * v for x, v in zip(d, dd))), normalized(tuple(x - step * v for x, v in zip(n, dn))), ni, nt, reflected)
            expected = tuple((a - b) / (2 * step) for a, b in zip(plus, minus))
            self.assertVector(result.direction_dx, expected, delta=2e-10)

    def test_world_triangle_projection_includes_mirrored_and_scaled_uv(self):
        e1, e2 = (2, 0, 1), (0, 3, 1)
        dpdx = tuple(.2 * a - .1 * b for a, b in zip(e1, e2))
        dpdy = tuple(-.4 * a + .3 * b for a, b in zip(e1, e2))
        x, y = project_uv(dpdx, dpdy, e1, e2, (-4, 1), (2, 3))
        self.assertVector((*x, 0), (-1, -.1, 0))
        self.assertVector((*y, 0), (2.2, .5, 0))

    def test_anisotropic_axes_follow_rotated_texel_ellipse_and_explicit_tap_cap(self):
        root = math.sqrt(.5)
        # Rotate diagonal singular values (16, 2) by 45 degrees in UV space.
        x, y = (16 * root / 100, 16 * root / 50), (-2 * root / 100, 2 * root / 50)
        result = footprint_axes(x, y, 100, 50, max_anisotropy=8)
        self.assertAlmostEqual(result['major'], 16)
        self.assertAlmostEqual(result['minor'], 2)
        self.assertAlmostEqual(result['lod'], 1)
        self.assertEqual(result['taps'], 8)
        capped = footprint_axes(x, y, 100, 50, max_anisotropy=2)
        self.assertEqual(capped['taps'], 2)
        self.assertAlmostEqual(capped['lod'], 3)
        self.assertAlmostEqual(capped['axis_uv'][0] * 100, 16 * root)
        self.assertAlmostEqual(capped['axis_uv'][1] * 50, 16 * root)

    def test_critical_or_undefined_footprint_is_explicit_instead_of_mip_zero(self):
        ray = camera_differential((0, 0, 0), 1, 0, 100, 100)
        with self.assertRaisesRegex(ValueError, 'TIR'):
            specular_differential(ray, (0, 0, -1), (0, 0, 1), (0, 0, 0), (0, 0, 0), eta_i=1.5, eta_t=1)
        with self.assertRaisesRegex(ValueError, 'degenerate'):
            project_uv((1, 0, 0), (0, 1, 0), (1, 0, 0), (2, 0, 0), (1, 0), (0, 1))


if __name__ == '__main__':
    unittest.main()
