"""View-frustum tests using independent points and boxes."""
import unittest

import numpy as np

from phymeo_rendering.visibility import frustum_aabb_mask, frustum_planes


class FrustumVisibilityTests(unittest.TestCase):
    def test_translated_rotated_camera_with_off_center_projection(self):
        eye = np.array((8., -6., 2.))
        forward, right, up = np.array(((.6, .8, 0.), (.8, -.6, 0.), (0., 0., 1.)))
        for orthographic in (False, True):
            with self.subTest(orthographic=orthographic):
                planes = frustum_planes(
                    eye=eye, forward=forward, up=up, left=-.5, right=2., bottom=-1.5,
                    top=.75, near=2., far=13., orthographic=orthographic,
                )
                points, expected = [], []

                def point(x, y, z, visible):
                    points.append(eye + right*x + up*y + forward*z)
                    expected.append(visible)

                for z in (2., 8.):
                    scale = 1. if orthographic else z/2.
                    for dx, dy in ((-.5, 0.), (2., 0.), (0., -1.5), (0., .75)):
                        point(scale*dx, scale*dy, z, True)
                        point(scale*dx*1.1, scale*dy*1.1, z, False)
                point(0., 0., 1.9, False)
                point(0., 0., 13., True)
                point(0., 0., 13.1, False)
                np.testing.assert_array_equal(frustum_aabb_mask(points, np.zeros(3), planes), expected)

    def test_perspective_planes_use_the_entire_box(self):
        # z in [1, 6], |x| <= z/2, |y| <= z/3. Plane normals are unnormalized.
        planes = np.array([
            [2, 0, 1, 0], [-2, 0, 1, 0], [0, 3, 1, 0], [0, -3, 1, 0],
            [0, 0, 1, -1], [0, 0, -1, 6],
        ])
        centers = np.array([
            [0, 0, 2], [2, 0, 3], [0, 0, .75], [0, 0, 6.25],
            [-3, 0, 3], [3, 0, 3], [0, -2, 3], [0, 2, 3],
            [0, 0, -3], [0, 0, .5], [0, 0, 6.5], [0, 0, 4],
        ], dtype=float).reshape(3, 4, 3)
        halves = np.full(centers.shape, .25)
        # The centre of this box is outside the right plane; its left face touches.
        halves[0, 1] = (.5, .1, 0.)
        # This box contains a full frustum cross-section; none of its corners is inside.
        halves[-1, -1] = (10, 10, .1)
        expected = np.array([
            [True, True, True, True], [False, False, False, False],
            [False, False, False, True],
        ])
        np.testing.assert_array_equal(frustum_aabb_mask(centers, halves, planes), expected)
