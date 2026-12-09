"""Precision of the reversed-depth Vulkan viewport."""
from types import SimpleNamespace
import unittest

import numpy as np

from phymeo_rendering.backends.instanced_floor import reversed_depth_projection


class VulkanDepthTests(unittest.TestCase):
    @staticmethod
    def camera(orthographic=False, eye=(0., 0., 0.)):
        n = .0016
        return SimpleNamespace(eye=np.array(eye), forward=(0., 1., 0.), up=(0., 0., 1.),
                               near=n, far=800., left=-n*.7, right=n*.9, bottom=-n*.4,
                               top=n*.6, orthographic=orthographic)

    def ndc(self, cam, position):
        # Model matrices and camera push constants are float32 in the Vulkan shader.
        clip = reversed_depth_projection(cam).T @ np.array((*position, 1), dtype=np.float32)
        return clip[:3] / clip[3]

    def test_near_far_and_off_axis_sides_match_for_both_projections(self):
        for orthographic in (False, True):
            with self.subTest(orthographic=orthographic):
                cam = self.camera(orthographic)
                for depth, expected_z in ((cam.near, 1.), (cam.far, 0.)):
                    scale = 1. if orthographic else depth/cam.near
                    for x, z, expected in ((cam.left, cam.top, (-1, -1, expected_z)),
                                           (cam.right, cam.bottom, (1, 1, expected_z))):
                        np.testing.assert_allclose(self.ndc(cam, (x*scale, depth, z*scale)),
                                                   expected, rtol=0., atol=4e-7)

    def test_overview_plate_surfaces_have_distinct_d32_depths(self):
        cam = self.camera()
        # With a 1.6 mm near plane, forward D32 cannot separate these distant surfaces.
        depths = np.array((100., 100.02))
        forward = (cam.far/(cam.far-cam.near)*(1-cam.near/depths)).astype(np.float32)
        self.assertEqual(forward[0], forward[1])
        top, bottom = (self.ndc(cam, (0., d, 0.))[2] for d in depths)
        self.assertGreater(top, bottom)
        self.assertGreater(top-bottom, 100*np.spacing(bottom))

    def test_millimetre_detail_in_zoomed_world_with_display_offset(self):
        cam = self.camera(eye=(43., 56., 1.6))
        depth = [self.ndc(cam, cam.eye+(0., d, 0.))[2] for d in (2.650, 2.651)]
        self.assertGreater(depth[0]-depth[1], 100*np.spacing(depth[1]))


if __name__ == '__main__':
    unittest.main()
