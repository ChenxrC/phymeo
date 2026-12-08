"""Pure camera geometry: no Tk window, physics owner, GPU, or renderer startup."""
from dataclasses import FrozenInstanceError
import importlib.util
from math import log, pi
from pathlib import Path
import unittest

import numpy as np

from phymeo_rendering.cameras import validate_exposure
from phymeo_rendering.scene import FrameKey, SceneFrame


_spec = importlib.util.spec_from_file_location(
    "desktop_orbit_geometry", Path(__file__).resolve().parents[1] / "examples/_desktop_orbit.py")
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
DesktopOrbit = _module.DesktopOrbit


def basis(pose):
    """Rotate the three unit axes with the independent quaternion/vector identity."""
    q = np.asarray(pose.orientation_xyzw)
    def rotate(v):
        return v + 2 * np.cross(q[:3], np.cross(q[:3], v) + q[3] * v)
    return np.column_stack([rotate(axis) for axis in np.eye(3)])


class DesktopOrbitTests(unittest.TestCase):
    def assert_geometry(self, orbit):
        rotation = basis(orbit.pose)
        self.assertTrue(np.isfinite((*orbit.eye, *orbit.target, *orbit.pose.orientation_xyzw)).all())
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=3e-14)
        self.assertAlmostEqual(np.linalg.det(rotation), 1., places=13)
        self.assertAlmostEqual(np.linalg.norm(orbit.pose.orientation_xyzw), 1., places=14)
        target_local = rotation.T @ (np.asarray(orbit.target) - orbit.eye)
        np.testing.assert_allclose(target_local, (0., 0., -orbit.distance), rtol=0, atol=2e-13)
        return rotation

    def test_presets_keep_original_eye_and_actual_look_at_basis(self):
        # Frozen original view_coupled_box camera inputs, independently evaluated.
        for name, eye, authored_up in (
            ("overview", (.27, -.67, .57), (0., 0., 1.)),
            ("overhead", (0., 0., 1.), (0., 1., 0.)),
        ):
            with self.subTest(name=name):
                orbit = DesktopOrbit.from_preset(name)
                self.assertEqual(orbit.eye, eye)
                self.assertEqual(orbit.target, (0., 0., .25))
                back = np.asarray(eye) - (0., 0., .25)
                back /= np.linalg.norm(back)
                right = np.cross(authored_up, back)
                right /= np.linalg.norm(right)
                expected = np.column_stack((right, np.cross(back, right), back))
                np.testing.assert_allclose(self.assert_geometry(orbit), expected, rtol=0, atol=2e-15)
                np.testing.assert_allclose(orbit.up, expected[:, 1], rtol=0, atol=2e-15)

    def test_quarter_turn_has_known_world_geometry(self):
        orbit = DesktopOrbit.from_preset("overhead")
        orbit.orbit(0., pi / 2)
        np.testing.assert_allclose(orbit.eye, (0., -.75, .25), rtol=0, atol=4e-16)
        np.testing.assert_allclose(orbit.up, (0., 0., 1.), rtol=0, atol=4e-16)
        self.assert_geometry(orbit)
        orbit.reset()
        orbit.orbit(pi / 2, 0.)
        np.testing.assert_allclose(orbit.eye, (.75, 0., .25), rtol=0, atol=4e-16)
        self.assert_geometry(orbit)

    def test_crossing_overhead_is_continuous_and_has_no_up_flip(self):
        negative, positive = (DesktopOrbit.from_preset("overhead") for _ in range(2))
        negative.orbit(0., -1e-6)
        positive.orbit(0., 1e-6)
        self.assertLess(np.linalg.norm(np.subtract(negative.eye, positive.eye)), 2e-6)
        self.assertGreater(np.dot(negative.up, positive.up), 1 - 3e-12)
        self.assertGreater(negative.eye[1], 0.)
        self.assertLess(positive.eye[1], 0.)
        for orbit in (negative, positive):
            self.assert_geometry(orbit)
        # No special pole branch swallows horizontal orbit input.
        horizontal = DesktopOrbit.from_preset("overhead")
        horizontal.orbit(.01, 0.)
        self.assertGreater(horizontal.eye[0], .001)

    def test_repeated_orbit_and_inverse_preserve_radius_and_orientation(self):
        orbit = DesktopOrbit.from_preset("overview")
        initial, distance, target = orbit.pose, orbit.distance, orbit.target
        for _ in range(512):
            orbit.orbit(.013, -.009)
            # Inverse order of the local-axis yaw-then-pitch composition.
            orbit.orbit(0., .009)
            orbit.orbit(-.013, 0.)
        self.assert_geometry(orbit)
        self.assertEqual(orbit.distance, distance)
        self.assertEqual(orbit.target, target)
        np.testing.assert_allclose(orbit.eye, initial.position_m, rtol=0, atol=2e-12)
        np.testing.assert_allclose(basis(orbit.pose), basis(initial), rtol=0, atol=2e-12)

    def test_pan_moves_eye_and_target_in_the_current_image_plane(self):
        orbit = DesktopOrbit.from_preset("overview")
        orbit.orbit(.37, -.29)
        before, target, distance = orbit.pose, orbit.target, orbit.distance
        rotation = basis(before)
        shift = .021 * rotation[:, 0] - .013 * rotation[:, 1]
        orbit.pan(.021, -.013)
        np.testing.assert_allclose(np.subtract(orbit.eye, before.position_m), shift, rtol=0, atol=1e-16)
        np.testing.assert_allclose(np.subtract(orbit.target, target), shift, rtol=0, atol=1e-16)
        self.assertEqual(orbit.pose.orientation_xyzw, before.orientation_xyzw)
        self.assertEqual(orbit.distance, distance)
        self.assert_geometry(orbit)

    def test_zoom_is_logarithmic_bounded_and_does_not_rotate(self):
        orbit = DesktopOrbit.from_preset("overhead", min_distance=.02, max_distance=4.)
        orientation, target = orbit.pose.orientation_xyzw, orbit.target
        orbit.zoom(log(2.))
        self.assertAlmostEqual(orbit.distance, 1.5)
        orbit.zoom(-log(2.))
        self.assertAlmostEqual(orbit.distance, .75)
        for factor, distance in ((1e300, 4.), (-1e300, .02)):
            orbit.zoom(factor)
            self.assertEqual(orbit.distance, distance)
            self.assertEqual(orbit.target, target)
            self.assertEqual(orbit.pose.orientation_xyzw, orientation)
            self.assert_geometry(orbit)

    def test_reset_and_old_pose_snapshot_are_exact(self):
        eye, target, up = [0., 0., 1.], [0., 0., .25], [0., 1., 0.]
        orbit = DesktopOrbit(eye, target, up)
        initial = orbit.pose
        eye[0] = target[0] = up[0] = 100.
        orbit.orbit(.2, -.3)
        orbit.pan(.1, -.2)
        orbit.zoom(.4)
        self.assertNotEqual(orbit.pose, initial)
        self.assertEqual(initial.position_m, (0., 0., 1.))
        with self.assertRaises(FrozenInstanceError):
            initial.position_m = (1., 2., 3.)
        orbit.reset()
        self.assertEqual(orbit.pose, initial)
        self.assertEqual(orbit.target, (0., 0., .25))
        orbit.orbit(0., 0.)
        orbit.pan(0., 0.)
        orbit.zoom(0.)
        self.assertEqual(orbit.pose, initial)

    def test_camera_keeps_source_frame_key_and_original_calibration(self):
        orbit = DesktopOrbit.from_preset("overview")
        key = FrameKey("box", "runtime/17", 2, 9, 13, "accepted_endpoint")
        exposure = orbit.camera("overview", key)
        self.assertIs(exposure.frame_key, key)
        self.assertEqual((exposure.width, exposure.height, exposure.fx_px, exposure.fy_px,
                          exposure.cx_px, exposure.cy_px, exposure.near_m, exposure.far_m),
                         (960, 540, 900., 900., 480., 270., .01, 5.))
        self.assertEqual(exposure.world_pose, orbit.pose)
        validate_exposure(SceneFrame(key, .052, ()), exposure)
        orbit.orbit(.1, .2)
        self.assertNotEqual(exposure.world_pose, orbit.pose)
        resized = orbit.camera("overview", key, width=640, height=480, fx_px=600., fy_px=600.)
        self.assertEqual((resized.cx_px, resized.cy_px), (320., 240.))

    def test_degenerate_constructor_inputs_are_rejected(self):
        for eye, target, up in (
            ((0, 0, 0), (0, 0, 0), (0, 1, 0)),
            ((0, 0, 1), (0, 0, 0), (0, 0, 1)),
            ((0, 0, 1), (0, 0, 0), (0, 0, 0)),
            ((0, 0, float("nan")), (0, 0, 0), (0, 1, 0)),
            ((0, 0), (0, 0, 0), (0, 1, 0)),
            ((False, 0, 1), (0, 0, 0), (0, 1, 0)),
        ):
            with self.subTest(eye=eye, up=up), self.assertRaises((ValueError, TypeError)):
                DesktopOrbit(eye, target, up)
        for limits in ({"min_distance": 0.}, {"max_distance": .001},
                       {"max_distance": float("inf")}, {"min_distance": True}):
            with self.subTest(limits=limits), self.assertRaises((ValueError, TypeError)):
                DesktopOrbit.from_preset("overhead", **limits)
        with self.assertRaises(ValueError):
            DesktopOrbit.from_preset("unknown")

    def test_invalid_actions_and_overflow_do_not_partially_mutate(self):
        orbit = DesktopOrbit.from_preset("overview")
        before = orbit.pose, orbit.target, orbit.distance
        for action in (lambda: orbit.orbit(.1, float("nan")),
                       lambda: orbit.pan(.1, float("inf")),
                       lambda: orbit.zoom(float("nan")),
                       lambda: orbit.orbit(True, 0.), lambda: orbit.zoom("1")):
            with self.assertRaises((ValueError, TypeError)):
                action()
            self.assertEqual((orbit.pose, orbit.target, orbit.distance), before)
        large = DesktopOrbit((1.7e308, 0., 1.), (1.7e308, 0., 0.), (0., 1., 0.))
        before = large.pose, large.target, large.distance
        with self.assertRaises(ValueError):
            large.pan(1.7e308, 0.)
        self.assertEqual((large.pose, large.target, large.distance), before)


if __name__ == "__main__":
    unittest.main()
