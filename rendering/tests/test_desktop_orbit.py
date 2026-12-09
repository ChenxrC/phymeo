"""Pure camera geometry: no Tk window, physics owner, GPU, or renderer startup."""
from dataclasses import FrozenInstanceError
import importlib.util
from math import hypot, log, pi
from pathlib import Path
import unittest

import numpy as np

from phymeo_rendering.cameras import validate_exposure
from phymeo_rendering.scene import FrameKey, Pose, SceneFrame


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


class AuthoredDesktopOrbitTests(unittest.TestCase):
    def test_authored_position_roll_and_quaternion_sign_are_preserved(self):
        pose = Pose((.75, -.125, 1.5), (-.5, .5, -.5, -.5))
        orbit = DesktopOrbit.from_pose(pose, .8, min_distance=.1, max_distance=10.)
        self.assertEqual(orbit.pose, pose)
        self.assertEqual(orbit.distance, .8)
        rotation = basis(pose)
        expected = np.asarray(pose.position_m) - .8 * rotation[:, 2]
        np.testing.assert_allclose(orbit.target, expected, rtol=0, atol=2e-16)
        np.testing.assert_allclose(orbit.right, rotation[:, 0], rtol=0, atol=2e-16)
        np.testing.assert_allclose(orbit.up, rotation[:, 1], rtol=0, atol=2e-16)
        np.testing.assert_allclose(rotation.T @ (expected - pose.position_m),
                                   (0., 0., -.8), rtol=0, atol=2e-16)

    def test_admitted_nonunit_source_is_not_rewritten_but_basis_is_unit(self):
        raw = tuple(component * (1. + 4e-7) for component in (-.5, .5, -.5, -.5))
        pose = Pose((.5, -.25, 1.), raw)
        orbit = DesktopOrbit.from_pose(pose, .7)
        self.assertEqual(orbit.pose.orientation_xyzw, raw)
        unit = tuple(component / hypot(*raw) for component in raw)
        rotation = basis(Pose(pose.position_m, unit))
        np.testing.assert_allclose(orbit.target,
                                   np.asarray(pose.position_m) - .7 * rotation[:, 2],
                                   rtol=0, atol=2e-16)
        before = orbit.eye
        orbit.pan(.03, -.02)
        np.testing.assert_allclose(np.subtract(orbit.eye, before),
                                   .03 * rotation[:, 0] - .02 * rotation[:, 1],
                                   rtol=0, atol=2e-16)
        self.assertEqual(orbit.pose.orientation_xyzw, raw)
        orbit.zoom(log(2.))
        self.assertEqual(orbit.pose.orientation_xyzw, raw)
        self.assertAlmostEqual(hypot(*np.subtract(orbit.eye, orbit.target)), 1.4)
        orbit.orbit(.1, -.2)
        self.assertAlmostEqual(hypot(*orbit.pose.orientation_xyzw), 1., places=14)
        orbit.reset()
        self.assertEqual(orbit.pose, pose)

    def test_reset_and_zero_actions_preserve_source_bytes(self):
        pose = Pose((-0., .125, 1.), (-0., 0., -0., -1.))
        orbit = DesktopOrbit.from_pose(pose, .75)
        target = orbit.target
        original = np.array((*pose.position_m, *pose.orientation_xyzw)).tobytes()
        orbit.orbit(0., 0.)
        orbit.pan(0., 0.)
        orbit.zoom(0.)
        self.assertEqual(np.array((*orbit.eye, *orbit.pose.orientation_xyzw)).tobytes(), original)
        orbit.orbit(.2, -.3)
        orbit.pan(.1, -.2)
        orbit.zoom(.4)
        orbit.reset()
        self.assertEqual(np.array((*orbit.eye, *orbit.pose.orientation_xyzw)).tobytes(), original)
        self.assertEqual(orbit.target, target)
        self.assertEqual(orbit.distance, .75)

    def test_authored_limits_and_camera_snapshot(self):
        pose = Pose((.1, .2, 3.), (0., 0., 0., -1.))
        orbit = DesktopOrbit.from_pose(pose, 2., min_distance=.5, max_distance=8.)
        key = FrameKey("authored-camera", "world/7", 0, 2, 106, "accepted_endpoint")
        camera = orbit.camera("wide", key, far_m=20.)
        self.assertIs(camera.frame_key, key)
        self.assertEqual(camera.world_pose, pose)
        orbit.zoom(1e300)
        self.assertEqual(orbit.distance, 8.)
        orbit.zoom(-1e300)
        self.assertEqual(orbit.distance, .5)
        self.assertEqual(camera.world_pose, pose)
        orbit.reset()
        self.assertEqual(orbit.pose, pose)

    def test_pose_type_distance_and_limits_are_rejected(self):
        for invalid_pose in (None, object(), ((0., 0., 1.), (0., 0., 0., 1.))):
            with self.subTest(pose=invalid_pose), self.assertRaises(TypeError):
                DesktopOrbit.from_pose(invalid_pose, 1.)
        pose = Pose((0., 0., 1.))
        for distance in (0., -1., .001, 5., float("nan"), float("inf"), True, "1"):
            with self.subTest(distance=distance), self.assertRaises((TypeError, ValueError)):
                DesktopOrbit.from_pose(pose, distance)
        for limits in ({"min_distance": 0.}, {"max_distance": .01},
                       {"min_distance": 2., "max_distance": 1.},
                       {"max_distance": float("inf")}, {"min_distance": True}):
            with self.subTest(limits=limits), self.assertRaises((TypeError, ValueError)):
                DesktopOrbit.from_pose(pose, 1., **limits)

    def test_nonrepresentable_target_is_rejected(self):
        with self.assertRaises(ValueError):
            DesktopOrbit.from_pose(Pose((0., 0., -1.7e308)), 1e308,
                                   min_distance=1., max_distance=1.7e308)
        with self.assertRaisesRegex(ValueError, "representable|collapse"):
            DesktopOrbit.from_pose(Pose((1e308, 1e308, 1e308)), 1.)

    def test_invalid_action_leaves_authored_camera_unchanged(self):
        pose = Pose((.2, .3, .8), (-.5, .5, -.5, -.5))
        orbit = DesktopOrbit.from_pose(pose, .6)
        before = orbit.pose, orbit.target, orbit.distance
        with self.assertRaises(ValueError):
            orbit.pan(.1, float("inf"))
        self.assertEqual((orbit.pose, orbit.target, orbit.distance), before)


if __name__ == "__main__":
    unittest.main()
