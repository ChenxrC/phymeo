"""Linear HDR, nominal-grid resolution and TAA history rejection."""
from dataclasses import replace
import json
import unittest

try:
    import numpy as np
    from phymeo_rendering.cameras import Camera
    from phymeo_rendering.scene import FrameKey, Pose
    from phymeo_rendering.temporal_aa import jitter_camera, jitter_offset, temporal_antialias
except ModuleNotFoundError as error:
    if error.name not in ("numpy", "cv2"):
        raise
    np = None


@unittest.skipIf(np is None, "requires temporal rendering extra")
class TemporalAATests(unittest.TestCase):
    def setUp(self):
        self.h, self.w = 101, 72
        self.y, self.x = np.mgrid[:self.h, :self.w]
        self.ids = np.full((self.h, self.w), 2**29 + 1, dtype=np.uint32)
        self.z = np.full((self.h, self.w), 2., dtype=np.float32)
        self.rgb = self.color(2. + .1 * self.x + .05 * self.y)
        self.flow = np.zeros((*self.z.shape, 2), dtype=np.float32)

    def color(self, array):
        return np.repeat(array[..., None], 3, axis=-1).astype('f4')

    def resolve(self, image=None, **options):
        return temporal_antialias(self.rgb if image is None else image, self.ids, self.z, **options)

    def test_jitter_is_deterministic_stratified_bounded_and_off_axis(self):
        offsets = np.array([jitter_offset(i) for i in range(8)])
        self.assertLess(np.max(abs(offsets)), .5)
        np.testing.assert_array_equal(offsets.sum(axis=0), 0.)
        for axis in (0, 1):
            np.testing.assert_array_equal(np.sort(offsets[:, axis] * 16), np.arange(-7, 8, 2))
        np.testing.assert_array_equal(offsets, [jitter_offset(i + 32) for i in range(8)])
        camera = Camera("c", FrameKey("demo", "world", 0, 0, 0, "authored"), Pose(),
                        self.w, self.h, 50., 50., 36., 50., .01, 100.)
        other = jitter_camera(camera, 1)
        self.assertEqual(other, replace(camera, cx_px=36.0625, cy_px=49.5625))
        self.assertEqual(camera.cx_px, 36.)
        for value in (-1, .1, False, "0"):
            with self.assertRaises(ValueError):
                jitter_offset(value)
        with self.assertRaises(TypeError):
            jitter_camera(1, 0)

    def test_nominal_sensor_stable_across_jitter_with_or_without_supplied_flow(self):
        history = None
        previous = np.zeros(2)
        for i in range(8):
            offset = np.array(jitter_offset(i))
            dx, dy = offset
            shifted = self.color(2. + .1 * (self.x - dx) + .05 * (self.y - dy))
            flow = self.flow + previous - offset
            a, state, stats = self.resolve(shifted, motion=flow, jitter=offset, history=history)
            b, _, _ = self.resolve(shifted, jitter=offset, history=history)
            np.testing.assert_array_equal(a, b)
            np.testing.assert_allclose(a[1:-1, 1:-1], self.rgb[1:-1, 1:-1], rtol=3e-7, atol=3e-6)
            json.dumps(stats)
            previous, history = offset, state

    def test_subpixel_frequency_temporal_alias_is_reduced(self):
        history = None
        single, combined = [], []
        for i in range(16):
            dx, dy = jitter_offset(i)
            # Spatial frequencies above the sensor's horizontal Nyquist rate.
            phase = .67 * (self.x - dx) + .35 * (self.y - dy)
            rgb = self.color(2 + np.cos(2 * np.pi * phase))
            cur, _, _ = self.resolve(rgb, jitter=(dx, dy))
            result, history, stats = self.resolve(rgb, jitter=(dx, dy), history=history)
            if i >= 8:
                single.append(cur[2:-2, 2:-2, 0])
                combined.append(result[2:-2, 2:-2, 0])
        self.assertLess(np.std(combined, axis=0).mean(), .3 * np.std(single, axis=0).mean())
        self.assertAlmostEqual(float(np.mean(combined)), 2., delta=.01)
        self.assertGreater(stats["mean_history_weight"], .75)

    def test_history_disocclusion_depth_id_normals_and_out_of_bounds(self):
        self.ids[:, 32:] += 1
        _, history, _ = self.resolve(self.rgb + .06)
        self.flow[..., 0] = .25
        self.flow[:3, :, 0] = np.array([np.inf, np.nan, -150.])[:, None]
        self.ids[3] = 0
        self.ids[4] += 2
        self.z[5:8] = np.array([np.inf, np.nan, 3.])[:, None]
        normals = np.broadcast_to([0., 0., 1.], self.rgb.shape).copy()
        normals[8] = (1., 0., 0.)
        normals[9] = 0.
        result, _, stats = self.resolve(history=history, motion=self.flow, normals=normals)
        for region in (np.s_[:10], np.s_[:, 31], np.s_[:, -1]):
            np.testing.assert_array_equal(result[region], self.rgb[region])
        self.assertGreater(result[10, 30, 0], self.rgb[10, 30, 0])
        self.assertGreater(stats["history_pixels"], 0)

    def test_expected_depth_motion_and_clipping_block_boundary(self):
        _, history, _ = self.resolve(self.rgb + .5)
        self.flow[..., 0] = -4.
        self.z[:] = 3.
        result, _, stats = self.resolve(history=history, motion=self.flow,
                                        projected_depth=np.full(self.z.shape, 2.))
        np.testing.assert_array_equal(result[:, :4], self.rgb[:, :4])
        self.assertGreater(stats["history_pixels"], 0)
        np.testing.assert_allclose((result - self.rgb)[94:98, 24, 0], .05, atol=.003)
        self.assertLess(result.max(), self.rgb.max() + .001)

    def test_history_reset_on_cut_shape_and_disabled_reuse(self):
        _, history, _ = self.resolve(self.rgb + .08)
        for options in (dict(reset=True), dict(shot="different"), dict(strength=0.)):
            result, _, stats = self.resolve(history=history, **options)
            self.assertFalse(stats["history_available"])
            np.testing.assert_array_equal(result, self.rgb)
        single = self.rgb[:1, :1]
        for _ in range(2):
            result, history, _ = temporal_antialias(single, self.ids[:1, :1], self.z[:1, :1],
                                                    history=history)
            np.testing.assert_array_equal(result, single)

    def test_narrow_highlight_removal_and_chromatic_envelope(self):
        old = self.rgb.copy()
        old[32, 32] = (20., 25., 40.)
        _, history, _ = self.resolve(old)
        result, _, stats = self.resolve(history=history)
        self.assertLessEqual(result[32, 32].max(), self.rgb[33, 33].max())
        self.assertGreater(stats["history_clipped"], 0)
        # A chromatic sample is clipped along one shared color segment.
        diff = np.float32((.03, .1, .75))
        _, history, _ = self.resolve(self.rgb + diff)
        result, _, _ = self.resolve(history=history)
        ratio = (result[32, 32] - self.rgb[32, 32]) / diff
        np.testing.assert_allclose(ratio, ratio[0], atol=3e-5)
        self.assertGreater(ratio[0], 0)
        self.assertLess(ratio[0], .2)

    def test_stable_hdr_and_history_ownership(self):
        first, history, _ = self.resolve()
        first[:] = 0
        self.rgb[:] = 12.
        self.ids[:] = 3
        self.z[:] = 1.
        self.assertLess(history.frame.beauty[0, 0, 0], 3.)
        self.assertEqual(history.frame.depth[0, 0], 2.)
        self.assertGreater(history.frame.material_id[0, 0], 3)
        for i in range(3):
            result, history, stats = self.resolve(history=history, strength=1.)
            np.testing.assert_array_equal(result, self.rgb)
            self.assertAlmostEqual(stats["mean_history_weight"], i / (i + 1), places=5)

    def test_constant_channel_roundoff_does_not_cancel_history(self):
        # A one-ulp discrepancy in an otherwise flat channel should not
        # override usable texture detail in the two other channels.
        self.rgb[..., 0] = .27
        old = self.rgb.copy()
        old[..., 0] = np.nextafter(old[..., 0], np.float32(1.))
        old[..., 1:] += .04
        _, history, _ = self.resolve(old)
        result, _, stats = self.resolve(history=history)
        self.assertGreater(stats["mean_history_weight"], .45)
        self.assertGreater(result[20, 20, 1], self.rgb[20, 20, 1])

    def test_reject_invalid_shapes_values_and_state(self):
        for image in (self.rgb.astype('u1'), self.rgb[..., 0], -self.rgb, self.rgb * np.nan):
            with self.assertRaises(ValueError):
                self.resolve(image)
        for options in (dict(jitter=(.5, 0.)), dict(jitter=(0., np.inf)),
                        dict(motion=self.rgb), dict(projected_depth=self.flow),
                        dict(normals=self.z), dict(history=object()), dict(strength=False),
                        dict(strength=np.nan), dict(strength=1.2), dict(reset=1)):
            with self.subTest(key=next(iter(options))), self.assertRaises((ValueError, TypeError)):
                self.resolve(**options)
        with self.assertRaises(ValueError):
            temporal_antialias(self.rgb, self.z, self.z)
