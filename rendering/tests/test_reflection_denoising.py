"""Paired HDR reflection filtering with temporal visibility and motion."""
import json
import unittest

try:
    import numpy as np
    from phymeo_rendering.reflection_denoising import denoise_reflections
except ModuleNotFoundError as error:
    if error.name not in ("numpy", "cv2"):
        raise
    np = None


@unittest.skipIf(np is None, "requires the temporal rendering extra")
class ReflectionDenoisingTests(unittest.TestCase):
    def setUp(self):
        self.shape = (32, 48)
        self.reference = np.full((*self.shape, 3), 4., dtype=np.float32)
        self.ids = np.full(self.shape, 2**29 + 1, dtype=np.uint32)
        self.depth = np.full(self.shape, 2., dtype=np.float32)
        self.normals = np.broadcast_to([0., 0., 1.], self.reference.shape).copy()
        self.flow = np.zeros((*self.shape, 2), dtype=np.float32)

    def run_filter(self, image, **kwargs):
        return denoise_reflections(self.reference, image, self.ids, self.depth, **kwargs)

    def test_signed_hdr_noise_attenuated_with_energy_per_instance_and_channel(self):
        self.ids[:, 24:] += 1
        noise = np.random.default_rng(25).normal(0., .35, self.reference.shape).astype(np.float32)
        image = self.reference + np.float32([-1., .2, 4.]) + noise
        before = image.copy()
        result, history, stats = self.run_filter(image)
        np.testing.assert_array_equal(image, before)
        self.assertEqual(result.dtype, np.float32)
        self.assertLess(result.std(axis=(0, 1)).max(), .5 * noise.std())
        self.assertGreater(stats["spatial_pixels"], .9 * self.ids.size)
        self.assertEqual(stats["history_pixels"], 0)
        json.dumps(stats)
        self.assertLess(history.specular[..., 0].mean(), -.9)
        self.assertGreater(result[..., 2].mean(), 7.5)
        for label in np.unique(self.ids):
            mask = self.ids == label
            np.testing.assert_allclose(result[mask].sum(axis=0, dtype="f8"),
                                       image[mask].sum(axis=0, dtype="f8"), rtol=2e-7)

    def test_signed_edge_flux_preserves_energy_even_on_dark_channels(self):
        self.reference[:, :24, 0] *= 1.12
        image = self.reference.copy()
        image[:, :24, 0] = 0.
        image[:, 24:, 0] = .001
        out, _, _ = self.run_filter(image, spatial_strength=1.)
        self.assertGreaterEqual(out.min(), 0.)
        np.testing.assert_allclose(image.sum(axis=(0, 1), dtype="f8"),
                                   out.sum(axis=(0, 1), dtype="f8"), rtol=2e-6)

    def test_rare_positive_glint_redistributes_without_clipping_a_rim(self):
        image = self.reference.copy()
        image[10, 20] += 24.
        image[18, 12:28] += 24.
        image[6, 12] += 24.
        self.ids[6, 11] += 1
        rgb, _, _ = self.run_filter(image)
        self.assertLess(rgb[10, 20, 0], .6 * image[10, 20, 0])
        self.assertGreater(rgb[10, 21, 0], self.reference[10, 21, 0])
        np.testing.assert_array_equal(rgb[18], image[18])
        np.testing.assert_allclose(rgb.sum(axis=(0, 1), dtype='f8'),
                                   image.sum(axis=(0, 1), dtype='f8'), rtol=2e-7)
        # At a silhouette, retain the ordinary contrast gate.
        self.assertGreater(rgb[6, 12, 0], rgb[10, 20, 0])

    def test_same_depth_material_boundaries_and_reference_edges(self):
        for guide in ("id", "normal", "roughness", "reference", "depth"):
            with self.subTest(guide=guide):
                self.setUp()
                rough = np.full(self.shape, .35)
                if guide == "id":
                    self.ids[:, 24:] += 1
                if guide == "normal":
                    self.normals[:, 24:] = (0., 1., 0.)
                if guide == "roughness":
                    rough[:, 24:] = .75
                if guide == "reference":
                    self.reference[:, 24:] = 12.
                if guide == "depth":
                    self.depth[:, 24:] = 2.1
                image = self.reference + .25
                image[:, 24:] -= .5
                out, _, _ = self.run_filter(image, normals=self.normals, roughness=rough)
                np.testing.assert_array_equal(out, image)

    def test_invalid_geometry_misses_and_mirrors_unchanged(self):
        data = self.reference.copy()
        data[::2] += .3
        _, history, _ = self.run_filter(data)
        self.ids[0] = 0
        self.depth[1:5] = np.array([np.inf, np.nan, -1., 0.])[:, None]
        self.normals[5] = 0
        rough = np.full(self.shape, .35)
        rough[6] = 0.
        image = data + .1
        out, _, _ = self.run_filter(image, history=history, normals=self.normals, roughness=rough)
        np.testing.assert_array_equal(out[:7], image[:7])
        self.assertFalse(np.array_equal(out[8:], image[8:]))

    def test_history_ownership_cut_and_strength_zero(self):
        first = self.reference + 1.
        output, history, _ = self.run_filter(first)
        first[0] = 1000.
        output[1] = 1000.
        self.ids[2] += 1
        self.depth[3] += 1.
        np.testing.assert_array_equal(history.beauty, self.reference + 1.)
        self.assertNotEqual(self.ids[2, 0], history.material_id[2, 0])
        self.assertNotEqual(self.depth[3, 0], history.depth[3, 0])
        changed = self.reference + .95
        for options in (dict(reset=True), dict(shot="next"), dict(temporal_strength=0.)):
            with self.subTest(options=options):
                out, _, stats = self.run_filter(changed, history=history, **options)
                np.testing.assert_array_equal(out, changed)
                self.assertFalse(stats['history_available'])
        image = self.reference * 1e-6
        out, _, _ = self.run_filter(image, spatial_strength=0., temporal_strength=0.)
        np.testing.assert_array_equal(out, image)

    def test_temporal_reduces_noise_and_rejects_large_illumination_change(self):
        rng = np.random.default_rng(7)
        history = None
        for _ in range(8):
            noisy = self.reference + 1. + rng.normal(0., .12, self.reference.shape).astype('f4')
            out, history, stats = self.run_filter(noisy, history=history, spatial_strength=0.)
        self.assertGreater(stats["mean_history_weight"], .45)
        self.assertLess(out.std(), .70 * noisy.std())
        changed = self.reference + 10.
        out, _, stats = self.run_filter(changed, history=history)
        self.assertEqual(stats['history_pixels'], 0)
        np.testing.assert_array_equal(out, changed)

    def test_fractional_reprojection_and_disocclusion(self):
        self.ids[:, 24:] += 1
        _, history, _ = self.run_filter(self.reference + 1.)
        self.flow[..., 0] = .25
        image = self.reference + .95
        self.depth[1] += 1.
        self.ids[2] += 3
        self.flow[3:6, :, 0] = np.array([np.nan, np.inf, -100.])[:, None]
        self.reference[6] *= 2.
        image[6] = self.reference[6] + .95
        out, _, _ = self.run_filter(image, history=history, motion=self.flow)
        self.assertGreater(out[0, 22, 0], image[0, 22, 0])
        for region in (np.s_[1:7], np.s_[:, 23], np.s_[:, -1]):
            np.testing.assert_array_equal(out[region], image[region])

    def test_motion_correspondence_and_expected_depth(self):
        self.ids[:, 24:] += 1
        _, history, _ = self.run_filter(self.reference + 1.)
        self.ids[:, 24:28] -= 1
        self.depth[:] = 3.
        self.flow[..., 0] = -4.
        image = self.reference + .95
        out, _, _ = self.run_filter(image, history=history, motion=self.flow,
                                    projected_depth=np.full(self.shape, 2.))
        self.assertGreater(out[0, 25, 0], image[0, 25, 0])
        np.testing.assert_array_equal(out[:, :4], image[:, :4])

    def test_history_clipping_and_moving_highlight(self):
        image = self.reference.copy()
        image[8:12] += 10.
        _, history, _ = self.run_filter(image)
        moved = self.reference + .05
        moved[15:19] += 10.
        out, _, _ = self.run_filter(moved, history=history, spatial_strength=0.)
        np.testing.assert_array_equal(out[8:12], moved[8:12])
        np.testing.assert_array_equal(out[15:19], moved[15:19])
        # A compatible previous sample is bounded by local extrema plus margin.
        _, history, _ = self.run_filter(self.reference + 1.3)
        out, _, _ = self.run_filter(self.reference + 1., history=history, temporal_strength=1.)
        self.assertTrue(np.all(out <= self.reference + 1.081))

    def test_no_blur_of_unrelated_details_and_non_multiple_sizes(self):
        shape = (113, 17)
        rng = np.random.default_rng(4)
        base = rng.random((*shape, 3)).astype("f4") * 100.
        ids = np.ones(shape, dtype=np.uint32)
        z = np.ones(shape)
        out, history, _ = denoise_reflections(base, base, ids, z)
        again, _, _ = denoise_reflections(base, base, ids, z, history=history)
        np.testing.assert_array_equal(out, base)
        np.testing.assert_array_equal(again, base)
        for size in ((1, 1), (1, 8), (2, 1)):
            sy, sx = size
            image = base[:sy, :sx]
            small, _, stats = denoise_reflections(image, image, ids[:sy, :sx], z[:sy, :sx], history=history)
            np.testing.assert_array_equal(small, image)
            self.assertFalse(stats['history_available'])

    def test_invalid_inputs(self):
        image = self.reference.copy()
        for options in (dict(temporal_strength=True), dict(spatial_strength=float("nan")),
                        dict(roughness=-.1), dict(roughness=np.ones((1, 1))),
                        dict(motion=np.zeros(self.shape)), dict(projected_depth=image),
                        dict(normals=self.ids), dict(normals=image * np.nan),
                        dict(history=1), dict(reset=1)):
            with self.subTest(options=next(iter(options))), self.assertRaises((ValueError, TypeError)):
                self.run_filter(image, **options)
        for invalid in (image.astype('u1'), image * np.nan, -image, image[..., 0]):
            with self.assertRaises(ValueError):
                self.run_filter(invalid)
        for invalid in (self.depth, self.ids[:, :3], -self.ids.astype('i8')):
            with self.assertRaises(ValueError):
                denoise_reflections(image, image, invalid, self.depth)
