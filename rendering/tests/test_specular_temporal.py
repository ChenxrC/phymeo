"""Regression contracts for linear-HDR specular reprojection."""
import unittest

try:
    import numpy as np
    from phymeo_rendering.specular_temporal import SpecularFrame, SpecularNeighbor, denoise_specular
except ModuleNotFoundError as exc:
    if exc.name not in ("numpy", "cv2"):
        raise
    np = None


@unittest.skipIf(np is None, "requires the temporal rendering extra")
class SpecularTemporalTests(unittest.TestCase):
    def setUp(self):
        self.h, self.w = 48, 72
        self.zero = np.zeros((self.h, self.w, 2), np.float32)

    def frame(self, values, *, shot=0, depth=2., ids=None, normal=(0., 0., 1.), roughness=.3):
        shape = (self.h, self.w)
        spec = np.broadcast_to(np.asarray(values, np.float32), (*shape, 3)).copy()
        return SpecularFrame(spec + np.float32([2, .25, .5]), spec,
                             np.broadcast_to(depth, shape), np.broadcast_to(normal, (*shape, 3)),
                             np.broadcast_to(roughness, shape), ids, shot)

    def test_hdr_reduces_seed_noise_and_preserves_all_other_light(self):
        rng = np.random.default_rng(123)
        shape = (self.h, self.w, 1)
        frames = [self.frame(8 + rng.normal(0, .7, shape)) for _ in range(3)]
        raw = frames[1].specular.copy()
        result = denoise_specular(frames[1], [SpecularNeighbor(frames[i], self.zero) for i in (0, 2)],
                                  estimate_reflection_motion=False)
        self.assertGreater(result.specular.min(), 1.)
        self.assertLess(result.specular.std(), .72*raw.std())
        np.testing.assert_array_equal(frames[1].specular, raw)
        np.testing.assert_allclose(result.beauty-result.specular,
                                   frames[1].beauty-frames[1].specular, atol=2e-6)
        self.assertGreater(result.history_weight.mean(), .55)
        self.assertIsNot(result.beauty, frames[1].beauty)

    def test_sliding_reflection_uses_independent_motion(self):
        yy, xx = np.mgrid[:self.h, :self.w]
        def light(center):
            return (.4 + 12*np.exp(-((xx-center)**2/12+(yy-24)**2/24)))[...,None]
        now = self.frame(light(36))
        prev = self.frame(light(32))
        reflection = self.zero.copy()
        reflection[...,0] = -4
        result = denoise_specular(now, [SpecularNeighbor(prev, self.zero, reflection)])
        np.testing.assert_allclose(result.specular, now.specular, atol=1e-5)
        self.assertGreater(result.history_weight[24,36], .4)
        inferred = denoise_specular(now, [SpecularNeighbor(prev,self.zero)])
        self.assertEqual(int(inferred.specular[24,:,0].argmax()),36)
        self.assertLess(abs(inferred.specular[24,36,0]-now.specular[24,36,0]), .5)

    def test_signed_scene_linear_channels_are_not_clipped_to_the_current_sample(self):
        now, prev = self.frame([-1.,2.,1.]), self.frame([-1.2,2.,1.])
        result = denoise_specular(now,[SpecularNeighbor(prev,self.zero)],estimate_reflection_motion=False)
        self.assertLess(result.specular[16,16,0], -1.)
        self.assertGreater(result.specular[16,16,0], -1.2)
        np.testing.assert_allclose(result.beauty-result.specular,now.beauty-now.specular,atol=1e-6)

    def test_disocclusion_frame_boundaries_invalid_motion_and_cuts(self):
        now = self.frame(3.)
        for other in (self.frame(4.,depth=7.), self.frame(4.,normal=(0,1,0)),
                      self.frame(4.,roughness=.9), self.frame(4.,shot=1)):
            out = denoise_specular(now,[SpecularNeighbor(other,self.zero)],estimate_reflection_motion=False)
            np.testing.assert_array_equal(out.beauty,now.beauty)
            self.assertEqual(out.history_weight.max(),0.)
        bad = self.zero.copy()
        bad[:,::2,0] = np.nan
        bad[:,1::2,1] = 1e10
        for rec in (SpecularNeighbor(self.frame(3.1),bad), SpecularNeighbor(self.frame(3.1),self.zero,reverse_motion=self.zero+3)):
            out = denoise_specular(now,[rec],estimate_reflection_motion=False)
            self.assertEqual(out.history_weight.max(),0.)
            np.testing.assert_array_equal(out.specular,now.specular)

    def test_subpixel_sample_does_not_mix_material_ids(self):
        ids = np.zeros((self.h,self.w),np.uint32)
        ids[:,30:] = 2**29+1
        now, prev = self.frame(5.,ids=ids), self.frame(4.8,ids=ids)
        move = self.zero.copy()
        move[...,0] = .25
        out = denoise_specular(now,[SpecularNeighbor(prev,move)],estimate_reflection_motion=False)
        self.assertGreater(out.history_weight[20,28],.2)
        self.assertEqual(out.history_weight[20,29],0.)
        self.assertEqual(out.history_weight[20,-1],0.)

    def test_reprojects_depth_in_other_camera_and_bypasses_strength_zero(self):
        now, prev = self.frame(4.),self.frame(4.1,depth=3.)
        rec = SpecularNeighbor(prev,self.zero,projected_depth=prev.depth)
        out = denoise_specular(now,[rec],estimate_reflection_motion=False)
        self.assertGreater(out.history_weight.min(),.4)
        for args in (dict(neighbors=[], strength=1.), dict(neighbors=[rec], strength=0.)):
            bypass = denoise_specular(now,**args)
            np.testing.assert_array_equal(bypass.beauty,now.beauty)

    def test_malformed_or_missing_guides_are_explicit(self):
        now = self.frame(2.)
        with self.assertRaisesRegex(ValueError,"motion"):
            denoise_specular(now,[SpecularNeighbor(now,np.zeros((3,3)))])
        with self.assertRaisesRegex(ValueError,"roughness"):
            self.frame(2.,roughness=1.1)
        with self.assertRaisesRegex(ValueError,"material IDs"):
            denoise_specular(now,[SpecularNeighbor(self.frame(2.,ids=np.ones((self.h,self.w),np.int32)),self.zero)])
