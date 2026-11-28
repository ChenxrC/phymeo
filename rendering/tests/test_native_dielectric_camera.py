"""Independent pixel-domain and admission checks for camera reconstruction."""
import ctypes as ct
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from phymeo_rendering.backends import BackendUnavailableError,UnsupportedRequestError
from phymeo_rendering.backends.native import NativeBackend,_NativeDelegate
from phymeo_rendering.outputs import Channel
from phymeo_rendering.pipeline import RenderPath
from phymeo_rendering.backends._native_dielectric_camera import camera_pattern,configure_camera_quality,DielectricCameraInfo
from phymeo_rendering.backends._native_dielectric import ResidentDielectricInfo,dielectric_info

class CameraSamplingContract(unittest.TestCase):
    def test_defaults_are_legacy_and_camera_paths_are_independent(self):
        default=NativeBackend()
        self.assertEqual(default.dielectric_camera_samples,1)
        self.assertFalse(default.dielectric_smooth_normals)
        options=dict(resident=True,shadow_mode='ray_query',linear_output=True,dielectric_mode='smooth')
        for camera,paths in ((4,64),(16,16),(64,4)):
            backend=NativeBackend(**options,dielectric_camera_samples=camera,dielectric_samples=paths)
            self.assertEqual(backend.dielectric_camera_samples*backend.dielectric_samples,256)
        with self.assertRaises(UnsupportedRequestError):NativeBackend(**options,dielectric_camera_samples=64,dielectric_samples=16)

    def test_controls_are_strict_and_not_silently_ignored(self):
        options=dict(resident=True,shadow_mode='ray_query',linear_output=True,dielectric_mode='smooth')
        for value in (True,4.,None,'16'):
            with self.assertRaises(TypeError):NativeBackend(**options,dielectric_camera_samples=value)
        for value in (0,2,8,65):
            with self.assertRaises(ValueError):NativeBackend(**options,dielectric_camera_samples=value)
        for value in (1,None,'yes'):
            with self.assertRaises(TypeError):NativeBackend(**options,dielectric_smooth_normals=value)
        with self.assertRaises(UnsupportedRequestError):NativeBackend(dielectric_camera_samples=4)
        with self.assertRaises(UnsupportedRequestError):NativeBackend(dielectric_smooth_normals=True)

    def test_default_never_probes_optional_camera_abi(self):
        class Untouchable:
            def __getattr__(self,name):raise AssertionError(name)
        self.assertIsNone(configure_camera_quality(Untouchable(),1,False))
        class Old:
            _lib=object()
        with self.assertRaisesRegex(BackendUnavailableError,'camera-quality ABI'):
            configure_camera_quality(Old(),4,False)

    def test_resolution_event_budget_and_sensor_only_admission(self):
        delegate=_NativeDelegate.__new__(_NativeDelegate)
        delegate.limits=dict(max_width=4096,max_height=4096)
        delegate.scene=object();delegate.triangles=0;delegate.exposure=1.;delegate.effective_lights=()
        def request(size,channels):
            return SimpleNamespace(path=RenderPath.RASTER,channels=channels,
                                   camera=SimpleNamespace(width=size,height=size))
        with patch('phymeo_rendering.backends.native._parameters',return_value=None):
            # Legacy delegates need no camera extension state at all.
            self.assertTrue(delegate.supports(request(1024,(Channel.RGB,))))
            delegate.dielectric_info=dict(camera_samples=64,samples_per_pixel=4,max_events=32)
            self.assertTrue(delegate.supports(request(512,(Channel.RGB,))))
            self.assertFalse(delegate.supports(request(1024,(Channel.RGB,))))
            self.assertTrue(delegate.supports(request(1024,(Channel.INSTANCE_ID,))))

    def test_exact_camera_and_reserved_diagnostic_layout(self):
        self.assertEqual(ct.sizeof(DielectricCameraInfo),64)
        self.assertEqual(DielectricCameraInfo.rgb_captures.offset,32)
        self.assertEqual(DielectricCameraInfo.maximum_ray_query_bound.offset,56)
        self.assertEqual(ct.sizeof(ResidentDielectricInfo),128)
        self.assertEqual(ResidentDielectricInfo.normal_fallbacks.offset,108)
        self.assertEqual(ResidentDielectricInfo.spawn_abi_version.offset,44)

    def test_fatal_counters_are_explicitly_invalid(self):
        value=ResidentDielectricInfo();value.dielectric_abi_version=1
        self.assertTrue(dielectric_info(value)['counters_valid'])
        value.spawn_abi_version=1
        self.assertIn('error projection',dielectric_info(value)['reflection_origin_model'])
        value.fatal_flags=32;value.paths=7
        result=dielectric_info(value)
        self.assertFalse(result['counters_valid'])
        self.assertTrue(result['counter_overflow'])
        self.assertIn('may have wrapped',result['counter_overflow_policy'])
        value.fatal_flags=16
        self.assertFalse(dielectric_info(value)['counters_valid'])
        self.assertFalse(dielectric_info(value)['counter_overflow'])

    def test_shared_edge_origin_sidedness_anchor(self):
        # Recorded frame112, camera stratum1, Fresnel path6: the incoming ray
        # is nearly tangent to the OTHER triangle at a real shared edge.
        # Its retreat-only FP32 origin is on the wrong side of that neighbour.
        p=(-.7003124952316284,.1515362560749054,-2.7685883045196533)
        old=(-.700302004814148,.15153366327285767,-2.768580198287964)
        previous_normal=(-.6327206341290481,.2263906459287515,.7405483607323008)
        neighbour_normal=(-.5613134444004886,.20084079195748314,.8028637452402185)
        # The neighbour's measured signed plane value at p, independently
        # computed from the authored FP32 triangle and instance translation.
        side_at_p=4.7345512356120056e-8
        dot=lambda a,b:sum(x*y for x,y in zip(a,b))
        old_side=side_at_p+dot(tuple(a-b for a,b in zip(old,p)),neighbour_normal)
        self.assertGreater(old_side,1e-7)
        # An inward geometric-normal margin separates both planes; moving
        # along the almost tangent incoming ray alone cannot ensure that.
        f32=lambda x:ct.c_float(x).value
        corrected=tuple(f32(x-1e-6*n) for x,n in zip(old,previous_normal))
        corrected_side=side_at_p+dot(tuple(a-b for a,b in zip(corrected,p)),neighbour_normal)
        self.assertLess(corrected_side,-5e-7)
        self.assertGreater(dot(previous_normal,neighbour_normal),.99)

    def test_pixel_coverage_is_stratified_over_entire_pixel(self):
        for count in (4,16,64):
            side=math.isqrt(count)
            points=camera_pattern(count,pixel=(31,19),seed=77)
            cells={(int((x+.5)*side),int((y+.5)*side)) for x,y in points}
            self.assertEqual(cells,{(x,y) for y in range(side) for x in range(side)})
            self.assertTrue(all(-.5<x<.5 and -.5<y<.5 for x,y in points))
            self.assertGreater(max(x for x,y in points)-min(x for x,y in points),.5)
            self.assertEqual(points,camera_pattern(count,pixel=(31,19),seed=77))
            self.assertNotEqual(points,camera_pattern(count,pixel=(31,19),seed=78))

    def test_sampling_area_matches_independent_half_plane_area(self):
        # In [0,1]^2, x+.5y<.6 has exact area integral_0^1(.6-.5y)dy=.35.
        accepted=0;total=0
        for y in range(16):
            for x in range(16):
                for a,b in camera_pattern(64,pixel=(x,y),seed=33):
                    accepted+=(a+.5)+.5*(b+.5)<.6;total+=1
        self.assertAlmostEqual(accepted/total,.35,delta=.004)

if __name__=='__main__':unittest.main()
