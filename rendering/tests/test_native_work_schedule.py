import ctypes as ct
from types import SimpleNamespace
from pathlib import Path
import unittest
from unittest.mock import Mock
from phymeo_rendering.backends import BackendUnavailableError,UnsupportedRequestError
from phymeo_rendering.backends._native_work_schedule import WorkScheduleInfo,resolve_tile_size,tile_rectangles,bind_work_schedule,configure_work_schedule

class WorkScheduleHost(unittest.TestCase):
    def resolve(self,v,**kw):
        args=dict(mode='ggx',camera_samples=4,accumulation=False,filtering='legacy');args.update(kw)
        return resolve_tile_size(v,**args)
    def test_auto_preserves_legacy_raster_sampling(self):
        self.assertEqual(self.resolve(None),64)
        self.assertEqual(self.resolve(None,mode='smooth'),0)
        self.assertEqual(self.resolve(None,camera_samples=1),0)
        self.assertEqual(self.resolve(None,camera_samples=1,accumulation=True),64)
        self.assertEqual(self.resolve(None,camera_samples=1,filtering='footprint'),64)
        self.assertEqual(self.resolve(0),0)
    def test_strict_type_and_scope(self):
        for v in (False,True,64.,'64'):
            with self.assertRaises(TypeError):self.resolve(v)
        for v in (-1,1,8,4096):
            with self.assertRaises(ValueError):self.resolve(v)
        for kw in (dict(mode='smooth'),dict(camera_samples=1)):
            with self.assertRaises(UnsupportedRequestError):self.resolve(64,**kw)
    def test_scissor_exact_coverage_no_overlap_or_gap(self):
        for w,h in ((1,1),(1,65),(65,1),(65,35),(127,129),(960,540)):
            for size in (16,32,64,128,256):
                rects=tile_rectangles(w,h,size);seen=bytearray(w*h)
                for x,y,tw,th in rects:
                    self.assertLessEqual(x+tw,w);self.assertLessEqual(y+th,h)
                    for row in range(y,y+th):
                        for col in range(x,x+tw):seen[row*w+col]+=1
                self.assertEqual(seen,bytes([1])*(w*h))
                self.assertEqual(sum(tw*th for _,_,tw,th in rects),w*h)
    def test_abi_exact_offsets(self):
        self.assertEqual(ct.sizeof(WorkScheduleInfo),96)
        self.assertEqual(WorkScheduleInfo.rgb_attempts.offset,32)
        self.assertEqual(WorkScheduleInfo.last_failed_tile.offset,88)
    def test_old_library_requested_fails_before_create(self):
        device=SimpleNamespace(_lib=SimpleNamespace(pr_create=Mock()),_work_schedule_requested=True)
        with self.assertRaisesRegex(BackendUnavailableError,'before device creation'):bind_work_schedule(device)
        device._lib.pr_create.assert_not_called()
    def test_old_library_default_does_not_require_optional_exports(self):
        device=SimpleNamespace(_lib=SimpleNamespace(),_work_schedule_requested=False)
        bind_work_schedule(device);self.assertIsNone(device._work_schedule_query)
        configure_work_schedule(device,0)
    def test_wrong_native_abi_refuses_requested_schedule(self):
        v=Mock(return_value=2);device=SimpleNamespace(_lib=SimpleNamespace(pr_resident_work_schedule_abi_version=v),_work_schedule_requested=True)
        with self.assertRaises(BackendUnavailableError):bind_work_schedule(device)

    def test_synthetic_fault_wrapper_preserves_all_original_helpers_and_entry_bodies(self):
        from test_native_work_schedule_device import last_tile_failure_wrapper
        source=Path(__file__).parents[1]/'src/phymeo_rendering/backends/_shaders/resident.frag'
        original=source.read_text(encoding='utf-8');wrapper=last_tile_failure_wrapper(original)
        prefix=original.replace('void main()', 'void productionMain()')
        self.assertTrue(wrapper.startswith(prefix))
        self.assertEqual(wrapper[len(prefix):].count('productionMain();'),1)
        self.assertIn('u.options.w==1.0 && gl_FragCoord.x>=32.0 && gl_FragCoord.y>=32.0',wrapper[len(prefix):])
        self.assertEqual(wrapper[len(prefix):].count('dielectricFail(2048u)'),1)
    def test_synthetic_wrapper_refuses_unrecognized_entrypoint_shape(self):
        from test_native_work_schedule_device import last_tile_failure_wrapper
        with self.assertRaises(ValueError):last_tile_failure_wrapper('void main(){}')

    def test_sixteen_is_explicit_and_all_previous_sizes_remain_supported(self):
        self.assertEqual(self.resolve(None),64)
        for size in (0,16,32,64,128,256):
            self.assertEqual(self.resolve(size),size)
        self.assertEqual(self.resolve(16,camera_samples=1,accumulation=True),16)
        self.assertEqual(self.resolve(16,camera_samples=1,filtering='footprint'),16)
        for kw in (dict(mode='smooth'),dict(camera_samples=1)):
            with self.assertRaises(UnsupportedRequestError):self.resolve(16,**kw)
        for value in (True,16.,'16'):
            with self.assertRaises(TypeError):self.resolve(value)

    def test_sixteen_odd_extent_has_nine_absolute_tiles_and_eleven_submissions(self):
        expected=((0,0,16,16),(16,0,16,16),(32,0,3,16),
                  (0,16,16,16),(16,16,16,16),(32,16,3,16),
                  (0,32,16,1),(16,32,16,1),(32,32,3,1))
        self.assertEqual(tile_rectangles(35,33,16),expected)
        self.assertEqual(len(expected)+2,11)
        self.assertEqual(sum(w*h for x,y,w,h in expected),35*33)
        self.assertEqual(max(w*h for x,y,w,h in expected),256)

    def test_sixteen_missing_or_wrong_native_capability_refuses_before_create(self):
        for minimum in (None,0,32):
            with self.subTest(minimum=minimum):
                create=Mock();query=Mock();setter=Mock()
                lib=SimpleNamespace(pr_create=create,
                    pr_resident_work_schedule_abi_version=Mock(return_value=1),
                    pr_resident_work_schedule_info=query,pr_resident_set_work_schedule=setter)
                if minimum is not None:lib.pr_resident_work_schedule_min_tile_size=Mock(return_value=minimum)
                device=SimpleNamespace(_lib=lib,_work_schedule_requested=True,_work_schedule_tile_size=16)
                with self.assertRaisesRegex(BackendUnavailableError,'before device creation'):
                    bind_work_schedule(device)
                create.assert_not_called();query.assert_not_called();setter.assert_not_called()

    def test_sixteen_capability_binds_without_creating_a_device(self):
        create=Mock();minimum=Mock(return_value=16);query=Mock();setter=Mock()
        lib=SimpleNamespace(pr_create=create,pr_resident_work_schedule_abi_version=Mock(return_value=1),
            pr_resident_work_schedule_info=query,pr_resident_set_work_schedule=setter,
            pr_resident_work_schedule_min_tile_size=minimum)
        device=SimpleNamespace(_lib=lib,_work_schedule_requested=True,_work_schedule_tile_size=16)
        bind_work_schedule(device)
        self.assertIs(device._work_schedule_query,query);self.assertIs(device._work_schedule_setter,setter)
        minimum.assert_called_once_with();self.assertEqual(minimum.argtypes,[]);self.assertIs(minimum.restype,ct.c_uint32)
        create.assert_not_called();query.assert_not_called();setter.assert_not_called()

    def test_previous_tile_sizes_keep_old_native_capability_compatibility(self):
        for size in (32,64,128,256):
            with self.subTest(size=size):
                create=Mock();query=Mock();setter=Mock()
                lib=SimpleNamespace(pr_create=create,pr_resident_work_schedule_abi_version=Mock(return_value=1),
                    pr_resident_work_schedule_info=query,pr_resident_set_work_schedule=setter)
                device=SimpleNamespace(_lib=lib,_work_schedule_requested=True,_work_schedule_tile_size=size)
                bind_work_schedule(device)
                self.assertIs(device._work_schedule_query,query);self.assertIs(device._work_schedule_setter,setter)
                create.assert_not_called();query.assert_not_called();setter.assert_not_called()
