"""Independent native optional-ABI and resource semantics; no graphics runtime."""
import ctypes as c,struct,unittest
from types import SimpleNamespace
from phymeo_rendering.backends import BackendUnavailableError
from phymeo_rendering.backends._native_footprint import (FootprintInfo,PixelEnvironmentInfo,bind_footprint,query_footprint,query_pixel_environment,set_pixel_environment)
from phymeo_rendering.environment_footprint import PixelEnvironmentData

def reader(value):
    def f(handle,target):c.memmove(target,c.byref(value),c.sizeof(value));return 0
    return f

def device(info):return SimpleNamespace(_handle=1,_footprint_query=reader(info),_error=lambda:'unexpected')

class FootprintHostTests(unittest.TestCase):
    def test_status5_info_is_separate_and_offsets_are_exact(self):
        self.assertEqual((c.sizeof(FootprintInfo),c.sizeof(PixelEnvironmentInfo)),(128,64))
        self.assertEqual(FootprintInfo.rough_interfaces.offset,32)
        self.assertEqual(FootprintInfo.max_environment_lod_bits.offset,112)
        self.assertEqual(FootprintInfo.rough_jvp_evaluations.offset,120)
        self.assertEqual(PixelEnvironmentInfo.rgba_bytes.offset,32)

    def test_actual_lod_bits_are_decoded_maximum_not_summable_work(self):
        x=FootprintInfo(abi_version=1,supported=1,enabled=1,valid=1,status_layout_abi=5,field_samples=16,flags=2<<24)
        x.environment_calls=3;x.environment_taps=7;x.max_environment_lod_bits=struct.unpack('<I',struct.pack('<f',4.25))[0]
        x.field_k16=11;x.rough_latent_evaluations=2**32+3
        value=query_footprint(device(x))
        self.assertEqual(value['max_environment_lod'],4.25)
        self.assertNotIn('max_environment_lod_bits',value['counts'])
        self.assertEqual(value['counts']['rough_latent_evaluations'],2**32+3)
        self.assertEqual(value['counts']['field_k16'],11)
        self.assertTrue(value['counters_valid'])
        x.environment_calls=0;self.assertIsNone(query_footprint(device(x))['max_environment_lod'])

    def test_unsupported_is_unknown_and_failed_overflow_cannot_be_counted(self):
        x=FootprintInfo(abi_version=1)
        self.assertTrue(all(v is None for v in query_footprint(device(x))['counts'].values()))
        x.supported=x.enabled=1;x.flags=(2<<24)|32;x.environment_taps=123
        value=query_footprint(device(x))
        self.assertEqual(value['counts']['environment_taps'],123)
        self.assertFalse(value['counters_valid']);self.assertTrue(value['counter_overflow']);self.assertIsNone(value['max_environment_lod'])

    def test_full_mode_missing_exports_rejects_before_any_create(self):
        lib=SimpleNamespace(pr_create=lambda *a:self.fail('must not create'))
        d=SimpleNamespace(_lib=lib,_full_footprint_requested=True)
        with self.assertRaisesRegex(BackendUnavailableError,'before device creation'):bind_footprint(d)
        d._full_footprint_requested=False;bind_footprint(d)
        self.assertIsNone(d._footprint_query)

    def test_pixel_cube_upload_is_raw_A1_resource_not_perdraw_sampling(self):
        raw=struct.pack('<4f',-0.,.25,.5,1.)*30
        data=PixelEnvironmentData(2,2,raw,'{}')
        x=PixelEnvironmentInfo(abi_version=1,supported=1)
        def setter(handle,side,levels,aniso,pointer,bytes_):
            self.assertEqual(c.string_at(pointer,bytes_),raw)
            x.loaded=1;x.side=side;x.mip_levels=levels;x.max_anisotropy=aniso;x.rgba_bytes=bytes_;x.upload_calls=1;return 0
        d=SimpleNamespace(_handle=1,_uploaded=True,_has_captured=False,_pixel_environment_query=reader(x),_pixel_environment_setter=setter,_error=lambda:'unexpected')
        result=set_pixel_environment(d,data,max_anisotropy=8)
        self.assertEqual(result['native_resource']['rgba_bytes'],len(raw))
        self.assertTrue(result['native_resource']['resource_only'])
        self.assertNotIn('valid',query_pixel_environment(d))

if __name__=='__main__':unittest.main()
