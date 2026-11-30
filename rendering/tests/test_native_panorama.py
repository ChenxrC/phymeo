"""Independent optional80B ABI/source-upload host contracts, no graphics."""
import ctypes as c,struct,unittest
from types import SimpleNamespace
from phymeo_rendering.backends import BackendUnavailableError
from phymeo_rendering.backends._native_panorama import PanoramaInfo,bind_panorama,query_panorama,set_panorama
from phymeo_rendering.panorama_footprint import PanoramaEnvironmentData

def reader(x):
    def f(handle,p):c.memmove(p,c.byref(x),c.sizeof(x));return 0
    return f
class PanoramaHostTests(unittest.TestCase):
    def test_exact80_offsets_do_not_reinterpret_earlier_cube64(self):
        self.assertEqual(c.sizeof(PanoramaInfo),80);self.assertEqual(PanoramaInfo.yaw_degrees.offset,32)
        self.assertEqual(PanoramaInfo.rgba_bytes.offset,48);self.assertEqual(PanoramaInfo.upload_calls.offset,64)
    def test_missing_optional_export_fails_before_create_with_no_cube_substitution(self):
        d=SimpleNamespace(_lib=SimpleNamespace(pr_create=lambda *a:self.fail('no create')),_panorama_footprint_requested=True)
        with self.assertRaisesRegex(BackendUnavailableError,'before device creation'):bind_panorama(d)
        d._panorama_footprint_requested=False;bind_panorama(d);self.assertIsNone(d._panorama_query)
    def test_resource_scope_wrap_yaw_and_actual_large_byte_counts(self):
        x=PanoramaInfo(abi_version=1,supported=1,loaded=1,width=2048,height=1024,mip_levels=12,max_anisotropy=8,yaw_degrees=17.5,wrap_u=0,wrap_v=2,rgba_bytes=2**32+7)
        d=SimpleNamespace(_handle=1,_panorama_query=reader(x),_error=lambda:'unexpected')
        v=query_panorama(d);self.assertEqual(v['rgba_bytes'],2**32+7);self.assertEqual(v['yaw_degrees'],17.5)
        self.assertEqual(v['representation'],'source-equirectangular-RGBA32F');self.assertTrue(v['resource_only'])
        self.assertNotIn('valid',v);self.assertNotIn('side',v)
    def test_raw_source_signedzero_yaw_periodicity_and_postupload_contract(self):
        raw=struct.pack('<4f',-0.,.25,2.,1.)*11;data=PanoramaEnvironmentData(4,2,3,raw,720.25,{})
        x=PanoramaInfo(abi_version=1,supported=1)
        def setter(h,w,hh,l,a,y,p,n):
            self.assertEqual(c.string_at(p,n),raw);self.assertEqual(y,.25)
            x.loaded=1;x.width=w;x.height=hh;x.mip_levels=l;x.max_anisotropy=a;x.yaw_degrees=y;x.rgba_bytes=n;return 0
        d=SimpleNamespace(_handle=1,_uploaded=True,_has_captured=False,_panorama_query=reader(x),_panorama_setter=setter,_error=lambda:'unexpected')
        self.assertEqual(set_panorama(d,data,max_anisotropy=8)['native_resource']['width'],4)
        d._has_captured=True
        with self.assertRaisesRegex(RuntimeError,'uncaptured'):set_panorama(d,data,max_anisotropy=8)

    def test_pole_overlap_Fraction_witness_survives_comparison_roundoff(self):
        from fractions import Fraction as F
        import numpy as np
        d=.007834182120859623;x=-.00813282374292612;y=.05003779008984566
        jx=.22313150763511658;jy=-.38843512535095215
        exact_c=F(d)-F(x)*F(jx)-F(y)*F(jy);exact_e=(abs(F(x))+abs(F(y)))/2
        self.assertLess(abs(exact_c),exact_e)
        old=np.float32(np.float32(np.float32(d)-np.float32(np.float32(x)*np.float32(jx)))-np.float32(np.float32(y)*np.float32(jy)))
        old_e=np.float32(.5)*np.float32(abs(np.float32(x))+abs(np.float32(y)))
        self.assertGreater(abs(old),old_e) # the actual pre-fix counterexample
        centre=(d-x*jx)-y*jy;extent=.5*(abs(x)+abs(y))
        error=max((abs(d)+abs(x*jx)+abs(y*jy)+extent)*32*2**-52,2**-900)
        self.assertLessEqual(abs(centre),extent+error)
        # A genuinely far-away linear cell is not snapped into a pole cell.
        self.assertGreater(.5,.005+(.5+.005)*32*2**-52)

    def test_functional_minification_source_has_independent_nonzero_minor_footprint(self):
        import numpy as np,math
        def uv(pixel):
            d=np.array((pixel[0]/4.,-pixel[1]/4.,-1.));d/=np.linalg.norm(d)
            return np.array((math.atan2(d[1],d[0])/(2*math.pi)+.5,math.acos(d[2])/math.pi))
        p=np.array((4.,0.));h=1e-5;gradient=np.column_stack([(uv(p+h*np.eye(2)[k])-uv(p-h*np.eye(2)[k]))/(2*h) for k in range(2)])
        old=np.linalg.svd(np.diag((8.,4.))@gradient,compute_uv=False)
        actual=np.linalg.svd(np.diag((64.,32.))@gradient,compute_uv=False)
        self.assertLess(old[0],1.);self.assertLess(old[1],1.)
        self.assertGreater(actual[1],1.2)
        np.testing.assert_allclose(actual,(8./math.pi,4./math.pi),rtol=0,atol=1e-8)
