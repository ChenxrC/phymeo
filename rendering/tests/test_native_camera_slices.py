"""Complete host sample partitions and FP32 resume oracle; CPU only."""
import ast,ctypes as ct,inspect,tempfile,textwrap,threading,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import numpy as np
from phymeo_rendering.backends import BackendUnavailableError,UnsupportedRequestError
from phymeo_rendering.backends.native import NativeBackend
from phymeo_rendering.backends._native_device import NativeDevice
from phymeo_rendering.backends._native_resident import ResidentDevice
from phymeo_rendering.backends._native_camera_slices import validate_camera_slices,camera_sample_ranges,bind_camera_slices
from phymeo_rendering.backends._native_stage_timing import TraceInfo,TraceRecord,decode

def h(x):
    x=int(x)&0xffffffff;x^=x>>16;x=x*0x7feb352d&0xffffffff
    x^=x>>15;x=x*0x846ca68b&0xffffffff
    return (x^(x>>16)^0x9e3779b9)&0xffffffff


def payload(count,fresnel,k):
    rng=np.random.default_rng(118531+count*3+fresnel)
    values=np.exp2(rng.uniform(-20,24,(count,3))).astype('<f4')
    values[::3,0]=np.float32(0.)
    contributions=[];trace=[];cost=[]
    seed=19;salt=h(3^0xa511e9b3);pixel=17+35*13
    for i in range(count):
        # A real opaque primary has one 1/C guide, not F copies of it.
        paths=1 if i%5==0 else fresnel
        part=[]
        for f in range(paths):
            record=np.zeros(16,dtype='<f4');weight=np.float32(1./(count*paths));event=(i+f)%7
            if event<=2:
                record[:3]=(rng.random(3)*weight).astype('<f4');record[3]=weight
                n=rng.normal(size=3);n/=np.linalg.norm(n)
                record[4:7]=(n*weight).astype('<f4');record[7]=np.float32(rng.uniform(0,20)*weight)
            elif event<=5:record[8+(event-3)]=weight
            else:record[12]=weight  # model null, never a fabricated black surface
            part.append(record)
            key=h(pixel^seed^(i*0x632be59b)^(f*0x9e3779b9)^(7*0x85ebca6b)^salt^0x4f1bbcdc)
            trace.append((i,f,key,k))
        contributions.append(part);cost.append((paths,paths*k))
    return values,contributions,trace,cost


def continuous(values,contributions):
    mean=np.zeros(3,dtype='<f4');guide=np.zeros(16,dtype='<f4')
    for i,value in enumerate(values):
        for contribution in contributions[i]:guide=np.add(guide,contribution,dtype=np.float32)
        mean=np.add(mean,np.divide(np.subtract(value,mean,dtype=np.float32),np.float32(i+1),dtype=np.float32),dtype=np.float32)
    return mean,guide


class Pixel:
    """Only the per-pixel slice contract, including HOST-owned cursor safety."""
    def __init__(self,count,values,contributions,*,guides=True,adaptive=False,fullscreen=True):
        if count not in (1,4,16,64) or not guides or adaptive or not fullscreen:raise ValueError('unsupported slice profile')
        self.count=count;self.values=values;self.contributions=contributions
        self.cursor=0;self.raw=np.zeros(16,dtype='<f4');self.guide_mean=np.full(16,-123,dtype='<f4')
        self.commits=0;self.published=False;self.cameras=[]
    def step(self,begin,end,history_weight=0):
        # Shader checks extent/range; contiguous cursor is a mandatory host
        # guarantee, not an extra word secretly added to the GPU record.
        if begin!=self.cursor or begin>=end or end>self.count or self.published:raise ValueError('invalid host segment sequence')
        if begin==0:guide=np.zeros(16,dtype='<f4');mean=np.zeros(3,dtype='<f4')
        else:
            guide=self.raw.copy();mean=guide[13:16].copy();guide[13:16]=np.float32(0)
            if not np.isfinite(mean).all() or (mean<0).any():raise ValueError('invalid raw RGB scratch')
        for i in range(begin,end):
            for contribution in self.contributions[i]:guide=np.add(guide,contribution,dtype=np.float32)
            mean=np.add(mean,np.divide(np.subtract(self.values[i],mean,dtype=np.float32),np.float32(i+1),dtype=np.float32),dtype=np.float32)
            self.cameras.append(i)
        self.cursor=end
        if end<self.count:
            guide[13:16]=mean;self.raw=guide.copy()
            return np.zeros(3,dtype='<f4'),False
        self.raw=guide.copy();self.commits+=1;self.published=True
        if history_weight==0:self.guide_mean=guide.copy()
        else:
            blend=np.float32(1./(1.+np.float32(history_weight)))
            self.guide_mean=np.add(self.guide_mean,np.multiply(np.subtract(guide,self.guide_mean,dtype=np.float32),blend,dtype=np.float32),dtype=np.float32)
        return mean.copy(),True


class CameraSliceTests(unittest.TestCase):
    def test_FP32_RGB_and_all16_guide_components_equal_for_split_boundaries(self):
        for count in (1,4,16,64):
            for fresnel in (1,3,8):
                if count*fresnel>256:continue
                for k in (16,64):
                    values,parts,_,_=payload(count,fresnel,k);expected,guide=continuous(values,parts)
                    self.assertAlmostEqual(float(guide[3]+guide[8:12].sum(dtype=np.float32)+guide[12]),1.,delta=2e-4)
                    for step in (1,2,3,4,7,16,63,64):
                        with self.subTest(C=count,F=fresnel,K=k,step=step):
                            p=Pixel(count,values,parts)
                            for start in range(0,count,step):actual,complete=p.step(start,min(count,start+step))
                            self.assertTrue(complete);self.assertEqual(actual.tobytes(),expected.tobytes())
                            self.assertEqual(p.raw.tobytes(),guide.tobytes());self.assertEqual(p.guide_mean.tobytes(),guide.tobytes())
                            self.assertEqual(p.commits,1);self.assertEqual(p.cameras,list(range(count)))
                            self.assertEqual(p.raw[13:16].tobytes(),bytes(12))

    def test_partial_preserves_rough_null_and_prior_history_without_commit(self):
        values,parts,_,_=payload(16,8,64);p=Pixel(16,values,parts)
        untouched=p.guide_mean.tobytes();result,published=p.step(0,4)
        expected,guide=continuous(values[:4],parts[:4])
        self.assertFalse(published);self.assertEqual(result.tobytes(),bytes(12));self.assertEqual(p.commits,0)
        self.assertEqual(p.guide_mean.tobytes(),untouched)
        self.assertEqual(p.raw[:13].tobytes(),guide[:13].tobytes())
        self.assertEqual(p.raw[13:16].tobytes(),expected.tobytes())

    def test_nonzero_history_updated_only_on_final_segment(self):
        values,parts,_,_=payload(16,3,16);expected,guide=continuous(values,parts)
        p=Pixel(16,values,parts);previous=np.linspace(-.2,.4,16,dtype='<f4');previous[13:]=0;p.guide_mean=previous.copy()
        for begin,end in ((0,3),(3,11),(11,16)):
            p.step(begin,end,history_weight=7)
            if end<16:self.assertEqual(p.guide_mean.tobytes(),previous.tobytes())
        wanted=np.add(previous,np.multiply(np.subtract(guide,previous,dtype=np.float32),np.float32(.125),dtype=np.float32),dtype=np.float32)
        self.assertEqual(p.guide_mean.tobytes(),wanted.tobytes());self.assertEqual(p.commits,1)

    def test_gap_repeat_and_out_of_order_host_ranges_reject(self):
        values,parts,_,_=payload(16,8,16)
        for segments in (((1,4),),((0,0),),((0,17),),((0,4),(3,8)),((0,4),(5,8)),((0,16),(0,16))):
            with self.subTest(segments=segments),self.assertRaises(ValueError):
                p=Pixel(16,values,parts)
                for begin,end in segments:p.step(begin,end)

    def test_invalid_profile_and_corrupt_resume_scratch_reject(self):
        values,parts,_,_=payload(16,8,16)
        for options in ({'guides':False},{'adaptive':True},{'fullscreen':False}):
            with self.subTest(options=options),self.assertRaises(ValueError):Pixel(16,values,parts,**options)
        p=Pixel(16,values,parts);p.step(0,4);p.raw[14]=np.float32(np.nan)
        with self.assertRaises(ValueError):p.step(4,8)
        self.assertFalse(p.published);self.assertEqual(p.commits,0)

    def test_global_camera_path_rng_and_K64_fallback_order_are_preserved(self):
        _,_,expected,cost=payload(64,3,64)
        resumed=[item for begin,end in ((0,1),(1,16),(16,63),(63,64)) for item in expected if begin<=item[0]<end]
        self.assertEqual(resumed,expected)
        self.assertEqual(sum(cost[i][1] for begin,end in ((0,16),(16,64)) for i in range(begin,end)),sum(x[1] for x in cost))
        self.assertNotEqual([x[2] for x in expected if x[0]==0],[x[2] for x in expected if x[0]==16])


class CameraSliceHost(unittest.TestCase):
    def options(self,**updates):
        values=dict(mode='ggx',camera_samples=16,tile_size=32,accumulation=True,guides=True,adaptive=False,filtering='footprint',field_sampling='stratified');values.update(updates);return values
    def test_public_strict_range_and_profile(self):
        for x in (True,False,None,1.,'1'):
            with self.assertRaises(TypeError):validate_camera_slices(x,**self.options())
        for x in (-1,16,64):
            with self.assertRaises(ValueError):validate_camera_slices(x,**self.options())
        for option in (dict(mode='smooth'),dict(tile_size=0),dict(accumulation=False),dict(guides=False),dict(adaptive=True),dict(filtering='legacy'),dict(field_sampling='gauss')):
            with self.assertRaises(UnsupportedRequestError):validate_camera_slices(1,**self.options(**option))
        self.assertEqual(validate_camera_slices(3,**self.options()),3)
        self.assertEqual(validate_camera_slices(0,**self.options(mode='none',camera_samples=1,tile_size=0,accumulation=False,guides=False)),0)
    def test_exact_complete_partition_all_counts_and_uneven_tails(self):
        for c in (1,4,16,64):
            for size in range(c):
                ranges=camera_sample_ranges(c,size)
                self.assertEqual([i for begin,end in ranges for i in range(begin,end)],list(range(c)))
                self.assertTrue(all(0<=a<b<=c for a,b in ranges))
        self.assertEqual(camera_sample_ranges(16,3)[-1],(15,16))
    def test_default_zero_does_not_probe_optional_symbols(self):
        bind_camera_slices(SimpleNamespace(_camera_samples_per_submit=0,_lib=object()))
        bind_camera_slices(SimpleNamespace(_lib=object()))
    def test_capability_version_and_symbols_are_strict(self):
        create=Mock()
        for version in (None,0,2):
            values=dict(pr_create=create,pr_resident_set_camera_samples_per_submit=Mock(),pr_resident_camera_samples_per_submit=Mock())
            if version is not None:values['pr_resident_camera_sample_slices_abi_version']=Mock(return_value=version)
            with self.assertRaises(BackendUnavailableError):bind_camera_slices(SimpleNamespace(_camera_samples_per_submit=1,_lib=SimpleNamespace(**values)))
        create.assert_not_called()
        lib=SimpleNamespace(pr_resident_camera_sample_slices_abi_version=Mock(return_value=1),pr_resident_set_camera_samples_per_submit=Mock(),pr_resident_camera_samples_per_submit=Mock())
        bind_camera_slices(SimpleNamespace(_camera_samples_per_submit=4,_lib=lib))
        lib.pr_resident_camera_sample_slices_abi_version.assert_called_once_with()
    def test_actual_old_dll_rejects_slices_before_device_creation(self):
        names=set()
        for klass in (NativeDevice,ResidentDevice):
            body=ast.parse(textwrap.dedent(inspect.getsource(klass._bind)))
            names.update(n.attr for n in ast.walk(body) if isinstance(n,ast.Attribute) and isinstance(n.value,ast.Name) and n.value.id=='lib' and n.attr.startswith('pr_'))
        lib=SimpleNamespace(**{n:Mock(return_value=2 if n=='pr_abi_version' else (1 if n=='pr_resident_abi_version' else 0)) for n in names})
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);dll=root/'fake.dll';dll.write_bytes(b'CPU-only mock')
            for ext in ('vert','frag'):(root/f'resident.{ext}.spv').write_bytes(b'\x03\x02\x23\x07'+b'\0'*16)
            with patch('phymeo_rendering.backends._native_device.ct.CDLL',return_value=lib):
                with self.assertRaisesRegex(BackendUnavailableError,'slicing ABI unavailable before device'):
                    ResidentDevice(dll,root,0,False,camera_samples_per_submit=1)
        lib.pr_create.assert_not_called();lib.pr_resident_create.assert_not_called()
    def test_backend_forwards_only_explicit_slice_and_tile_capability(self):
        b=NativeBackend(resident=True,shadow_mode='ray_query',linear_output=True,dielectric_mode='ggx',dielectric_camera_samples=16,dielectric_samples=8,dielectric_accumulation=True,dielectric_guides=True,texture_filtering='footprint',dielectric_tile_size=16,dielectric_camera_samples_per_submit=3,stage_timing=True)
        with patch('phymeo_rendering.backends.native.RayQueryResidentDevice') as cls:
            b._scene_device(SimpleNamespace(instances=(),materials=()))
            self.assertEqual(cls.call_args.kwargs['work_schedule_tile_size'],16)
            self.assertEqual(cls.call_args.kwargs['camera_samples_per_submit'],3)
            self.assertTrue(cls.call_args.kwargs['stage_timing']);self.assertNotIn('pipeline_cache',cls.call_args.kwargs)
    def test_sample_slice_is_distinct_from_spatial_tile_in_same_ABI(self):
        info=TraceInfo(1,1,1,0,128,1,4098);info.reserved=1
        r=TraceRecord();r.phase=4;r.tile_index=2;r.reserved=3;r.reserved_result=6;r.flags=1024|256;r.gpu_total_ns=17
        v=decode(info,[r]);row=v['records'][0]
        self.assertEqual(row['phase'],'camera_sample_slice');self.assertEqual(row['tile_index'],2)
        self.assertEqual((row['sample_begin'],row['sample_end']),(3,6))
        self.assertEqual(v['max_completed_phase']['sample_begin'],3)
        self.assertEqual((ct.sizeof(TraceInfo),ct.sizeof(TraceRecord)),(64,128))
    def test_truncated_summary_is_honest_about_retained_subset(self):
        info=TraceInfo(1,1,1,1,128,2,4098);info.reserved=8162
        rows=[]
        for phase,ns in ((1,100),(3,20)):
            r=TraceRecord();r.phase=phase;r.flags=256;r.gpu_total_ns=ns;rows.append(r)
        v=decode(info,rows)
        self.assertEqual(v['retained_gpu_total_ns'],120);self.assertIsNone(v['completed_gpu_total_ns']);self.assertIsNone(v['max_completed_phase'])
        self.assertEqual((v['records_attempted'],v['omitted_records']),(8162,8160))

if __name__=='__main__':unittest.main(verbosity=2)
