import ast,ctypes as ct,hashlib,inspect,json,sys,tempfile,textwrap,threading,unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
from phymeo_rendering.backends import BackendUnavailableError,UnsupportedRequestError
from phymeo_rendering.backends.native import NativeBackend,NativeRenderSession
from phymeo_rendering.backends._native_device import NativeDevice
from phymeo_rendering.backends._native_resident import ResidentDevice
from phymeo_rendering.backends._native_stage_timing import TraceInfo,TraceRecord,decode,NOT_CALLED,bind_stage_timing,validate_stage_timing,query_stage_timing

class StageTimingCpu(unittest.TestCase):
    def test_backend_strict_type_and_resident_scope(self):
        for value in (None,0,1,'yes'):
            with self.assertRaises(TypeError):NativeBackend(resident=True,stage_timing=value)
        with self.assertRaises(UnsupportedRequestError):NativeBackend(stage_timing=True)
        with self.assertRaises(UnsupportedRequestError):NativeBackend(resident=True,stage_timing=True,shared_cuda_device=0)
    def test_default_does_not_inject_optional_constructor_keyword(self):
        b=NativeBackend(resident=True)
        with patch('phymeo_rendering.backends.native.ResidentDevice') as cls:
            b._scene_device(SimpleNamespace(materials=(),instances=()))
            self.assertNotIn('stage_timing',cls.call_args.kwargs)
    def test_enabled_plain_resident_does_not_request_cache_or_tiles(self):
        b=NativeBackend(resident=True,stage_timing=True)
        with patch('phymeo_rendering.backends.native.ResidentDevice') as cls:
            b._scene_device(SimpleNamespace(materials=(),instances=()))
            self.assertTrue(cls.call_args.kwargs['stage_timing'])
            self.assertNotIn('pipeline_cache',cls.call_args.kwargs)
            self.assertNotIn('work_schedule',cls.call_args.kwargs)
    @staticmethod
    def old_library():
        names=set()
        for klass in (NativeDevice,ResidentDevice):
            body=ast.parse(textwrap.dedent(inspect.getsource(klass._bind)))
            names.update(n.attr for n in ast.walk(body) if isinstance(n,ast.Attribute) and isinstance(n.value,ast.Name) and n.value.id=='lib' and n.attr.startswith('pr_'))
        return SimpleNamespace(**{n:Mock(return_value=2 if n=='pr_abi_version' else (1 if n=='pr_resident_abi_version' else 0)) for n in names})
    def test_actual_requested_old_dll_constructor_never_creates_device(self):
        lib=self.old_library()
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td);dll=folder/'mock.dll';dll.write_bytes(b'CPU fake; never loaded')
            for suffix in ('vert','frag'):(folder/f'resident.{suffix}.spv').write_bytes(b'\x03\x02\x23\x07'+b'\0'*16)
            with patch('phymeo_rendering.backends._native_device.ct.CDLL',return_value=lib):
                with self.assertRaisesRegex(BackendUnavailableError,'optional stage timing ABI'):
                    ResidentDevice(dll,folder,0,False,stage_timing=True)
            lib.pr_create.assert_not_called();lib.pr_resident_create.assert_not_called()
    def test_actual_default_old_dll_bind_ignores_optional_symbols(self):
        lib=self.old_library()
        with patch.object(NativeDevice,'__init__',return_value=None):
            d=ResidentDevice()
        d._lib=lib
        d._bind()
        self.assertFalse(hasattr(lib,'pr_resident_stage_trace_abi_version'))
    def test_bind_wrong_abi_and_missing_exports(self):
        for lib in (SimpleNamespace(),SimpleNamespace(pr_resident_stage_trace_abi_version=Mock(return_value=2),pr_resident_set_stage_trace=Mock(),pr_resident_stage_trace_info=Mock(),pr_resident_stage_trace_read=Mock())):
            with self.assertRaises(BackendUnavailableError):bind_stage_timing(lib)
    def test_decode_actual_zero_vs_unknown_and_partial_times(self):
        i=TraceInfo(1,1,0,0,128,1,4098);r=TraceRecord();r.phase=2;r.tile_index=3;r.flags=1|2|4|8|16|32|64;r.query_result=1
        value=decode(i,[r]);row=value['records'][0]
        self.assertEqual(row['api_results'],dict(submit_result=0,wait_result=0,query_result=1))
        self.assertIsNone(row['ticks']);self.assertIsNone(row['gpu_total_ns'])
        r.submit_result=r.wait_result=r.query_result=NOT_CALLED;r.flags=1
        self.assertTrue(all(v is None for v in decode(i,[r])['records'][0]['api_results'].values()))
    def test_maximum_has_stage_identity_and_ignores_unmeasured(self):
        i=TraceInfo(1,1,0,0,128,3,4098);rs=[]
        for phase,ns,flag in ((1,2300,256),(2,100,256),(2,99999,0)):
            r=TraceRecord();r.phase=phase;r.tile_index=0xffffffff if phase==1 else 0;r.gpu_total_ns=ns;r.flags=flag;rs.append(r)
        v=decode(i,rs);self.assertEqual(v['completed_gpu_total_ns'],2400);self.assertEqual(v['max_completed_phase'],dict(phase='setup',tile_index=None,gpu_ns=2300))
    def test_capacity_abi_guards(self):
        self.assertEqual((ct.sizeof(TraceInfo),ct.sizeof(TraceRecord)),(64,128))
        for i in (TraceInfo(2,1,0,0,128,0,4098),TraceInfo(1,1,0,0,128,4099,4098)):
            with self.assertRaises(RuntimeError):decode(i,[])
    def test_closed_snapshot_and_sensor_read_do_not_modify_history(self):
        snapshot=dict(enabled=True,records=[{'phase':'whole'}],context_closed=False)
        d=SimpleNamespace(_stage_timing_requested=True,_handle=None,_stage_timing_snapshot=deepcopy(snapshot))
        a=query_stage_timing(d);self.assertTrue(a['context_closed']);a['records'][0]['phase']='changed'
        self.assertEqual(d._stage_timing_snapshot,snapshot)
        self.assertIsNone(query_stage_timing(SimpleNamespace(_stage_timing_requested=False,_lib=object())))
    def test_public_reader_uses_existing_lock_and_returns_detached_snapshot(self):
        owner=object.__new__(NativeRenderSession);owner._lock=threading.RLock()
        owner._delegate=SimpleNamespace(device=SimpleNamespace(_stage_timing_requested=True,_handle=None,_stage_timing_snapshot=dict(enabled=True,records=[],context_closed=False)))
        result=owner.read_stage_timing();self.assertEqual(result,dict(enabled=True,records=[],context_closed=True))
    def test_record_count_bounds_and_native_short_read_preserve_snapshot(self):
        previous={'enabled':True,'records':[{'phase':'whole'}]}
        info=TraceInfo(1,1,1,0,128,4099,4098)
        def get_info(handle,output):
            ct.memmove(output,ct.byref(info),ct.sizeof(info));return 0
        read=Mock(return_value=0)
        d=SimpleNamespace(_stage_timing_requested=True,_handle=123,
            _stage_timing_snapshot=deepcopy(previous),_error=lambda:'stage trace output capacity',
            _lib=SimpleNamespace(pr_resident_stage_trace_info=get_info,pr_resident_stage_trace_read=read))
        with self.assertRaisesRegex(RuntimeError,'ABI/capacity'):
            query_stage_timing(d)
        read.assert_not_called()
        self.assertEqual(d._stage_timing_snapshot,previous)
        info.record_count=2
        read.return_value=-1
        with self.assertRaisesRegex(RuntimeError,'output capacity'):
            query_stage_timing(d)
        self.assertEqual(read.call_args.args[2],2*ct.sizeof(TraceRecord))
        self.assertEqual(d._stage_timing_snapshot,previous)
        # An ABI mismatch must also reject before allocating/reading records.
        read.reset_mock();info.abi_version=2
        with self.assertRaisesRegex(RuntimeError,'ABI/capacity'):
            query_stage_timing(d)
        read.assert_not_called()

if __name__=='__main__':unittest.main(verbosity=2)
