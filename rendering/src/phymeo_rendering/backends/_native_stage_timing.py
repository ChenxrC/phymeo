"""Optional bounded CPU stage receipts; no renderer or device construction here."""
import ctypes as ct
from copy import deepcopy
from . import BackendUnavailableError,UnsupportedRequestError
NOT_CALLED=(1<<31)-1
FLAGS=dict(record_entered=1,record_done=2,submit_entered=4,submit_done=8,wait_entered=16,wait_done=32,query_entered=64,query_done=128,gpu_time_valid=256,stage_done=512,sample_range_valid=1024)
PHASES={0:'whole',1:'setup',2:'tile',3:'finish',4:'camera_sample_slice'}
class TraceInfo(ct.Structure):
    _fields_=[(x,ct.c_uint32) for x in ('abi_version','enabled','attempt_completed','truncated','record_bytes','record_count','max_records','reserved')]+[(x,ct.c_uint64) for x in ('attempts','batch_index','width','height')]
class TraceRecord(ct.Structure):
    _fields_=[(x,ct.c_uint32) for x in ('phase','tile_index','x','y','width','height','flags','reserved')]+[(x,ct.c_int32) for x in ('submit_result','wait_result','query_result','reserved_result')]+[(x,ct.c_uint64) for x in ('record_ns','submit_ns','wait_ns','query_ns')]+[('ticks',ct.c_uint64*3)]+[(x,ct.c_uint64) for x in ('gpu_render_ns','gpu_copy_ns','gpu_total_ns')]
assert ct.sizeof(TraceInfo)==64 and ct.sizeof(TraceRecord)==128

def decode(info,records):
    if info.abi_version!=1 or info.record_bytes!=128 or info.max_records!=4098:
        raise RuntimeError('unsupported stage trace ABI/capacity')
    if info.record_count>info.max_records or len(records)!=info.record_count:
        raise RuntimeError('stage trace length mismatch')
    rows=[]
    for r in records:
        flags={name:bool(r.flags&bit) for name,bit in FLAGS.items()}
        if r.phase not in PHASES:raise RuntimeError('unknown native stage')
        result={name:(None if getattr(r,name)==NOT_CALLED else int(getattr(r,name))) for name in ('submit_result','wait_result','query_result')}
        rows.append(dict(phase=PHASES[r.phase],tile_index=None if r.tile_index==0xffffffff else r.tile_index,
            scissor=[r.x,r.y,r.width,r.height],flags=flags,api_results=result,
            sample_begin=int(r.reserved) if flags['sample_range_valid'] else None,
            sample_end=int(r.reserved_result) if flags['sample_range_valid'] else None,
            record_ns=r.record_ns if flags['record_entered'] else None,
            submit_ns=r.submit_ns if flags['submit_entered'] else None,
            wait_ns=r.wait_ns if flags['wait_entered'] else None,
            query_ns=r.query_ns if flags['query_entered'] else None,
            ticks=list(r.ticks) if flags['query_done'] else None,
            gpu_render_ns=r.gpu_render_ns if flags['gpu_time_valid'] else None,
            gpu_copy_ns=r.gpu_copy_ns if flags['gpu_time_valid'] else None,
            gpu_total_ns=r.gpu_total_ns if flags['gpu_time_valid'] else None))
    completed=[r for r in rows if r['gpu_total_ns'] is not None]
    maximum=max(completed,key=lambda r:r['gpu_total_ns'],default=None)
    return dict(abi_version=1,enabled=bool(info.enabled),attempt_completed=bool(info.attempt_completed),truncated=bool(info.truncated),
        record_bytes=info.record_bytes,record_count=info.record_count,max_records=info.max_records,
        attempts=info.attempts,batch_index=info.batch_index,extent=[info.width,info.height],records=rows,
        completed_gpu_total_ns=None if info.truncated else sum(r['gpu_total_ns'] for r in completed),completed_gpu_intervals=None if info.truncated else len(completed),
        records_attempted=int(info.reserved) if info.reserved or info.record_count==0 else None,
        omitted_records=max(0,int(info.reserved)-info.record_count) if info.reserved or info.record_count==0 else None,
        retained_gpu_total_ns=sum(r['gpu_total_ns'] for r in completed),retained_gpu_intervals=len(completed),
        max_retained_phase=None if maximum is None else dict(phase=maximum['phase'],tile_index=maximum['tile_index'],gpu_ns=maximum['gpu_total_ns'],**({'sample_begin':maximum['sample_begin'],'sample_end':maximum['sample_end']} if maximum['flags']['sample_range_valid'] else {})),
        max_completed_phase=None if maximum is None or info.truncated else dict(phase=maximum['phase'],tile_index=maximum['tile_index'],gpu_ns=maximum['gpu_total_ns'],**({'sample_begin':maximum['sample_begin'],'sample_end':maximum['sample_end']} if maximum['flags']['sample_range_valid'] else {})),
        timing_aggregation_scope='retained records only; if truncated, complete timing fields are None; full completed-submission totals/maxima remain in resident_work_schedule_info',
        scope='last attempted RGB scheduling path only; attempt_completed means all scheduled submissions returned, not optical acceptance; failed/unmeasured GPU intervals omitted; sensor-only preserves last RGB receipt; read before native context destruction',
        storage='at most 4098 x 128-byte records per context, reused each RGB group; retain first4097 plus latest attempted record on truncation, omit middle records only; rendering work is never skipped')


def validate_stage_timing(enabled,*,resident,shared_cuda_device=None):
    if type(enabled) is not bool:raise TypeError('stage_timing must be bool')
    if enabled and not resident:raise UnsupportedRequestError('stage_timing requires resident=True')
    if enabled and shared_cuda_device is not None:raise UnsupportedRequestError('stage_timing currently profiles host resident captures, not shared device batches')
    return enabled

def bind_stage_timing(lib):
    names=('pr_resident_stage_trace_abi_version','pr_resident_set_stage_trace','pr_resident_stage_trace_info','pr_resident_stage_trace_read')
    if any(not hasattr(lib,n) for n in names):raise BackendUnavailableError('native DLL has no optional stage timing ABI')
    lib.pr_resident_stage_trace_abi_version.argtypes=[];lib.pr_resident_stage_trace_abi_version.restype=ct.c_uint32
    if lib.pr_resident_stage_trace_abi_version()!=1:raise BackendUnavailableError('unsupported native stage timing ABI')
    for name,types in ((names[1],[ct.c_void_p,ct.c_uint32]),(names[2],[ct.c_void_p,ct.POINTER(TraceInfo)]),(names[3],[ct.c_void_p,ct.POINTER(TraceRecord),ct.c_size_t])):
        fn=getattr(lib,name);fn.argtypes=types;fn.restype=ct.c_int

def configure_stage_timing(device):
    if not device._stage_timing_requested:return
    if device._lib.pr_resident_set_stage_trace(device._handle,1):raise RuntimeError(device._error())

def query_stage_timing(device):
    if not getattr(device,'_stage_timing_requested',False):return None
    if device._handle is None:
        saved=getattr(device,'_stage_timing_snapshot',None)
        return None if saved is None else dict(deepcopy(saved),context_closed=True)
    info=TraceInfo()
    if device._lib.pr_resident_stage_trace_info(device._handle,ct.byref(info)):raise RuntimeError(device._error())
    if info.abi_version!=1 or info.record_bytes!=128 or info.max_records!=4098 or info.record_count>4098:
        raise RuntimeError('stage timing ABI/capacity mismatch')
    records=(TraceRecord*info.record_count)()
    if device._lib.pr_resident_stage_trace_read(device._handle,records,ct.sizeof(records)):raise RuntimeError(device._error())
    value=decode(info,records)
    value['context_closed']=False
    value['scope']='last attempted RGB native render submission group; schedule completion is not optical acceptance; no timing for failed/unmeasured GPU intervals; sensor-only retains the prior RGB group; after close this is the last live cached receipt; adaptive pilot groups are superseded by the final production group'
    device._stage_timing_snapshot=deepcopy(value)
    return value
