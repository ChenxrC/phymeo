"""Optional bounded-area GPU submissions; no new reconstruction or sampling."""
import ctypes as ct
from . import BackendUnavailableError, UnsupportedRequestError

class WorkScheduleInfo(ct.Structure):
    _fields_=[(n,ct.c_uint32) for n in ('abi_version','supported','enabled','valid','tile_size','tiles_planned','tiles_completed','last_phase')]+[(n,ct.c_uint64) for n in ('rgb_attempts','rgb_successes','submissions_last','submissions_total','gpu_max_chunk_ns_last','gpu_total_ns_last','timestamp_samples_last','last_failed_tile')]

def resolve_tile_size(value,*,mode,camera_samples,accumulation,filtering):
    fullscreen=camera_samples>1 or accumulation or filtering=='footprint'
    if value is None:return 64 if mode=='ggx' and fullscreen else 0
    if type(value) is not int:raise TypeError('dielectric_tile_size must be None or an integer, not bool')
    if value not in (0,16,32,64,128,256):raise ValueError('dielectric_tile_size must be 0/16/32/64/128/256')
    if value and (mode!='ggx' or not fullscreen):
        raise UnsupportedRequestError('work tiles require existing fullscreen GGX; camera sampling is never changed')
    return value

def tile_rectangles(width,height,size):
    """Independent exact-coverage oracle for absolute row-major scissors."""
    if any(type(x) is not int or x<=0 for x in (width,height,size)):raise ValueError('positive integer tile extent required')
    return tuple((x,y,min(size,width-x),min(size,height-y)) for y in range(0,height,size) for x in range(0,width,size))

def bind_work_schedule(device):
    lib=device._lib;version=getattr(lib,'pr_resident_work_schedule_abi_version',None)
    query=getattr(lib,'pr_resident_work_schedule_info',None);setter=getattr(lib,'pr_resident_set_work_schedule',None)
    if version is not None:
        version.argtypes=[];version.restype=ct.c_uint32
        if version()!=1:query=setter=None
    else:query=setter=None
    if ct.sizeof(WorkScheduleInfo)!=96:raise BackendUnavailableError('work schedule info ABI layout mismatch')
    if getattr(device,'_work_schedule_requested',False) and (query is None or setter is None):
        raise BackendUnavailableError('native work scheduling ABI1 unavailable before device creation; no monolithic fallback')
    minimum=getattr(lib,'pr_resident_work_schedule_min_tile_size',None)
    if minimum is not None:
        minimum.argtypes=[];minimum.restype=ct.c_uint32
        minimum=int(minimum())
    device._work_schedule_minimum_tile_size=minimum
    if getattr(device,'_work_schedule_requested',False) and getattr(device,'_work_schedule_tile_size',0)==16 and minimum!=16:
        raise BackendUnavailableError('native explicit tile16 capability unavailable before device creation; no tile-size fallback')
    device._work_schedule_query=query;device._work_schedule_setter=setter
    if query is not None:query.argtypes=[ct.c_void_p,ct.POINTER(WorkScheduleInfo)];query.restype=ct.c_int
    if setter is not None:setter.argtypes=[ct.c_void_p,ct.c_uint32];setter.restype=ct.c_int

def configure_work_schedule(device,size):
    if not size:return
    if device._work_schedule_setter(device._handle,size):raise RuntimeError(device._error())
    info=query_work_schedule(device)
    if not info or (info['abi_version'],info['supported'],info['enabled'],info['tile_size'])!=(1,1,1,size):
        raise BackendUnavailableError('native work schedule configuration readback mismatch')

def query_work_schedule(device):
    fn=getattr(device,'_work_schedule_query',None)
    if fn is not None and getattr(device,'_handle',None):
        value=WorkScheduleInfo()
        if fn(device._handle,ct.byref(value)):raise RuntimeError(device._error())
        if value.abi_version!=1:raise RuntimeError('unsupported work schedule info ABI')
        out={n:int(getattr(value,n)) for n,_ in WorkScheduleInfo._fields_}
        if getattr(device,'_camera_samples_per_submit',0):
            out['camera_samples_per_submit']=int(device._lib.pr_resident_camera_samples_per_submit(device._handle))
        out.update(minimum_tile_size=getattr(device,'_work_schedule_minimum_tile_size',None),phase={0:'idle',1:'setup',2:'tile',3:'finish',4:'complete'}.get(value.last_phase,'unknown'),
            last_failed_tile=None if value.last_failed_tile==2**64-1 else int(value.last_failed_tile),
            scope='last attempted tiled RGB exposure; completed submissions only for GPU timing; sensor-only retains this receipt',
            sampling='unchanged global viewport/pixel coordinates/RNG/samples; nonoverlapping absolute scissors',
            publication='whole exposure only; status and recovery budgets reset once, HDR mean/display/history advanced once',
            timing='GPU total sums submission intervals excluding CPU gaps; max chunk is separate; pixel area is bounded, execution time is not guaranteed',
            submission_scope='actual successful queue submissions, including a submitted chunk whose fence later fails')
        device._work_schedule_info=out
    out=getattr(device,'_work_schedule_info',None)
    if out is None:return None
    return dict(out,valid=0) if not getattr(device,'_handle',None) else dict(out)
