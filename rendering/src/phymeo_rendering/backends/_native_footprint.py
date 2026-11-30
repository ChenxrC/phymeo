"""Optional full-footprint layout5 diagnostics and independent ordinary cube."""
import ctypes as ct
import struct
from . import BackendUnavailableError,UnsupportedRequestError

COUNTS=('rough_interfaces','rough_latent_evaluations','rough_fallbacks','field_k4','field_k16','field_k64','field_full_period','environment_calls','environment_taps','environment_fallbacks','rough_jvp_evaluations')
_RAW=COUNTS[:-1]+('max_environment_lod_bits','rough_jvp_evaluations')
class FootprintInfo(ct.Structure):
    _fields_=[(k,ct.c_uint32) for k in ('abi_version','supported','enabled','valid','status_layout_abi','field_samples','max_anisotropy','flags')]+[(k,ct.c_uint64) for k in _RAW]
class PixelEnvironmentInfo(ct.Structure):
    _fields_=[(k,ct.c_uint32) for k in ('abi_version','supported','loaded','side','mip_levels','format','flags','max_anisotropy')]+[(k,ct.c_uint64) for k in ('rgba_bytes','image_upload_bytes','upload_calls','reserved')]

def bind_footprint(device):
    if (ct.sizeof(FootprintInfo),ct.sizeof(PixelEnvironmentInfo))!=(128,64):raise BackendUnavailableError('footprint structures mismatch')
    lib=device._lib;version=getattr(lib,'pr_resident_footprint_abi_version',None)
    actual=0
    if version is not None:
        version.argtypes=[];version.restype=ct.c_uint32;actual=version()
    for attr,name,typ in (('_footprint_query','pr_resident_footprint_info',FootprintInfo),('_pixel_environment_query','pr_resident_environment_footprint_info',PixelEnvironmentInfo)):
        query=getattr(lib,name,None) if actual==1 else None
        if query is not None:query.argtypes=[ct.c_void_p,ct.POINTER(typ)];query.restype=ct.c_int
        setattr(device,attr,query)
    setter=getattr(lib,'pr_resident_set_environment_footprint',None) if actual==1 else None
    if setter is not None:
        setter.argtypes=[ct.c_void_p,ct.c_uint32,ct.c_uint32,ct.c_uint32,ct.POINTER(ct.c_float),ct.c_size_t];setter.restype=ct.c_int
    device._pixel_environment_setter=setter
    option=getattr(lib,'pr_resident_set_footprint_options',None) if actual==1 else None
    if option is not None:option.argtypes=[ct.c_void_p,ct.c_uint32,ct.c_uint32];option.restype=ct.c_int
    device._footprint_option_setter=option
    if getattr(device,'_full_footprint_requested',False) and (actual!=1 or setter is None or option is None or device._footprint_query is None or device._pixel_environment_query is None):
        raise BackendUnavailableError('full-footprint ABI1 unavailable before device creation; no fallback')

def query_footprint(device):
    query=getattr(device,'_footprint_query',None)
    if query is None or not device._handle:return None
    x=FootprintInfo()
    if query(device._handle,ct.byref(x)):raise RuntimeError(device._error())
    if x.abi_version!=1:raise RuntimeError('unsupported footprint info ABI')
    valid=bool(x.supported and x.enabled and x.valid)
    fatal=x.flags&0x00ffffff
    counts={k:int(getattr(x,k)) if x.supported else None for k in COUNTS}
    bits=int(x.max_environment_lod_bits) if valid and x.environment_calls else None
    pano=bool(getattr(device,'_panorama_footprint_requested',False))
    return dict(environment_representation='source-equirectangular-RGBA32F' if pano else 'ordinary-cube',footprint_shader_abi_version=2 if pano else 1,footprint_abi_version=1,supported=int(x.supported),enabled=int(x.enabled),valid=int(x.valid),
        status_layout_abi=int(x.status_layout_abi),field_samples=int(x.field_samples),max_anisotropy=int(x.max_anisotropy),
        derivative_method={0:'smooth analytic',1:'same-uniform finite differences',2:'fixed-Ng JVP with finite axis guards'}.get(x.flags>>24,'unknown'),
        fatal_flags=fatal,counter_overflow=bool(fatal&32),counters_valid=valid and fatal==0,counts=counts,
        max_environment_lod_bits=bits,max_environment_lod=struct.unpack('<f',struct.pack('<I',bits))[0] if bits is not None else None,
        scope='last attempted RGB draw; invalid/unsupported counters are not accepted work',
        environment_scope=('source panorama calls/taps only' if pano else 'ordinary pixel-cube calls/taps only')+'; material GGX-prefilter lookups belong to joint-field work and are not included in these two counters',
        counts_units=dict(rough_interfaces='interface calls',rough_latent_evaluations='attempted primal maps, including central JVP primal and guard latent calls; overlaps JVP helper calls',rough_fallbacks='conservative derivative fallbacks',
            field_k4='integrated opaque terminals',field_k16='integrated opaque terminals',field_k64='integrated opaque terminals',field_full_period='subset of field_k64 terminals',
            environment_calls='pixel environment filtering calls',environment_taps=('source panorama' if pano else 'ordinary pixel-cube')+' texture fetches only; excludes material GGX-prefilter and color/normal fetches',environment_fallbacks='broadest-mip filtering calls',rough_jvp_evaluations='JVP helper calls including matched identity and early exits; not independent of primal-map count'),
        maxima_scope='LOD is a maximum, never a summable count; absent when no environment call',
        visibility='material reconstruction reuses the actual geometric visibility; these operations are separate from hardware/software ray queries')

def query_pixel_environment(device):
    query=getattr(device,'_pixel_environment_query',None)
    if query is None or not device._handle:return None
    x=PixelEnvironmentInfo()
    if query(device._handle,ct.byref(x)):raise RuntimeError(device._error())
    if x.abi_version!=1:raise RuntimeError('unsupported pixel environment info ABI')
    result={k:int(getattr(x,k)) for k,_ in PixelEnvironmentInfo._fields_ if k not in ('abi_version','reserved')}
    result.update(pixel_environment_abi_version=1,resource_only=True,scope='immutable/cumulative cold GPU resource upload, not per-draw sampling or visible coverage; do not sum repeated snapshots',
        mip0='public converter prefix, RGBA32F A1, no importance CDF alpha mutation',mips='ordinary face-UV area mips, separate from material GGX prefilter')
    return result

def set_pixel_environment(device,data,*,max_anisotropy):
    from ..environment_footprint import PixelEnvironmentData
    if not isinstance(data,PixelEnvironmentData):raise TypeError('pixel environment requires PixelEnvironmentData')
    if type(max_anisotropy) is not int or max_anisotropy not in (1,2,4,8,16):raise UnsupportedRequestError('pixel environment anisotropy invalid')
    query=query_pixel_environment(device);setter=getattr(device,'_pixel_environment_setter',None)
    if setter is None or not query or not query['supported']:raise BackendUnavailableError('native pixel environment ABI unavailable')
    if not device._handle or not device._uploaded or device._has_captured:raise RuntimeError('pixel environment requires uncaptured resident geometry')
    rgba=(ct.c_float*(len(data.rgba_f32le)//4)).from_buffer_copy(data.rgba_f32le)
    if setter(device._handle,data.side,data.mip_levels,max_anisotropy,rgba,len(data.rgba_f32le)):raise RuntimeError(device._error())
    actual=query_pixel_environment(device)
    if not actual['loaded'] or (actual['side'],actual['mip_levels'],actual['rgba_bytes'],actual['max_anisotropy'])!=(data.side,data.mip_levels,len(data.rgba_f32le),max_anisotropy):
        raise RuntimeError('actual pixel environment differs from uploaded resource')
    return dict(data.diagnostics,native_resource=actual)

def configure_footprint(device,field_samples,max_anisotropy):
    setter=getattr(device,'_footprint_option_setter',None)
    if setter is None:raise BackendUnavailableError('full footprint options ABI unavailable')
    if setter(device._handle,field_samples,max_anisotropy):raise RuntimeError(device._error())
    actual=query_footprint(device)
    if not actual or not actual['enabled'] or (actual['field_samples'],actual['max_anisotropy'])!=(field_samples,max_anisotropy):
        raise RuntimeError('native full footprint options do not match request')
