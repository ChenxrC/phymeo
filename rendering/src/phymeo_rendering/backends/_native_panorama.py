"""Independent optional original-resolution source HDR 2D image ABI."""
import ctypes as ct
import math
from . import BackendUnavailableError,UnsupportedRequestError

class PanoramaInfo(ct.Structure):
    _fields_=[(k,ct.c_uint32) for k in ('abi_version','supported','loaded','width','height','mip_levels','format','max_anisotropy')]+[('yaw_degrees',ct.c_float)]+[(k,ct.c_uint32) for k in ('wrap_u','wrap_v','flags')]+[(k,ct.c_uint64) for k in ('rgba_bytes','image_upload_bytes','upload_calls','reserved')]

def bind_panorama(device):
    if ct.sizeof(PanoramaInfo)!=80:raise BackendUnavailableError('source panorama80 ABI mismatch')
    lib=device._lib;version=getattr(lib,'pr_resident_panorama_abi_version',None);actual=0
    if version is not None:
        version.argtypes=[];version.restype=ct.c_uint32;actual=version()
    query=getattr(lib,'pr_resident_panorama_info',None) if actual==1 else None
    setter=getattr(lib,'pr_resident_set_panorama',None) if actual==1 else None
    if query is not None:query.argtypes=[ct.c_void_p,ct.POINTER(PanoramaInfo)];query.restype=ct.c_int
    if setter is not None:
        setter.argtypes=[ct.c_void_p,ct.c_uint32,ct.c_uint32,ct.c_uint32,ct.c_uint32,ct.c_float,ct.POINTER(ct.c_float),ct.c_size_t];setter.restype=ct.c_int
    device._panorama_query=query;device._panorama_setter=setter
    if getattr(device,'_panorama_footprint_requested',False) and (query is None or setter is None):
        raise BackendUnavailableError('source panorama ABI1 unavailable before device creation; no cube fallback')

def query_panorama(device):
    query=getattr(device,'_panorama_query',None)
    if query is None or not device._handle:return None
    x=PanoramaInfo()
    if query(device._handle,ct.byref(x)):raise RuntimeError(device._error())
    if x.abi_version!=1:raise RuntimeError('unsupported source panorama info ABI')
    result={k:int(getattr(x,k)) for k,_ in PanoramaInfo._fields_ if k not in ('abi_version','reserved','yaw_degrees')}
    result.update(panorama_abi_version=1,panorama_info_bytes=80,footprint_shader_abi_version=2,representation='source-equirectangular-RGBA32F',yaw_degrees=float(x.yaw_degrees),
        resource_only=True,scope='immutable cold resource upload; repeated per-draw snapshots must not be summed',
        addressing='periodic longitude U, clamp-to-edge latitude V; original yaw applied once',
        mip0='original load_environment FP32 RGB including gain, bit-preserved; alpha1, no conversion to cube',
        mips='original continuous bilinear source field, equal-UV box integral; not material GGX convolution',
        fallback='broadest UV1x1 low-frequency approximation; not exact spherical average or exact pixel integral')
    return result

def set_panorama(device,data,*,max_anisotropy):
    from ..panorama_footprint import PanoramaEnvironmentData
    if not isinstance(data,PanoramaEnvironmentData):raise TypeError('source panorama requires PanoramaEnvironmentData')
    if type(max_anisotropy) is not int or max_anisotropy not in (1,2,4,8,16):raise UnsupportedRequestError('source panorama anisotropy invalid')
    if not math.isfinite(data.yaw_degrees):raise UnsupportedRequestError('source panorama yaw must be finite')
    setter=getattr(device,'_panorama_setter',None);info=query_panorama(device)
    if setter is None or not info or not info['supported']:raise BackendUnavailableError('source panorama ABI unavailable; no cube fallback')
    if not device._handle or not device._uploaded or device._has_captured:raise RuntimeError('source panorama requires uncaptured geometry')
    # Float32 rounding can turn the last representable request below360 into360;
    # longitude is periodic, so reduce the actually uploaded value as well.
    yaw=ct.c_float(data.yaw_degrees%360.).value%360.
    rgba=(ct.c_float*(len(data.rgba_f32le)//4)).from_buffer_copy(data.rgba_f32le)
    if setter(device._handle,data.width,data.height,data.mip_levels,max_anisotropy,yaw,rgba,len(data.rgba_f32le)):raise RuntimeError(device._error())
    actual=query_panorama(device)
    if not actual['loaded'] or (actual['width'],actual['height'],actual['mip_levels'],actual['max_anisotropy'],actual['rgba_bytes'],actual['yaw_degrees'])!=(data.width,data.height,data.mip_levels,max_anisotropy,len(data.rgba_f32le),yaw):
        raise RuntimeError('actual source panorama differs from immutable upload')
    return dict(data.diagnostics,native_resource=actual)
