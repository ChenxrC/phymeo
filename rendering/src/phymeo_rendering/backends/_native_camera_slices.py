"""Optional complete camera-sample partitions; physical sample/RNG budgets unchanged."""
import ctypes as ct
from . import BackendUnavailableError,UnsupportedRequestError

def validate_camera_slices(value,*,mode,camera_samples,tile_size,accumulation,guides,adaptive,filtering,field_sampling):
    if type(value) is not int:raise TypeError('dielectric_camera_samples_per_submit must be an integer, not bool')
    if not 0<=value<camera_samples:raise ValueError('camera samples per submit must be zero or shorter than the exposure')
    if value and not(mode=='ggx' and tile_size and accumulation and guides and adaptive is False and filtering=='footprint' and field_sampling=='stratified'):
        raise UnsupportedRequestError('camera slices require tiled GGX, full stratified footprints, accumulation and GUIDE64')
    return value

def camera_sample_ranges(count,size):
    if type(count) is not int or count not in (1,4,16,64) or type(size) is not int or not 0<=size<count:
        raise ValueError('invalid complete camera sample partition')
    return ((0,count),) if size==0 else tuple((begin,min(count,begin+size)) for begin in range(0,count,size))

def bind_camera_slices(device):
    if not getattr(device,'_camera_samples_per_submit',0):return
    lib=device._lib
    version=getattr(lib,'pr_resident_camera_sample_slices_abi_version',None)
    setter=getattr(lib,'pr_resident_set_camera_samples_per_submit',None)
    getter=getattr(lib,'pr_resident_camera_samples_per_submit',None)
    if version is None or setter is None or getter is None:
        raise BackendUnavailableError('native camera-sample slicing ABI unavailable before device creation')
    version.argtypes=[];version.restype=ct.c_uint32
    if version()!=1:raise BackendUnavailableError('unsupported native camera-sample slicing ABI before device creation')
    setter.argtypes=[ct.c_void_p,ct.c_uint32];setter.restype=ct.c_int
    getter.argtypes=[ct.c_void_p];getter.restype=ct.c_uint32
