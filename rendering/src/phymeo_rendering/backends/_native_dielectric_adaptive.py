"""Experimental frozen-pilot allocation; production samples never stop themselves."""
import ctypes as ct
from dataclasses import dataclass
import hashlib,math,statistics
from . import BackendUnavailableError,UnsupportedRequestError

@dataclass(frozen=True)
class DielectricAdaptiveSampling:
    min_batches:int=4
    max_batches:int=16
    pilot_batches:int=4
    exploration_interval:int=4
    absolute_error:float=.005
    relative_error:float=.05
    luminance_floor:float=.05

    def __post_init__(self):
        for name,low,high in (('min_batches',4,64),('max_batches',4,64),('pilot_batches',2,8),('exploration_interval',1,64)):
            value=getattr(self,name)
            if type(value) is not int:raise TypeError(name+' must be a strict integer')
            if not low<=value<=high:raise ValueError(name+' outside supported bounds')
        if self.min_batches>self.max_batches or self.exploration_interval>self.max_batches:
            raise ValueError('adaptive min/interval must not exceed max production batches')
        for name in ('absolute_error','relative_error','luminance_floor'):
            value=getattr(self,name)
            if isinstance(value,bool) or not isinstance(value,(int,float)):raise TypeError(name+' must be numeric')
            try:rounded=ct.c_float(value).value
            except (OverflowError,TypeError):raise ValueError(name+' is not representable in FP32')
            if not math.isfinite(value) or value<0 or not math.isfinite(rounded) or (value>0 and rounded<2**-126):
                raise ValueError(name+' must be finite nonnegative normal FP32 (or zero)')
        if self.luminance_floor<=0 or (self.absolute_error==0 and self.relative_error==0):
            raise ValueError('adaptive luminance floor and at least one error threshold must be positive')
        tolerance=max(ct.c_float(self.absolute_error).value,ct.c_float(self.relative_error).value*ct.c_float(self.luminance_floor).value)
        if not math.isfinite(ct.c_float(tolerance).value) or ct.c_float(tolerance).value<2**-126:
            raise ValueError('adaptive floor tolerance is not finite positive normal FP32')

class AdaptiveSettings(ct.Structure):
    _fields_=[(x,ct.c_uint32) for x in ('min_batches','max_batches','pilot_batches','exploration_interval')]+[(x,ct.c_float) for x in ('absolute_error','relative_error','luminance_floor','reserved')]

_COUNT_NAMES=('pilot_subcaptures','production_subcaptures','pilot_camera_rays','production_camera_rays',
    'pilot_nominal_fresnel_paths','production_nominal_fresnel_paths','pilot_paths','production_paths',
    'pilot_ray_queries','production_ray_queries','pilot_shadow_queries','production_shadow_queries',
    'pilot_wall_ns','production_wall_ns','stats_readbacks','stats_readback_bytes')
class AdaptiveInfo(ct.Structure):
    _fields_=[(x,ct.c_uint32) for x in ('adaptive_abi_version','supported','enabled','valid','width','height',
        'last_active_pixels','production_batches','min_batches','max_batches','pilot_batches','exploration_interval',
        'pilot_ready','record_bytes','flags','reset_calls')]+[(x,ct.c_uint64) for x in _COUNT_NAMES]


def normalize_adaptive(value,*,mode,accumulation,camera_samples,fresnel_samples):
    if value is None or value is False:return None
    if value is True:value=DielectricAdaptiveSampling()
    if not isinstance(value,DielectricAdaptiveSampling):raise TypeError('dielectric_adaptive must be bool, None or DielectricAdaptiveSampling')
    if mode!='smooth' or not accumulation or fresnel_samples<4 or camera_samples*fresnel_samples<32:
        raise UnsupportedRequestError('adaptive sampling requires smooth accumulation, Fresnel>=4 and camera*Fresnel>=32')
    return value


def frozen_allocation(pilot_values,settings):
    """Independent host oracle using supplied pilot batch luminances, not rays."""
    values=tuple(float(x) for x in pilot_values)
    if len(values)!=settings.pilot_batches or any(not math.isfinite(x) or x<0 for x in values):
        raise ValueError('finite nonnegative pilot values matching pilot_batches required')
    mean=math.fsum(values)/len(values);variance=statistics.variance(values)
    tolerance=max(settings.absolute_error,settings.relative_error*max(abs(mean),settings.luminance_floor))
    ratio=math.sqrt(variance)/tolerance
    count=settings.max_batches if ratio>=math.sqrt(settings.max_batches) else math.ceil(ratio*ratio)
    return max(settings.min_batches,min(settings.max_batches,count))


def scheduled_active(actual_count,allocated_count,index,settings):
    if not 0<=index<settings.max_batches:return False
    return actual_count<allocated_count or ((index+1)%settings.exploration_interval==0 and actual_count<settings.max_batches)


def sequence_salt(index,*,pilot):
    if type(index) is not int or not 0<=index<(8 if pilot else 64):raise ValueError('sequence index outside adaptive domain')
    return (((65536 if pilot else 0)+index)*0x9e3779b9)&0xffffffff


def configure_adaptive(device,settings):
    if settings is None:return
    try:
        version=device._lib.pr_resident_dielectric_adaptive_abi_version
        setter=device._lib.pr_resident_set_dielectric_adaptive
        query=device._lib.pr_resident_dielectric_adaptive_info
        read=device._lib.pr_resident_read_dielectric_sampling
    except AttributeError as error:raise BackendUnavailableError('native dielectric adaptive ABI unavailable; no fallback') from error
    version.argtypes=[];version.restype=ct.c_uint32
    if version()!=1 or ct.sizeof(AdaptiveSettings)!=32 or ct.sizeof(AdaptiveInfo)!=192:
        raise BackendUnavailableError('unsupported dielectric adaptive ABI/layout')
    path=device.shader_directory/'resident_dielectric_adaptive.comp.spv'
    try:raw=path.read_bytes()
    except OSError as error:raise BackendUnavailableError('adaptive compute shader missing') from error
    if len(raw)<20 or len(raw)%4 or raw[:4]!=bytes((3,2,35,7)):raise BackendUnavailableError('invalid adaptive compute SPIR-V')
    words=(ct.c_uint32*(len(raw)//4)).from_buffer_copy(raw)
    config=AdaptiveSettings(settings.min_batches,settings.max_batches,settings.pilot_batches,settings.exploration_interval,
        settings.absolute_error,settings.relative_error,settings.luminance_floor,0.)
    setter.argtypes=[ct.c_void_p,ct.POINTER(AdaptiveSettings),ct.POINTER(ct.c_uint32),ct.c_size_t];setter.restype=ct.c_int
    query.argtypes=[ct.c_void_p,ct.POINTER(AdaptiveInfo)];query.restype=ct.c_int
    read.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_size_t];read.restype=ct.c_int
    if setter(device._handle,ct.byref(config),words,len(raw)):raise BackendUnavailableError(device._error())
    device._dielectric_adaptive_query=query;device._dielectric_sampling_read=read
    device.shader_sha256['adaptive_compute']=hashlib.sha256(raw).hexdigest()
    actual=query_adaptive(device)
    if not actual['supported'] or not actual['enabled'] or actual['record_bytes']!=32 or actual['adaptive_abi_version']!=1:
        raise BackendUnavailableError('native adaptive configuration/layout differs from request')
    for name in ('min_batches','max_batches','pilot_batches','exploration_interval'):
        if actual[name]!=getattr(settings,name):raise BackendUnavailableError('native adaptive budget differs from request')



def query_adaptive(device):
    query=getattr(device,'_dielectric_adaptive_query',None)
    if query is not None and device._handle:
        info=AdaptiveInfo()
        if query(device._handle,ct.byref(info)):raise RuntimeError(device._error())
        device._dielectric_adaptive_info={name:int(getattr(info,name)) for name,_ in info._fields_}
    value=getattr(device,'_dielectric_adaptive_info',None)
    return (dict(value,valid=0) if not device._handle else dict(value)) if value is not None else None


def read_sampling(device):
    info=query_adaptive(device)
    if not info or not info['valid'] or not info['production_batches']:
        raise UnsupportedRequestError('sampling statistics require an accepted adaptive production exposure')
    if info['adaptive_abi_version']!=1 or info['record_bytes']!=32 or info['width']<1 or info['height']<1:
        raise BackendUnavailableError('native sampling read ABI/extent mismatch')
    size=info['width']*info['height']*32;output=(ct.c_ubyte*size)()
    if device._dielectric_sampling_read(device._handle,output,size):raise RuntimeError(device._error())
    return dict(width=info['width'],height=info['height'],format='DIELECTRIC_SAMPLING32_LE',data=bytes(output),
        record_stride=32,row_stride=32*info['width'],production_count_offset=0,allocated_count_offset=4,
        pilot_count_offset=8,last_active_offset=12,pilot_mean_offset=16,pilot_m2_offset=20,
        production_mean_offset=24,production_m2_offset=28,
        variance_scope='pilot estimate M2/(pilot_count-1); production moments are diagnostics and do not affect allocation',
        allocation='frozen independent pilot, min/max bounds, deterministic periodic exploration; no guarantee of sampling every rare branch',
        pilot_excluded_from_mean=True,info=info)
