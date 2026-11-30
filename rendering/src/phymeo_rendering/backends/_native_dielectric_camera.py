"""Independent camera sampling controls and optional fullscreen RGB ABI."""
import ctypes as ct
import hashlib
from . import BackendUnavailableError,UnsupportedRequestError

MAX_PATHS_PER_PIXEL=256
CAMERA_COUNTS=(1,4,16,64)

class DielectricCameraInfo(ct.Structure):
    _fields_=[(name,ct.c_uint32) for name in (
        'camera_abi_version','supported','enabled','camera_samples',
        'fresnel_samples','paths_per_pixel','smooth_normals','filter_mode')]+[(name,ct.c_uint64) for name in (
        'rgb_captures','nominal_camera_rays','nominal_fresnel_path_budget','maximum_ray_query_bound')]

def validate_camera_options(mode,camera_samples,smooth_normals,fresnel_samples):
    if type(camera_samples) is not int:raise TypeError('dielectric_camera_samples must be an integer, not bool')
    if camera_samples not in CAMERA_COUNTS:raise ValueError('dielectric_camera_samples must be 1, 4, 16 or 64')
    if type(smooth_normals) is not bool:raise TypeError('dielectric_smooth_normals must be bool')
    if mode=='none' and (camera_samples!=1 or smooth_normals):
        raise UnsupportedRequestError('camera sampling and smooth normals require dielectric_mode=smooth')
    if camera_samples*fresnel_samples>MAX_PATHS_PER_PIXEL:
        raise UnsupportedRequestError('camera times Fresnel samples exceeds 256 paths per pixel')

def camera_pattern(count,pixel=(0,0),seed=0):
    """Independent host oracle for the shader's jittered square strata."""
    if count not in CAMERA_COUNTS:raise ValueError('unsupported camera sample count')
    def hash32(x):
        x&=0xffffffff;x^=x>>16;x=(x*0x7feb352d)&0xffffffff
        x^=x>>15;x=(x*0x846ca68b)&0xffffffff
        return (x^(x>>16)^0x9e3779b9)&0xffffffff
    columns=int(count**.5)
    base=hash32((pixel[0]^hash32(pixel[1]))^seed)
    values=[]
    for index in range(count):
        state=hash32(base^(index*0x9e3779b9))
        a=hash32(state);b=hash32(a)
        jitter=((a>>9)+.5)/8388608,((b>>9)+.5)/8388608
        values.append(((index%columns+jitter[0])/columns-.5,(index//columns+jitter[1])/columns-.5))
    return tuple(values)

def configure_camera_quality(device,camera_samples,smooth_normals,*,force_fullscreen=False):
    if camera_samples==1 and not smooth_normals and not force_fullscreen:return
    try:
        version=device._lib.pr_resident_dielectric_camera_abi_version
        setter=device._lib.pr_resident_set_dielectric_camera_quality
        query=device._lib.pr_resident_dielectric_camera_info
    except AttributeError as error:raise BackendUnavailableError('native dielectric camera-quality ABI unavailable; no fallback') from error
    if ct.sizeof(DielectricCameraInfo)!=64:raise BackendUnavailableError('dielectric camera info ABI layout mismatch')
    version.argtypes=[];version.restype=ct.c_uint32
    if version()!=1:raise BackendUnavailableError('unsupported dielectric camera-quality ABI')
    setter.argtypes=[ct.c_void_p,ct.c_uint32,ct.c_uint32,ct.POINTER(ct.c_uint32),ct.c_size_t,ct.POINTER(ct.c_uint32),ct.c_size_t];setter.restype=ct.c_int
    query.argtypes=[ct.c_void_p,ct.POINTER(DielectricCameraInfo)];query.restype=ct.c_int
    programs=[];hashes={}
    if camera_samples>1 or force_fullscreen:
        slice_size=getattr(device,'_camera_samples_per_submit',0)
        if slice_size:
            if device._lib.pr_resident_set_camera_samples_per_submit(device._handle,slice_size):
                raise BackendUnavailableError(device._error())
            if device._lib.pr_resident_camera_samples_per_submit(device._handle)!=slice_size:
                raise BackendUnavailableError('native camera slice configuration differs from request')
        prefix='resident_rayquery'+('_normal' if device._normal_maps_requested else '')
        feature=('_ggx' if getattr(device,'_microfacet_requested',False) else '')+('_footprint' if getattr(device,'_footprint_requested',False) else '')+('_field' if getattr(device,'_field_filtering_requested',False) else '')
        if getattr(device,'_field_filtering_requested',False) and getattr(device,'_field_sampling_requested','gauss')=='stratified':feature+='_stratified'
        if getattr(device,'_full_footprint_requested',False):feature+='_full'+('_pano' if getattr(device,'_panorama_footprint_requested',False) else '')
        grid=f'_area{device._area_light_grid}' if device._area_light_grid!=2 else ''
        pass_name='camera_sliced' if slice_size else 'camera'
        for stage,name in (('vert','resident_sky.vert.spv'),('frag',f'{prefix}_dielectric{feature}_{pass_name}{grid}.frag.spv')):
            path=device.shader_directory/name
            try:raw=path.read_bytes()
            except OSError as error:raise BackendUnavailableError(f'camera reconstruction shader unavailable: {path}') from error
            if len(raw)<20 or len(raw)%4 or raw[:4]!=b'\x03\x02\x23\x07':raise BackendUnavailableError('invalid camera reconstruction SPIR-V')
            programs.append((ct.c_uint32*(len(raw)//4)).from_buffer_copy(raw));hashes['camera_'+stage]=hashlib.sha256(raw).hexdigest()
    else:programs=[None,None]
    if setter(device._handle,camera_samples,int(smooth_normals),programs[0],ct.sizeof(programs[0]) if programs[0] is not None else 0,
              programs[1],ct.sizeof(programs[1]) if programs[1] is not None else 0):raise BackendUnavailableError(device._error())
    device._dielectric_camera_info_function=query
    device.shader_sha256.update(hashes)
    actual=query_camera_quality(device)
    if actual['camera_samples']!=camera_samples or actual['smooth_normals']!=int(smooth_normals):
        raise BackendUnavailableError('native camera sampling differs from requested configuration')

def query_camera_quality(device):
    query=getattr(device,'_dielectric_camera_info_function',None)
    if query is not None and device._handle:
        value=DielectricCameraInfo()
        if query(device._handle,ct.byref(value)):raise RuntimeError(device._error())
        device._dielectric_camera_info={name:int(getattr(value,name)) for name,_ in DielectricCameraInfo._fields_}
    return dict(device._dielectric_camera_info) if getattr(device,'_dielectric_camera_info',None) is not None else None
