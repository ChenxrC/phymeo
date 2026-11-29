"""Opt-in independent dielectric batches, strict exposure keys and raw/mean ABI."""
import ctypes as ct
from . import BackendUnavailableError,UnsupportedRequestError
from ._native_progressive import ProgressiveHistory

MAX_BATCHES=4096

class DielectricAccumulationInfo(ct.Structure):
    _fields_=[(name,ct.c_uint32) for name in (
        'accumulation_abi_version','supported','enabled','batches','batch_index',
        'max_batches','camera_samples','fresnel_samples')]+[(name,ct.c_uint64) for name in (
        'rgb_captures','reset_calls','raw_readbacks','raw_readback_bytes')]

class DielectricAccumulationHistory(ProgressiveHistory):
    dielectric_accumulation=True
    single_frame=False

    def __init__(self,camera_samples,fresnel_samples):
        super().__init__(0)
        self.camera_samples=camera_samples
        self.fresnel_samples=fresnel_samples
        self.adaptive=None

    def prepare(self,frame,camera,lights=()):
        key=dict(world=frame.key.world_id,epoch=frame.key.epoch,extent=(camera.width,camera.height),
            camera=(camera.id,camera.world_pose,camera.fx_px,camera.fy_px,camera.cx_px,camera.cy_px,camera.near_m,camera.far_m),
            transforms=tuple(sorted((node.node_id,node.world_pose) for node in frame.nodes)),lights=tuple(lights))
        # One video time point is an exposure. Even a revision-only change
        # conservatively starts a new sequence; there is no motion reprojection.
        key['exposure']=(frame.key,frame.time_s)
        reasons=[self.pending] if self.key is None else [name for name in key if key[name]!=self.key[name]]
        if not reasons and self.batches>=(self.adaptive.max_batches if self.adaptive is not None else MAX_BATCHES):
            raise UnsupportedRequestError('dielectric accumulation reached its maximum production batches; reset explicitly')
        return key,reasons

    def diagnostics(self):
        result=dict(enabled=True,mode='independent-dielectric-batches',batches=self.batches,
            batch_index=self.batches-1 if self.batches else None,max_batches=MAX_BATCHES,
            camera_samples_per_batch=self.camera_samples,fresnel_samples_per_camera=self.fresnel_samples,
            primary_samples_per_pixel=self.camera_samples*self.batches,
            nominal_fresnel_path_budget_per_pixel=self.camera_samples*self.fresnel_samples*self.batches,
            reset_count=self.reset_count,last_reset_reasons=list(self.last_reset_reasons),
            space='scene-linear-before-exposure',storage='separate GPU RGBA32F raw batch and running mean',
            display_source='current accumulated mean, exposure/display/sRGB once',
            sequence='seed/pixel/camera stratum/Fresnel path/independent batch index; reset repeats batch zero',
            state_scope='complete frame_key and time_s, camera, extent, node transforms and effective directional lights; static assets/materials/environment immutable per session',
            revision_scope='even revision-only frame_key changes reset; repeated batches must use the same exposure',
            non_rgb='does not advance or replace raw or mean history',temporal_reprojection=False)
        if self.adaptive is not None:
            result.update(max_batches=self.adaptive.max_batches,mode='frozen-pilot-adaptive-production',
                primary_samples_per_pixel=None,nominal_fresnel_path_budget_per_pixel=None,
                effective_samples='per-pixel production_count in read_sampling_stats; pilot excluded',
                nominal_max_primary_samples_per_pixel=self.camera_samples*self.batches)
        return result



def validate_accumulation_option(enabled,mode):
    if type(enabled) is not bool:raise TypeError('dielectric_accumulation must be bool')
    if enabled and mode not in ('smooth','ggx'):
        raise UnsupportedRequestError('dielectric_accumulation requires dielectric_mode=smooth')


def configure_accumulation(device,camera_samples,fresnel_samples):
    try:
        version=device._lib.pr_resident_dielectric_accumulation_abi_version
        setter=device._lib.pr_resident_set_dielectric_accumulation
        query=device._lib.pr_resident_dielectric_accumulation_info
        read=device._lib.pr_resident_read_dielectric_batch
    except AttributeError as error:
        raise BackendUnavailableError('native dielectric accumulation ABI unavailable; no fallback') from error
    version.argtypes=[];version.restype=ct.c_uint32
    if version()!=1 or ct.sizeof(DielectricAccumulationInfo)!=64:
        raise BackendUnavailableError('unsupported dielectric accumulation ABI')
    setter.argtypes=[ct.c_void_p];setter.restype=ct.c_int
    query.argtypes=[ct.c_void_p,ct.POINTER(DielectricAccumulationInfo)];query.restype=ct.c_int
    read.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_size_t];read.restype=ct.c_int
    if setter(device._handle):raise BackendUnavailableError(device._error())
    device._dielectric_accumulation_query=query;device._dielectric_batch_read=read
    actual=query_accumulation(device)
    if not actual['enabled'] or actual['max_batches']!=MAX_BATCHES:
        raise BackendUnavailableError('native dielectric accumulation differs from requested configuration')
    return DielectricAccumulationHistory(camera_samples,fresnel_samples)


def query_accumulation(device):
    query=getattr(device,'_dielectric_accumulation_query',None)
    if query is not None and device._handle:
        value=DielectricAccumulationInfo()
        if query(device._handle,ct.byref(value)):raise RuntimeError(device._error())
        device._dielectric_accumulation_info={name:int(getattr(value,name)) for name,_ in value._fields_}
    value=getattr(device,'_dielectric_accumulation_info',None)
    return dict(value) if value is not None else None
