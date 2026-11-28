"""Explicit single-frame scene-linear storage; reuses GPU batch-zero display."""
import ctypes as ct
import hashlib
from . import BackendUnavailableError
from ._native_progressive import ProgressiveHistory, ProgressiveInfo


class LinearHistory(ProgressiveHistory):
    single_frame = True

    def __init__(self):
        super().__init__(0)
        self.rgb_captures = 0

    def prepare(self, frame, camera, lights=()):
        key, _ = super().prepare(frame, camera, lights)
        key.update(frame_key=frame.key, time_s=frame.time_s)
        return key, ['single_frame']

    def commit(self, key, reasons):
        super().commit(key, reasons)
        self.rgb_captures += 1

    def diagnostics(self):
        return dict(enabled=True,mode='single-frame',space='scene-linear-before-exposure',
                    storage='GPU RGBA32F',retained_rgb_exposure=bool(self.batches),
                    rgb_captures=self.rgb_captures,primary_visibility_samples=1,
                    accumulation=False,display='GPU exposure, display map, IEC sRGB once',
                    scope=('bounded smooth dielectric transport with terminal opaque direct lighting' if getattr(self,'dielectric',False) else 'opaque direct lighting, studio panels and environment; no dielectric transport'))


def configure_linear(device):
    try:
        version=device._lib.pr_resident_linear_output_abi_version
        setter=device._lib.pr_resident_set_linear_output
        query=device._lib.pr_resident_progressive_info
        begin=device._lib.pr_resident_begin_progressive
        reset=device._lib.pr_resident_reset_progressive
        read=device._lib.pr_resident_read_progressive_mean
    except AttributeError as error:
        raise BackendUnavailableError('native linear-output ABI unavailable; no fallback') from error
    version.argtypes=[];version.restype=ct.c_uint32
    if version()!=1:raise BackendUnavailableError('unsupported native linear-output ABI')
    if ct.sizeof(ProgressiveInfo)!=128:raise BackendUnavailableError('linear-output info ABI layout mismatch')
    path=device.shader_directory/'resident_linear.comp.spv'
    try:raw=path.read_bytes()
    except OSError as error:raise BackendUnavailableError(f'linear-output display shader unavailable: {path}') from error
    if len(raw)<20 or len(raw)%4 or raw[:4]!=b'\x03\x02\x23\x07':
        raise BackendUnavailableError('invalid linear-output display SPIR-V')
    words=(ct.c_uint32*(len(raw)//4)).from_buffer_copy(raw)
    setter.argtypes=[ct.c_void_p,ct.POINTER(ct.c_uint32),ct.c_size_t];setter.restype=ct.c_int
    if setter(device._handle,words,len(raw)):raise BackendUnavailableError(device._error())
    for fn,args in ((query,[ct.c_void_p,ct.POINTER(ProgressiveInfo)]),
                    (begin,[ct.c_void_p,ct.c_uint32]),(reset,[ct.c_void_p]),
                    (read,[ct.c_void_p,ct.c_void_p,ct.c_size_t])):
        fn.argtypes=args;fn.restype=ct.c_int
    device._progressive_query=query;device._progressive_begin=begin
    device._progressive_reset=reset;device._progressive_read=read
    device.shader_sha256['linear_display_compute']=hashlib.sha256(raw).hexdigest()
    history=LinearHistory()
    history.dielectric=bool(getattr(device,'_dielectric_requested',False))
    return history
