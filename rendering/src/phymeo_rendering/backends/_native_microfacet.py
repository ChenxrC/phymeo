"""Explicit opt-in GGX native support domain and last-draw diagnostics.

This is a bounded single-scatter model, not a smooth approximation or a retry-
until-valid sampler. Parameter/numerical unsupported is fatal; model null is a
zero contribution and its reconstruction/guide weight remains in the mean.
"""
import ctypes as ct
from ..dielectric_microfacet import native_microfacet_supported
from . import BackendUnavailableError,UnsupportedRequestError


class MicrofacetInfo(ct.Structure):
    _fields_=[(n,ct.c_uint32) for n in ('microfacet_abi_version','supported','enabled','valid',
                 'rough_events','null_events','numerical_failure','status_layout_abi')]


def validate_rough_interfaces(bound,materials):
    """Conservative possible strict-stack pairs; no arbitrary glass/glass pair.

    Original and uploaded FP32 values must satisfy the same explicit domain.
    A candidate surrounding medium is possible only if its IOR matches the
    receiver's declared exterior under the existing strict-boundary tolerance.
    """
    media=[materials[i.material_id] for i in bound]
    candidates=[1.]+[m.ior for m in media]
    for m in media:
        if m.roughness==0:continue
        if not native_microfacet_supported(m.roughness,m.ior,m.exterior_ior):
            raise UnsupportedRequestError(f'rough dielectric {m.id!r} requires r in [.02,1], IOR in [1,4], and exact matched or symmetric IOR contrast >=.05 in both request and uploaded FP32')
        outside=ct.c_float(m.exterior_ior).value
        for actual in candidates:
            value=ct.c_float(actual).value
            if abs(value-outside)<=1e-5*max(1.,abs(value),abs(outside)):
                if not native_microfacet_supported(m.roughness,actual,m.ior):
                    raise UnsupportedRequestError(f'rough dielectric {m.id!r} has numerically unsupported possible strict-stack surrounding IOR {actual!r}')


def bind_microfacet(device):
    version=getattr(device._lib,'pr_resident_dielectric_microfacet_abi_version',None)
    query=getattr(device._lib,'pr_resident_dielectric_microfacet_info',None)
    if version is None:query=None
    else:
        version.argtypes=[];version.restype=ct.c_uint32
        if version()!=1:query=None
    if ct.sizeof(MicrofacetInfo)!=32:raise BackendUnavailableError('native microfacet info structure layout mismatch')
    device._microfacet_info_query=query
    if query is not None:
        query.argtypes=[ct.c_void_p,ct.POINTER(MicrofacetInfo)];query.restype=ct.c_int
    if getattr(device,'_microfacet_requested',False) and query is None:
        raise BackendUnavailableError('native GGX microfacet diagnostics ABI1 export unavailable; no fallback')


def query_microfacet(device):
    query=getattr(device,'_microfacet_info_query',None)
    if query is not None and getattr(device,'_handle',None):
        value=MicrofacetInfo()
        if query(device._handle,ct.byref(value)):raise RuntimeError(device._error())
        if value.microfacet_abi_version!=1:raise RuntimeError('unsupported microfacet info ABI')
        result={n:int(getattr(value,n)) for n,_ in MicrofacetInfo._fields_}
        result.update(sampling_shader_abi_version=2 if value.supported else None,counters_valid=bool(value.valid),
            scope='last attempted native RGB draw; failed/unsupported draw counters are invalid',
            reconstruction='all camera/Fresnel samples including model-null remain in the denominator',
            throughput='single-scatter GGX/height-correlated Smith f*abs(cos)/mixture_pdf; radiance eta-squared included once',
            null_semantics='supported sampler with invalid macro-hemisphere direction, zero contribution, no resampling',
            numerical_failure_semantics='fatal2048 unsupported parameter or unrepresentable sample; never converted to null',
            smooth_limit='exact r0 uses original delta transport and original RNG stream',
            optical_normal_scope='dielectric_smooth_normals affects r0 only; nonzero roughness uses geometric Ng, no Ns correction',
            arithmetic='binary64 intermediate assumption with finite measured GPU conformance, not a cross-device proof',
            tir_counter_scope='legacy tir field counts exact delta events; rough microfacet TIR is not separately counted in ABI1',
            shadow='existing straight-line geometric-Fresnel/Beer approximation; no rough-shadow lobe connection or caustics')
        device._microfacet_info=result
    cached=getattr(device,'_microfacet_info',None)
    if cached is None:return None
    return dict(cached,valid=0,counters_valid=False) if not getattr(device,'_handle',None) else dict(cached)
