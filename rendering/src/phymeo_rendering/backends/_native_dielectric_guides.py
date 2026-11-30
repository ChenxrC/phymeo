"""Versioned noisy path guides for the native dielectric RGB transport.

Each 48-byte record is twelve little-endian floats, in top-left image order:
  0:3 linear terminal base color, 3 opaque-terminal coverage;
  4:7 world shading-normal mean, 7 camera-to-terminal path distance (metres);
  8:12 environment / analytic emitter / budget truncation / absorption coverage.

All values use the SAME path/reconstruction weights as the associated RGB batch
or mean. No-surface samples are zero in the first eight fields and remain in
the denominator; zero is missing surface information, not a measured albedo.
Per-sample normals are unit vectors; their final average is NOT normalized.
These guides are noisy and must not be advertised to OIDN as cleanAux.

The terminal is the first opaque hit after any smooth-dielectric delta events.
The existing RGB renderer uses finite-width opaque BRDFs (including its
roughness floor); it does not continue through ideal opaque mirrors. Neither
these guides nor the unchanged pixel-centre sensor IDs add that capability.
"""
import ctypes as ct
from dataclasses import dataclass
import math

from . import BackendUnavailableError, UnsupportedRequestError

GUIDES_ABI = 1
RECORD_BYTES = 48
GUIDES_FORMAT = 'DIELECTRIC_GUIDES48F32_LE'
OUTCOMES = ('environment', 'emitter', 'truncated', 'absorbed')


class DielectricGuidesInfo(ct.Structure):
    _fields_ = [(name, ct.c_uint32) for name in (
        'guides_abi_version', 'supported', 'enabled', 'valid', 'width', 'height',
        'record_bytes', 'flags')] + [(name, ct.c_uint64) for name in (
        'batches', 'camera_samples', 'fresnel_samples', 'rgb_captures')]


def _finite(value, name, *, minimum=0.):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f'{name} must be a finite number')
    try:
        value = float(value)
    except OverflowError as error:
        raise ValueError(f'{name} must be finite') from error
    if not math.isfinite(value) or value < minimum:
        raise ValueError(f'{name} must be finite and >= {minimum}')
    return value


def _vector(value, name, low, high):
    value = tuple(value)
    if len(value) != 3:
        raise ValueError(f'{name} must have three components')
    value = tuple(_finite(v, name, minimum=low) for v in value)
    if any(v > high for v in value):
        raise ValueError(f'{name} component exceeds {high}')
    return value


@dataclass(frozen=True)
class GuideSample:
    """One path's reference terminal event; not an independent ray tracer."""
    outcome: str
    albedo: tuple | None = None
    normal: tuple | None = None
    distance_m: float = 0.

    def record(self):
        distance = _finite(self.distance_m, 'path distance')
        if self.outcome == 'surface':
            if self.albedo is None or self.normal is None:
                raise ValueError('surface sample requires albedo and world normal')
            albedo = _vector(self.albedo, 'albedo', 0., 1.)
            normal = _vector(self.normal, 'normal', -1., 1.)
            if not math.isclose(sum(v*v for v in normal), 1., abs_tol=2e-5):
                raise ValueError('each surface normal must be unit length')
            return (*albedo, 1., *normal, distance, 0., 0., 0., 0.)
        if self.outcome not in OUTCOMES:
            raise ValueError('unknown guide outcome')
        if self.albedo is not None or self.normal is not None:
            raise ValueError('no-surface outcome must not provide surface guides')
        result = [0.] * 12
        result[8 + OUTCOMES.index(self.outcome)] = 1.
        return tuple(result)


def guide_from_path(events):
    """CPU oracle: skip delta boundaries; sum physical segments to terminal.

    Events are (kind, segment_metres, albedo_or_None, normal_or_None). This
    verifies path semantics using supplied events, never sensor IDs or depth.
    """
    distance = 0.
    terminal = None
    for kind, segment, albedo, normal in events:
        if terminal is not None:
            raise ValueError('events after terminal hit')
        distance += _finite(segment, 'segment distance')
        if not math.isfinite(distance):
            raise ValueError('path distance overflow')
        if kind == 'delta':
            if albedo is not None or normal is not None:
                raise ValueError('delta interface is not an opaque guide terminal')
            continue
        terminal = GuideSample(kind, albedo, normal, distance)
        terminal.record()
    if terminal is None:
        raise ValueError('path must explicitly end at a terminal or outcome')
    return terminal


def average_guides(samples, weights=None):
    """Independent equal/explicit-weight reference for a batch's 12 fields."""
    samples = tuple(samples)
    weights = (1.,) * len(samples) if weights is None else tuple(weights)
    if not samples or len(weights) != len(samples):
        raise ValueError('nonempty samples and matching weights required')
    weights = tuple(_finite(w, 'sample weight') for w in weights)
    scale = max(weights)
    if scale == 0.:
        raise ValueError('positive total sample weight required')
    weights = tuple(w / scale for w in weights)
    total = math.fsum(weights)
    records = tuple(sample.record() for sample in samples)
    return tuple(math.fsum(w * r[i] for w, r in zip(weights, records)) / total
                 for i in range(12))


def weighted_guide_mean(previous, current, current_weight, history_weight):
    """Same per-pixel weighted mean as RGB; reset never inspects stale data."""
    current_weight = _finite(current_weight, 'current weight')
    history_weight = _finite(history_weight, 'history weight')
    if current_weight == 0.:
        raise ValueError('current weight must be positive')
    current = tuple(current)
    if len(current) != 12 or not all(math.isfinite(v) for v in current):
        raise ValueError('current guide record must contain 12 finite values')
    if history_weight == 0.:
        return current
    previous = tuple(previous)
    if len(previous) != 12 or not all(math.isfinite(v) for v in previous):
        raise ValueError('previous guide record must contain 12 finite values')
    ratio = history_weight / current_weight
    blend = 0. if math.isinf(ratio) else 1. / (1. + ratio)
    return tuple(p + (c-p)*blend for p, c in zip(previous, current))


def validate_guides_options(enabled, *, mode, camera_samples, accumulation):
    if type(enabled) is not bool:
        raise TypeError('dielectric_guides must be bool')
    if enabled and (mode not in ('smooth','ggx') or (camera_samples == 1 and not accumulation)):
        raise UnsupportedRequestError('dielectric guides require smooth transport and a unique fullscreen RGB pass (camera_samples>1 or accumulation)')


def configure_guides(device, enabled):
    """Disabled never probes the optional DLL ABI; configure after camera/Q03."""
    if type(enabled) is not bool:
        raise TypeError('dielectric_guides must be bool')
    if not enabled:
        return
    try:
        version = device._lib.pr_resident_dielectric_guides_abi_version
        setter = device._lib.pr_resident_set_dielectric_guides
        query = device._lib.pr_resident_dielectric_guides_info
        read = device._lib.pr_resident_read_dielectric_guides
    except AttributeError as error:
        raise BackendUnavailableError('native dielectric guides ABI unavailable; no fallback') from error
    version.argtypes = []
    version.restype = ct.c_uint32
    if version() != GUIDES_ABI or ct.sizeof(DielectricGuidesInfo) != 64:
        raise BackendUnavailableError('unsupported dielectric guides ABI/layout')
    setter.argtypes = [ct.c_void_p, ct.c_uint32]
    setter.restype = ct.c_int
    query.argtypes = [ct.c_void_p, ct.POINTER(DielectricGuidesInfo)]
    query.restype = ct.c_int
    read.argtypes = [ct.c_void_p, ct.c_uint32, ct.c_void_p, ct.c_size_t]
    read.restype = ct.c_int
    if setter(device._handle, 1):
        raise BackendUnavailableError(device._error())
    device._dielectric_guides_query = query
    device._dielectric_guides_read = read
    actual = query_guides(device)
    expected_abi=2 if getattr(device,'_microfacet_requested',False) else 1
    if not actual['enabled'] or actual['guides_abi_version']!=expected_abi or actual['record_bytes'] != (64 if expected_abi==2 else 48):
        raise BackendUnavailableError('native dielectric guides differ from requested ABI')


def query_guides(device):
    query = getattr(device, '_dielectric_guides_query', None)
    if query is None:
        return None
    if not device._handle:
        raise UnsupportedRequestError('dielectric guides session is closed')
    info = DielectricGuidesInfo()
    if query(device._handle, ct.byref(info)):
        raise RuntimeError(device._error())
    return {name: int(getattr(info, name)) for name, _ in info._fields_}


def guide_frame(data, *, width, height, batches, camera_samples, fresnel_samples, accumulated, guides_abi_version=1):
    """Immutable packed view. Strides allow NumPy/OIDN without core NumPy deps."""
    for name, value in (('width', width), ('height', height), ('batches', batches),
                        ('camera_samples', camera_samples), ('fresnel_samples', fresnel_samples)):
        if type(value) is not int or value < 1:
            raise ValueError(f'{name} must be a positive integer')
    if type(accumulated) is not bool:
        raise TypeError('accumulated must be bool')
    data = bytes(data)
    if guides_abi_version not in (1,2):raise ValueError('unsupported guide frame ABI')
    record_bytes=64 if guides_abi_version==2 else 48
    if len(data) != width * height * record_bytes:
        raise ValueError('guide byte length does not match extent and stride')
    result=dict(width=width, height=height, format=("DIELECTRIC_GUIDES64F32_LE" if guides_abi_version==2 else GUIDES_FORMAT), data=data,
        guides_abi_version=guides_abi_version,
        record_stride=record_bytes, row_stride=width*record_bytes,
        albedo_offset=0, coverage_offset=12, normal_offset=16,
        path_distance_offset=28, outcomes_offset=32, outcome_order=OUTCOMES,
        origin='top-left', normal_space='world', normal_normalized_after_average=False,
        albedo_space='linear base color', distance_unit='metres',
        distance_semantics='camera-to-opaque along physical reflected/refracted segments, zero for no surface; total-path denominator',
        terminal='first opaque terminal after smooth-dielectric delta events; finite-width opaque BRDF, no ideal opaque mirror continuation',
        missing_surface='zero-filled and included in denominator; zero does not assert a physical albedo',
        weighting='same camera/Fresnel/reconstruction and per-batch weights as matching RGB',
        noisy=True, clean_aux=False, sensor_visibility='unchanged pixel-center first boundary',
        accumulated=accumulated, batches=batches if accumulated else 1,
        rgb_history_batches=batches, camera_samples_per_batch=camera_samples,
        fresnel_samples_per_camera=fresnel_samples,
        nominal_fresnel_paths_per_pixel=camera_samples*fresnel_samples*(batches if accumulated else 1))
    if guides_abi_version==2:
        result.update(rough_events_offset=48,null_offset=48,rough_event_order=('null','reserved','reserved','reserved'),
            terminal='first opaque terminal after delta or single-scatter GGX dielectric events; model-null is separate from absorption/truncation',
            closure='coverage + sum(outcomes[env,emitter,truncation,absorption]) + rough_events.null = 1 for accepted active records',
            weighting='camera/path/reconstruction weights, including model-null samples; independent of BSDF throughput')
    return result


def read_guides(device, *, accumulated=True):
    if type(accumulated) is not bool:
        raise TypeError('accumulated must be bool')
    info = query_guides(device)
    if not info or not info['valid'] or not info['batches']:
        raise UnsupportedRequestError('dielectric guides require a matching accepted RGB exposure')
    version=info['guides_abi_version'];record_bytes=info['record_bytes']
    if version not in (1,2) or record_bytes != (64 if version==2 else 48):
        raise BackendUnavailableError('native dielectric guide readback ABI mismatch')
    output = (ct.c_ubyte * (info['width']*info['height']*record_bytes))()
    if device._dielectric_guides_read(device._handle, int(accumulated), output, ct.sizeof(output)):
        raise RuntimeError(device._error())
    return guide_frame(output, width=info['width'], height=info['height'], batches=info['batches'],
                       camera_samples=info['camera_samples'], fresnel_samples=info['fresnel_samples'],
                       accumulated=accumulated,guides_abi_version=version)
