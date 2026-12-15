"""Opt-in Vulkan MRT and GPU reconstruction for opaque studio scenes.

Capture returns linear float32 RGBA (A is history weight, not transparency).
The API is separate from the byte-oriented Capture contract. No CPU denoiser,
OpenCV, or optional photographic display transform is used here.
"""
import ctypes as ct
import hashlib
from contextlib import contextmanager
from math import dist, sqrt
from numbers import Real
from threading import Lock

import numpy as np

from .backends import BackendUnavailableError, UnsupportedRequestError
from .backends._native_device import Parameters
from .backends.native import _instance_matrices, _parameters
from .cameras import validate_exposure
from .outputs import Channel
from .photography import StudioRenderer
from .pipeline import CaptureRequest, RenderPath
from .rigid_motion import _snapshot
from .scene import validate_scene_frame


_Floats = ct.POINTER(ct.c_float)
_U32 = ct.c_uint32


_output_lock = Lock()
_active_outputs = set()


@contextmanager
def _reserve_output(out):
    """Protect the same destination even across independent native sessions."""
    if out is None:
        yield
        return
    if type(out) is not np.ndarray or out.dtype != np.float32:
        raise TypeError('out must be a plain numpy.ndarray with native float32 dtype')
    if not (out.flags.owndata and out.flags.c_contiguous and out.flags.aligned and out.flags.writeable):
        raise ValueError('out must own writable, aligned, C-contiguous storage')
    # With views and external storage excluded, each owner has a unique allocation.
    key = id(out)
    with _output_lock:
        if key in _active_outputs:
            raise RuntimeError('out is already in use by another capture')
        _active_outputs.add(key)
    try:
        yield
    finally:
        with _output_lock:
            _active_outputs.remove(key)


class _Code(ct.Structure):
    _fields_ = [('code', ct.POINTER(_U32)), ('bytes', ct.c_size_t)]


class _Settings(ct.Structure):
    _fields_ = [('reset', _U32)] + [(k, ct.c_float) for k in
                                    ('spatial', 'temporal', 'aa', 'jitter_x', 'jitter_y')]


class _Stats(ct.Structure):
    _fields_ = [(k, _U32) for k in ('samples', 'tiles', 'history_used', 'readback_bytes')]


_STAGES = ('scene', 'sky', 'depth', 'surface', 'queue', 'direct', 'glossy', 'intersect',
           'shade', 'gather', 'resolve', 'spatial', 'temporal', 'copy', 'fused', 'span')
_HOST = ('submit', 'wait', 'query', 'hostcopy', 'capture', 'record', 'upload')
_TIMING = ('off', 'total', 'stages')
_REFLECTION_CACHE = ('off', 'temporal', 'hits', 'combined', 'queue_only')
_DIFFUSE_REUSE = {'standard': 0, 'aperture': 2, 'adaptive': 6, 'interleaved': 14}
_CACHE_FIELDS = ('temporal_checks', 'temporal_reuses', 'hit_checks', 'hit_reuses',
                 'rays', 'saved_traversals', 'triangle_hits', 'saved_shades', 'lenses', 'bytes')
_VARIANCE_FIELDS = ('low_variance_jobs', 'high_variance_jobs', 'saved_rays', 'added_rays')
_BUDGET = {'adaptive_glossy': 1, 'adaptive_indirect': 2, 'balanced': 3, 'paired': 7,
           'variance': 15, 'realtime': 31}
_SPECULAR_AA = {'off': 0, 'adaptive': 32}
_REFLECTION_MOTION = {'off': 0, 'diagnostic': 64, 'adaptive': 128}


class _Timing(ct.Structure):
    _fields_ = ([('ns', ct.c_double * len(_STAGES)), ('calls', ct.c_uint64 * len(_STAGES))]
                + [(k, ct.c_double) for k in ('gpu', *_HOST, 'period')]
                + [('bits', _U32), ('mode', _U32), ('submissions', ct.c_uint64), ('stamps', ct.c_uint64)])


def _configure(device, ray_budget, reuse_lighting, ray_scheduling, lighting_resolution, timing, reflection_cache,
               diffuse_scheduling, diffuse_reuse, specular_aa='off', reflection_motion='off'):
    wavefront = ray_scheduling == 'wavefront'
    lib = device._lib
    try:
        setup = lib.pr_resident_lighting_setup
        extra = ()
        if ray_scheduling != 'forward':
            setup = lib.pr_resident_lighting_setup_scheduled
            extra = (device._area_light_grid if ray_budget != 'full' else 0,
                     int(reuse_lighting), {'depth': 1, 'compact': 2,
                                           'wavefront': 4 if lighting_resolution == 'adaptive' else 3}[ray_scheduling])
            if reflection_cache != 'off':
                setup = lib.pr_resident_lighting_setup_cache
                budget = _BUDGET.get(ray_budget, 0) | _SPECULAR_AA[specular_aa] | _REFLECTION_MOTION[reflection_motion]
                extra += (budget, _REFLECTION_CACHE.index(reflection_cache))
                flags = _DIFFUSE_REUSE[diffuse_reuse] | int(diffuse_scheduling == 'split')
                if flags:
                    setup = lib.pr_resident_lighting_setup_diffuse
                    extra += (flags,)
                lib.pr_resident_lighting_cache_info.argtypes = [
                    ct.c_void_p, ct.POINTER(ct.c_uint64), ct.c_size_t]
            elif ray_budget in _BUDGET:
                setup = lib.pr_resident_lighting_setup_budget
                extra += (_BUDGET[ray_budget],)
        elif reuse_lighting:
            setup = lib.pr_resident_lighting_setup_reuse
            extra = (device._area_light_grid if ray_budget == 'adaptive' else 0,)
        elif ray_budget == 'adaptive':
            setup = lib.pr_resident_lighting_setup_adaptive
            extra = (device._area_light_grid,)
        setup.argtypes = [ct.c_void_p, ct.POINTER(_Code), _U32] + [_U32] * len(extra)
        lib.pr_resident_lighting_capture.argtypes = [
            ct.c_void_p, _Floats, _U32, ct.POINTER(Parameters), _U32, _U32, _U32,
            ct.POINTER(_Settings), _Floats, _Floats, ct.c_size_t, ct.POINTER(_Stats)]
        lib.pr_resident_lighting_layers.argtypes = [ct.c_void_p, _Floats, ct.c_size_t]
        if reflection_motion != 'off':
            lib.pr_resident_lighting_reflection_motion.argtypes = [ct.c_void_p, _Floats, ct.c_size_t]
        if timing != 'off':
            lib.pr_resident_lighting_set_timing.argtypes = [ct.c_void_p, _U32]
            lib.pr_resident_lighting_timing.argtypes = [ct.c_void_p, ct.POINTER(_Timing), ct.c_size_t]
    except AttributeError as exc:
        raise BackendUnavailableError('rebuild the native library with GPU lighting support') from exc
    # Wavefront always factors direct GGX response out of the trace.
    # The native push mask separately controls temporal cache access.
    suffix = '_reuse' if reuse_lighting or wavefront else ''
    frag = device._shader_filename('frag').replace('_transport', '_transport_lighting' + suffix)
    temporal = 'lighting_temporal_motion.comp.spv' if reflection_motion != 'off' else 'lighting_temporal.comp.spv'
    names = (frag, 'resident_sky_lighting.frag.spv', f'lighting_accumulate{suffix}.comp.spv',
             'lighting_filter.comp.spv', temporal)
    if ray_scheduling in ('compact', 'wavefront'):
        prefix = frag.split('_footprint_', 1)[0]
        stage = '.cache.comp.spv' if reflection_cache != 'off' else '.wave.comp.spv' if wavefront else '.comp.spv'
        names = (prefix + '_visibility.frag.spv', 'resident_sky_visibility.frag.spv',
                 'lighting_queue_resolve.comp.spv', *names[3:], 'lighting_queue.comp.spv',
                 frag.replace('.frag.spv', stage))
    modules = (_Code * len(names))()
    hashes = {}
    for i, name in enumerate(names):
        path = device.shader_directory / name
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise BackendUnavailableError(f'lighting shader unavailable: {path}') from exc
        if len(data) % 4 or not 20 <= len(data) <= 16 * 1024**2:
            raise BackendUnavailableError(f'invalid lighting module: {name}')
        modules[i] = _Code((_U32 * (len(data) // 4)).from_buffer_copy(data), len(data))
        hashes[name] = hashlib.sha256(data).hexdigest()
    if setup(device._handle, modules, len(modules), *extra):
        raise BackendUnavailableError(device._error())
    if timing != 'off' and lib.pr_resident_lighting_set_timing(device._handle, _TIMING.index(timing)):
        raise BackendUnavailableError(device._error())
    device.shader_sha256.update(hashes)


def _projectors(scene, frame, camera):
    """Map rigid node coordinates to (u*depth, v*depth, depth, 1)."""
    view = _snapshot(scene, frame, camera)['world']
    pinhole = np.array(((camera.fx_px, 0., -camera.cx_px, 0.),
                        (0., -camera.fy_px, -camera.cy_px, 0.),
                        (0., 0., -1., 0.), (0., 0., 0., 1.)))
    nodes = np.asarray([view[str(i.id)] for i in scene.instances], np.float64).reshape(-1, 4, 4)
    return pinhole @ nodes


def _motion(previous, current):
    # GLSL uses column-major matrices. Only 64 bytes per instance cross the bus.
    if previous is None:
        return np.broadcast_to(np.eye(4, dtype=np.float32), current.shape).copy()
    return np.ascontiguousarray((previous @ np.linalg.inv(current)).transpose(0, 2, 1), np.float32)


def _camera_cut(previous, current, projections):
    """Reject abrupt camera changes. Authored cuts should still pass reset=True."""
    if previous.id != current.id:
        return True
    # q and -q describe the same orientation. The dot product is the
    # cosine of half the angle, so this threshold is a 30 degree cut.
    a, b = previous.world_pose, current.world_pose
    if abs(sum(x*y for x, y in zip(a.orientation_xyzw, b.orientation_xyzw))) < .965925826:
        return True
    for f, g, c, d, size in ((previous.fx_px, current.fx_px, previous.cx_px, current.cx_px, current.width),
                             (previous.fy_px, current.fy_px, previous.cy_px, current.cy_px, current.height)):
        if max(f, g) > 1.5*min(f, g) or abs(c-d) > max(1., .4*size):
            return True
    shift = dist(a.position_m, b.position_m)
    if not shift:
        return False
    # Estimate scene scale using rigid node origins in front of the old
    # camera. Avoid a world-unit threshold for millimetre and metre scenes.
    depths = projections[:, 2, 3]
    visible = depths[(depths >= previous.near_m) & (depths <= previous.far_m)]
    scale = np.median(visible) if visible.size else sqrt(previous.near_m*previous.far_m)
    return shift > .5*scale


class GpuLightingRenderer:
    """Open a strict 4x MSAA, ray-query, footprint-filtered studio session.

    The camera sets the output extent. Lighting uses occluded bounce and rough
    specular rays. The default 'full' respects the configured panel grids.
    'adaptive' uses a 2x2 panel grid for diffuse continuations only, retaining
    the primary grid for glossy paths. It requires panel_samples=16 or 64
    and cannot override an already split grid. No automatic fallback.

    reuse_lighting=True lets alternate regions reproject the previous raw
    indirect and reflection samples for one frame. Direct light and visibility
    are updated every frame. Use reset=True on cuts or discontinuities.

    ray_scheduling='depth' shades only depth/stencil winners. 'compact'
    also groups visible ray work on device. 'forward' keeps the original
    single raster sweep. 'wavefront' separates glossy, diffuse intersection
    and hit shading queues. It supports lighting_resolution='adaptive' to
    share incoming diffuse light on smooth 2x2 blocks. Default 'full'
    retains every surface's original sample sequence.

    Wavefront 'balanced' extends 'adaptive' with protected glossy sampling
    and stratified indirect lighting. 'adaptive_glossy' and 'adaptive_indirect'
    enable one of those two changes in isolation. 'paired' extends 'balanced'
    in queue_only mode by splitting the 2x2 area-light grid between two
    lenses for unprotected glossy hits. 'variance' extends 'paired' with
    per-job glossy ray allocation and a matching spatial filter. It requires
    rough_reflection_samples=4 and reflection_cache='queue_only'.
    'realtime' additionally shares primary and secondary quadrature
    across two motion-frame aperture views. With interleaved diffuse
    transport each eligible view uses four first-bounce directions.
    It falls back to variance sampling outside paired motion frames.
    These are approximations.
    specular_aa='adaptive' enables extra shading positions for narrow
    highlights with 'variance' or 'realtime' and standard 4x MSAA sample
    locations. With jitter and color AA it can also retain nominal color
    at nearly stationary seams on the same rigid node. Mixed coverage
    remains ineligible for lobe history. The default 'off' keeps the
    original sampling budget. Spatial filtering in these two ray budgets
    also rejects unsupported indirect peaks independently of specular AA.
    reflection_motion='diagnostic' records reflected motion with the original
    temporal estimator. 'adaptive' uses reflected motion for reconstruction.
    Both require 'variance' or 'realtime'. The default 'off' allocates no
    extra reflection history. See session.read_reflection_motion().
    Use timing='total' or 'stages' for optional GPU timestamps, then call
    session.last_timing() after capture. No extra timing pool is allocated by default.

    With wavefront scheduling and reuse_lighting, reflection_cache can
    revalidate previous-frame reflections as whole packets ('temporal'),
    per hit ('hits') or both ('combined'). For lower VRAM use 'queue_only'
    to compact hit shading without reflection history. These modes share the diffuse
    queue's scratch space and support 1–4 rays per lobe. Defaults to 'off'.

    With that queue enabled, diffuse_scheduling='split' compacts second
    hits before terminal shading. The default 'fused' keeps both in one
    pass. diffuse_reuse='standard' retains the existing reuse policy.
    'aperture' lets lens two share fresh diffuse transport from lens one.
    'adaptive' also accepts nearby matching surfaces and subpixel jitter.
    'interleaved' additionally assigns complementary diffuse angular strata
    to two moving views on low-throughput surfaces (eight directions per
    view, or four with ray_budget='realtime'). All
    three reuse extensions are approximations disabled by temporal=0.
    """

    def __init__(self, *, library_path=None, shader_directory=None, device_index=0,
                 validation=False, studio=None, panel_samples=16, rough_reflection_samples=4,
                 indirect_seed=0, texture_prefilter_sigma=0., texture_max_anisotropy=8,
                 secondary_area_light_grid=None, ray_budget='full', reuse_lighting=False,
                 ray_scheduling='forward', lighting_resolution='full', timing='off', reflection_cache='off',
                 diffuse_scheduling='fused', diffuse_reuse='standard', specular_aa='off', reflection_motion='off'):
        if not isinstance(timing, str) or timing not in _TIMING:
            raise ValueError("timing must be 'off', 'total' or 'stages'")
        self._timing = timing
        if not isinstance(ray_scheduling, str) or ray_scheduling not in ('forward', 'depth', 'compact', 'wavefront'):
            raise ValueError("ray_scheduling must be 'forward', 'depth', 'compact' or 'wavefront'")
        if not isinstance(lighting_resolution, str) or lighting_resolution not in ('full', 'adaptive'):
            raise ValueError("lighting_resolution must be 'full' or 'adaptive'")
        if lighting_resolution == 'adaptive' and ray_scheduling != 'wavefront':
            raise ValueError("adaptive lighting_resolution requires ray_scheduling='wavefront'")
        self._ray_scheduling = ray_scheduling
        self._lighting_resolution = lighting_resolution
        if type(reuse_lighting) is not bool:
            raise TypeError('reuse_lighting must be a bool')
        self._reuse_lighting = reuse_lighting
        if not isinstance(reflection_cache, str) or reflection_cache not in _REFLECTION_CACHE:
            raise ValueError(f'reflection_cache must be one of {_REFLECTION_CACHE}')
        if reflection_cache != 'off' and (ray_scheduling != 'wavefront' or not reuse_lighting):
            raise ValueError("reflection_cache requires ray_scheduling='wavefront' and reuse_lighting=True")
        if reflection_cache != 'off' and rough_reflection_samples is not None and (
                type(rough_reflection_samples) is not int or not 1 <= rough_reflection_samples <= 4):
            raise ValueError("reflection_cache supports 1–4 rough_reflection_samples per lobe")
        self._reflection_cache = reflection_cache
        if not isinstance(diffuse_scheduling, str) or diffuse_scheduling not in ('fused', 'split'):
            raise ValueError("diffuse_scheduling must be 'fused' or 'split'")
        if not isinstance(diffuse_reuse, str) or diffuse_reuse not in _DIFFUSE_REUSE:
            raise ValueError(f'diffuse_reuse must be one of {tuple(_DIFFUSE_REUSE)}')
        if (diffuse_scheduling != 'fused' or diffuse_reuse != 'standard') and reflection_cache == 'off':
            raise ValueError("diffuse scheduling and reuse require wavefront with reflection_cache='queue_only' or a cache mode")
        self._diffuse_scheduling = diffuse_scheduling
        self._diffuse_reuse = diffuse_reuse
        if not isinstance(ray_budget, str) or ray_budget not in ('full', 'adaptive', *_BUDGET):
            raise ValueError(f"ray_budget must be one of {('full', 'adaptive', *_BUDGET)}")
        if not isinstance(specular_aa, str) or specular_aa not in _SPECULAR_AA:
            raise ValueError("specular_aa must be 'off' or 'adaptive'")
        if specular_aa == 'adaptive' and ray_budget not in ('variance', 'realtime'):
            raise ValueError("adaptive specular_aa requires ray_budget='variance' or 'realtime'")
        self._specular_aa = specular_aa
        if not isinstance(reflection_motion, str) or reflection_motion not in _REFLECTION_MOTION:
            raise ValueError("reflection_motion must be 'off', 'diagnostic' or 'adaptive'")
        if reflection_motion != 'off' and ray_budget not in ('variance', 'realtime'):
            raise ValueError("reflection_motion requires ray_budget='variance' or 'realtime'")
        self._reflection_motion = reflection_motion
        if ray_budget in _BUDGET and ray_scheduling != 'wavefront':
            raise ValueError(f"{ray_budget} requires ray_scheduling='wavefront'")
        if ray_budget in ('paired', 'variance', 'realtime') and reflection_cache != 'queue_only':
            raise ValueError(f"{ray_budget} requires reflection_cache='queue_only'")
        if ray_budget in ('variance', 'realtime') and rough_reflection_samples != 4:
            raise ValueError(f"{ray_budget} requires rough_reflection_samples=4")
        if ray_budget != 'full':
            if panel_samples not in (16, 64) or secondary_area_light_grid not in (
                    None, {16: 4, 64: 8}[panel_samples]):
                raise ValueError(f'{ray_budget} requires 16 or 64 primary samples and no split secondary grid')
        self._ray_budget = ray_budget
        self._renderer = StudioRenderer(
            library_path=library_path, shader_directory=shader_directory, device_index=device_index,
            profile='strict', validation=validation, panel_samples=panel_samples,
            secondary_area_light_grid=secondary_area_light_grid, display_transform='clip', exposure=1.,
            indirect_mode='occluded_bounce', indirect_seed=indirect_seed, texture_filtering='footprint',
            texture_prefilter_sigma=texture_prefilter_sigma, texture_max_anisotropy=texture_max_anisotropy,
            reflection_mode='rough_specular', rough_reflection_samples=rough_reflection_samples,
            **({} if studio is None else {'studio': studio}))

    def open_scene(self, scene):
        session = self._renderer.open_scene(scene)
        try:
            options = (self._ray_budget, self._reuse_lighting, self._ray_scheduling,
                       self._lighting_resolution, self._timing, self._reflection_cache,
                       self._diffuse_scheduling, self._diffuse_reuse, self._specular_aa, self._reflection_motion)
            _configure(session._delegate.device, *options)
            return GpuLightingSession(session, *options)
        except BaseException:
            session.close()
            raise


class GpuLightingSession:
    """Own one independent history per scene and shot. Use as a context manager."""

    def __init__(self, owner, ray_budget, reuse_lighting, ray_scheduling, lighting_resolution, timing, reflection_cache,
                 diffuse_scheduling, diffuse_reuse, specular_aa='off', reflection_motion='off'):
        self._timing = timing
        self._diffuse_scheduling = diffuse_scheduling
        self._diffuse_reuse = diffuse_reuse
        self._reflection_cache = reflection_cache
        self._ray_scheduling = ray_scheduling
        self._lighting_resolution = lighting_resolution
        self._reuse_lighting = reuse_lighting
        self._ray_budget = ray_budget
        self._specular_aa = specular_aa
        self._reflection_motion = reflection_motion
        self._owner = owner
        self._previous = None
        self._rigid_groups = None
        if specular_aa == 'adaptive':
            # A single rigid node can be split into multiple material meshes.
            # The projected XYZ use only three rows of each 4x4 transform.
            nodes = {}
            self._rigid_groups = np.asarray([
                nodes.setdefault(item.node_id, len(nodes) + 1)
                for item in owner._delegate.scene.instances], np.float32)
        # Older native libraries require the full NumPy validation pass.
        check = getattr(owner._delegate.device._lib, 'pr_resident_lighting_checks_finite', None)
        self._checks_finite = check is not None and check() == 1
        self._finite_mask = None
        self._stats = {}

    def __enter__(self):
        self._owner._check_open()
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        with self._owner._lock:
            self._previous = None
            self._finite_mask = None
            self._owner.close()

    def last_timing(self):
        """Return a detached timing snapshot of the latest completed capture.

        gpu_ms sums command spans, not wall clock time. stages_ms includes
        barriers and instrumentation. host_ms['wait'] overlaps GPU execution.
        Reading this snapshot does not submit work or wait on the GPU.
        """
        with self._owner._lock:
            self._owner._check_open()
            if self._timing == 'off':
                raise RuntimeError("enable timing='total' or 'stages' before opening the scene")
            if self._previous is None:
                raise RuntimeError('capture a lighting frame before reading timing')
            device = self._owner._delegate.device
            t = _Timing()
            if device._lib.pr_resident_lighting_timing(device._handle, ct.byref(t), ct.sizeof(t)):
                raise RuntimeError(device._error())
            return dict(mode=self._timing, gpu_ms=t.gpu / 1e6, submissions=t.submissions, stamps=t.stamps,
                        timestamp_period_ns=t.period, timestamp_valid_bits=t.bits,
                        stages_ms={k: t.ns[i] / 1e6 for i, k in enumerate(_STAGES) if t.calls[i]},
                        calls={k: v for k, v in zip(_STAGES, t.calls) if v},
                        host_ms={k: getattr(t, k) / 1e6 for k in _HOST})

    def diagnostics(self):
        """Return a detached snapshot of the last capture across all lenses.

        In variance and realtime modes, lighting['variance'] reports the job
        counts low_variance_jobs and high_variance_jobs and the ray counts
        saved_rays and added_rays relative to four directions per lobe.
        These are sample slots before rejecting below-surface directions.
        lighting['cache']['rays'] counts the surviving rays. The four
        cache hit-test counters are omitted in this queue-only mode.
        With adaptive specular AA, lighting['subpixel'] counts two_point_jobs,
        four_point_jobs and extra_shadings across all captured lenses.
        """
        with self._owner._lock:
            report = self._owner.diagnostics()
            primary = self._owner._delegate.area_light_grid ** 2
            secondary = self._owner._delegate.secondary_area_light_grid ** 2
            budget = _BUDGET.get(self._ray_budget, 0)
            diffuse = secondary if self._ray_budget == 'full' else (2 if budget & 2 else 4)
            diffuse_brdf = 2 if budget & 2 else 8
            lighting = dict(self._stats, ray_budget=self._ray_budget, timing=self._timing,
                            specular_aa=self._specular_aa, reflection_motion=self._reflection_motion,
                            diffuse_scheduling=self._diffuse_scheduling, diffuse_reuse=self._diffuse_reuse,
                            reflection_cache=self._reflection_cache,
                            reuse_enabled=self._reuse_lighting,
                            ray_scheduling=self._ray_scheduling, lighting_resolution=self._lighting_resolution,
                            primary_panel_samples=primary, diffuse_brdf_samples_per_panel=diffuse_brdf,
                            diffuse_panel_samples=diffuse, glossy_panel_samples=secondary)
            for key in ('cache', 'variance', 'subpixel'):
                if key in self._stats:
                    lighting[key] = self._stats[key].copy()
            if self._ray_budget != 'full':
                report['area_light_budget'] = dict(report['area_light_budget'],
                    secondary_scope='glossy hits only', diffuse_samples_per_panel=diffuse,
                    brdf_scope='primary and glossy hits', diffuse_brdf_samples_per_panel=diffuse_brdf)
            if budget & 1:
                minimum = 2 if budget & 4 else 4
                lighting.update(glossy_panel_samples=None, glossy_panel_sample_range=(minimum, primary))
                report['area_light_budget'].update(secondary_scope='protected glossy hits only',
                                                   glossy_min_samples_per_panel=minimum)
            if budget & 16:
                # Configured bounds, including the fallback on cuts and single views.
                lighting.update(primary_panel_sample_range=(8 if primary == 16 else primary, primary),
                                glossy_brdf_sample_range=(4, 8),
                                diffuse_direction_range=(4 if self._diffuse_reuse == 'interleaved' else 16, 16))
                report['area_light_budget'].update(brdf_scope='primary and protected glossy hits',
                                                   glossy_min_brdf_samples=4)
            return dict(report, lighting=lighting,
                        readback_channels_mode='linear float32 RGB + history weight',
                        reconstruction='Vulkan MRT, lens resolve, spatial denoise and temporal AA')

    def capture(self, frame, camera, *, lens_cameras=None, jitter=(0., 0.), reset=False,
                spatial=.87, temporal=.64, aa=.76, out=None):
        """Return HxWx4 linear float32 with signed layers denoised on GPU.

        Supply the complete set of actual lens cameras (first one anchors the
        guides). If already jittered, give their projection displacement in
        pixels, e.g. jitter_offset(index). Use reset=True on a camera cut or
        discontinuous animation. Rewinds, epoch and resolution changes reset
        automatically. In reuse mode, changing the lens count also resets,
        and temporal=0 disables transport reuse even if AA remains active.
        Reflection motion additionally resets on camera ID changes, large
        changes of pose, focal length or principal point in any lens.
        Set strengths and jitter to zero for a freshly traced raw result.

        By default each call returns an independent array. To reuse storage,
        pass out=np.empty((camera.height, camera.width, 4), np.float32).
        The same array is returned. It must be a plain, aligned, writable,
        C-contiguous ndarray owning its memory. Views are rejected. Give
        capture exclusive access to out and all its aliases until it returns.
        Wait for consumers such as video encoders before reusing a buffer.
        A failed native capture or result check may leave out partially written.
        """
        if type(reset) is not bool:
            raise TypeError('reset must be a bool')
        dx, dy = jitter
        for value, low, high in ((dx, -.5, .5), (dy, -.5, .5), (spatial, 0., 1.),
                                 (temporal, 0., 1.), (aa, 0., 1.)):
            if isinstance(value, bool) or not isinstance(value, Real) or not low <= value <= high:
                raise ValueError('strengths must be in [0,1] and jitter in [-0.5,0.5] pixels')
        lenses = (camera,) if lens_cameras is None else tuple(lens_cameras)
        if not 1 <= len(lenses) <= 256:
            raise ValueError('expected 1 to 256 lens cameras')
        owner = self._owner
        with _reserve_output(out), owner._lock:
            owner._check_open()
            delegate = owner._delegate
            scene, device = delegate.scene, delegate.device
            validate_scene_frame(scene, frame)
            validate_exposure(frame, camera)
            w, h = camera.width, camera.height
            shape = (h, w, 4)
            if out is not None and out.shape != shape:
                raise ValueError(f'out must have shape {shape}')
            params = (Parameters * len(lenses))()
            for i, lens in enumerate(lenses):
                request = CaptureRequest(lens, RenderPath.RASTER, (Channel.RGB,))
                validate_exposure(frame, lens)
                if (lens.width, lens.height) != (w, h) or not owner.supports(request):
                    raise UnsupportedRequestError('all lenses must match the supported camera extent')
                params[i] = _parameters(scene, request, delegate.triangles, 1., lights=delegate.effective_lights)
                params[i].counts[3] = len(scene.instances)
            key = (frame.key.world_id, frame.key.epoch, w, h)
            prev = self._previous
            reset = (reset or prev is None or key != prev[0] or frame.key.tick < prev[1]
                     or frame.time_s < prev[2]
                     or (self._reuse_lighting and len(lenses) != prev[4]))
            if not reset and self._reflection_motion != 'off':
                reset = any(_camera_cut(a, b, prev[3]) for a, b in zip(prev[6], lenses))
            projections = _projectors(scene, frame, lenses[0])
            motion = _motion(None if reset else prev[3], projections)
            if self._rigid_groups is not None:
                motion[:, 0, 3] = self._rigid_groups  # GLSL column 0, spare homogeneous row
            transforms = _instance_matrices(scene, frame)
            opts = _Settings(reset, spatial, temporal, aa, dx, dy)
            stats = _Stats()
            result = np.empty(shape, np.float32) if out is None else out
            if not self._checks_finite and (self._finite_mask is None or self._finite_mask.shape != shape):
                self._finite_mask = np.empty(shape, np.bool_)
            # A failed call or rejected publication cannot seed a later history.
            self._previous = None
            if device._lib.pr_resident_lighting_capture(
                    device._handle, transforms, len(scene.instances), params, len(lenses), w, h,
                    ct.byref(opts), motion.ctypes.data_as(_Floats), result.ctypes.data_as(_Floats),
                    result.nbytes, ct.byref(stats)):
                raise RuntimeError(device._error())
            if not self._checks_finite and not np.isfinite(result, out=self._finite_mask).all():
                raise RuntimeError('nonfinite lighting result, history discarded')
            self._stats = {field: getattr(stats, field) for field, _ in stats._fields_}
            self._stats['cache_readback_bytes'] = 0 if self._reflection_cache == 'off' else 32
            self._stats['reuse_active'] = self._reuse_lighting and bool(stats.history_used and temporal > 0.)
            if self._reflection_cache != 'off':
                info = (ct.c_uint64 * len(_CACHE_FIELDS))()
                if device._lib.pr_resident_lighting_cache_info(device._handle, info, ct.sizeof(info)):
                    raise RuntimeError(device._error())
                # Queue-only variance reuses the four unneeded cache counters.
                first = len(_VARIANCE_FIELDS) if self._ray_budget in ('variance', 'realtime') else 0
                if first:
                    self._stats['variance'] = dict(zip(_VARIANCE_FIELDS, info[:first]))
                cache = dict(zip(_CACHE_FIELDS[first:], info[first:]))
                if self._specular_aa == 'adaptive':
                    # Queue-only mode has no history. Its two unused saved-work
                    # counters carry the number of subdivided surface jobs.
                    two, four = cache['saved_traversals'], cache['saved_shades']
                    cache['saved_traversals'] = cache['saved_shades'] = 0
                    self._stats['subpixel'] = dict(two_point_jobs=two, four_point_jobs=four,
                                                   extra_shadings=two + 3 * four)
                self._stats['cache'] = cache
                if self._reflection_cache != 'queue_only':
                    self._stats['reuse_active'] &= prev is not None and prev[5]
            self._previous = (key, frame.key.tick, frame.time_s, projections, len(lenses),
                              bool(temporal > 0.), lenses if self._reflection_motion != 'off' else ())
            return result

    def read_reflection_motion(self):
        """Read a detached HxWx2x4 float32 array for the latest capture.

        The first vector stores receiver dx/dy then reflected dx/dy in
        pixels (previous minus current, including jitter). The second
        stores specular and full-color history weights, rejection code,
        and one-based dominant reflected instance slot (zero if absent).
        In diagnostic mode weights refer to the original temporal path.

        Codes: 0 accepted, 1 no history, 2 invalid receiver, 3 no record,
        4 low confidence, 5 hit changed, 6 invalid projection, 7 distance
        mismatch, 8 radiance change, 9 temporal filtering disabled,
        10 broad lobe using receiver-space history.
        A regular capture does not copy these records to the host.
        """
        with self._owner._lock:
            self._owner._check_open()
            if self._reflection_motion == 'off':
                raise RuntimeError('enable reflection_motion before opening the scene')
            if self._previous is None:
                raise RuntimeError('capture a lighting frame before reading reflection motion')
            _, _, w, h = self._previous[0]
            records = np.empty((h, w, 2, 4), np.float32)
            device = self._owner._delegate.device
            if device._lib.pr_resident_lighting_reflection_motion(
                    device._handle, records.ctypes.data_as(_Floats), records.nbytes):
                raise RuntimeError(device._error())
            return records

    def read_layers(self):
        """Explicit diagnostic copy of HxWx4x4 FP32 before filtering.

        Channels are reference/depth, signed diffuse/roughness, signed
        reflection/one-based instance slot, and world normal/reliability.
        In reuse mode this also publishes reused_pixels in the lighting
        diagnostics. This counts reliable pixels tagged with previous-frame
        reuse. Sharing within a single aperture is not a history read.
        Normal capture has no extra host readback.
        """
        with self._owner._lock:
            self._owner._check_open()
            if self._previous is None:
                raise RuntimeError('capture a lighting frame before reading layers')
            _, _, w, h = self._previous[0]
            layers = np.empty((h, w, 4, 4), np.float32)
            device = self._owner._delegate.device
            if device._lib.pr_resident_lighting_layers(
                    device._handle, layers.ctypes.data_as(_Floats), layers.nbytes):
                raise RuntimeError(device._error())
            if self._reuse_lighting:
                guide = layers[..., 3, 3]
                self._stats['reused_pixels'] = int(np.count_nonzero(guide == 2.))
                np.minimum(guide, 1., out=guide)
            return layers
