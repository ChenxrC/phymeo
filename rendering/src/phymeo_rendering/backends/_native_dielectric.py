"""Explicit smooth-solid GPU dielectric declarations and optional native ABI.

Primary sensors describe the rasterized first geometric boundary, never the
refracted background. Camera media are explicit outer-to-inner instance IDs;
no automatic camera containment or arbitrary overlap resolution is implied.
"""
import ctypes as ct
from dataclasses import dataclass, replace
import math

from . import BackendUnavailableError, UnsupportedRequestError
from ..assets import DielectricMaterial
from ..dielectric_geometry import validate_dielectric_boundary


class ResidentDielectric(ct.Structure):
    _fields_ = [('optical', ct.c_float*4), ('attenuation', ct.c_float*4)]


_INFO_NAMES = (
    'dielectric_abi_version','supported','shader_compatible','enabled',
    'record_count','max_events','samples_per_pixel','seed','camera_depth',
    'rgb_captures','status_readback_bytes','spawn_abi_version',
    'fatal_flags','paths','ray_queries','boundary_events','reflections',
    'transmissions','tir','event_limit_terminations','opaque_hits',
    'environment_misses','shadow_queries','shadow_event_limit_terminations',
    'stack_peak','event_peak','shadow_boundary_events','normal_fallbacks',
)


class ResidentDielectricInfo(ct.Structure):
    _fields_ = [(name,ct.c_uint32) for name in _INFO_NAMES] + [('reserved',ct.c_uint32*4)]


def validate_options(mode, max_events, samples, seed, camera_media):
    if not isinstance(mode,str):
        raise TypeError('dielectric_mode must be none, smooth or ggx')
    if mode not in ('none','smooth','ggx'):
        raise ValueError('dielectric_mode must be none, smooth or ggx')
    for name,value,low,high in (
        ('dielectric_max_events',max_events,2,32),
        ('dielectric_samples',samples,1,64),
        ('dielectric_seed',seed,0,2**32-1),
    ):
        if type(value) is not int:
            raise TypeError(f'{name} must be an integer, not bool')
        if not low <= value <= high:
            raise ValueError(f'{name} must be in [{low}, {high}]')
    if not isinstance(camera_media,tuple):
        raise TypeError('dielectric_camera_media must be an immutable tuple of instance IDs')
    if len(camera_media)>8:
        raise ValueError('dielectric_camera_media supports at most eight nested boundaries')
    if any(type(i) is not int or not 1<=i<=2**32-1 for i in camera_media):
        raise ValueError('dielectric_camera_media requires positive uint32 instance IDs')
    if len(set(camera_media))!=len(camera_media):
        raise ValueError('dielectric_camera_media contains duplicate boundaries')
    if mode=='none' and (max_events,samples,seed,camera_media)!=(16,16,0,()):
        raise UnsupportedRequestError('dielectric controls require dielectric_mode=smooth')


def _fp32(value,label):
    try:
        result=ct.c_float(value).value
    except (OverflowError,ValueError,TypeError) as error:
        raise ValueError(f'{label} is not representable in native FP32') from error
    if not math.isfinite(result) or (result==0 and value!=0):
        raise ValueError(f'{label} overflows or underflows native FP32')
    if 0<abs(result)<2.0**-126:
        raise ValueError(f'{label} is subnormal in native FP32; GPU flush-to-zero is unsupported')
    return result


def validate_scene_declaration(scene,mode,camera_media=()):
    """Validate actual bindings before loading any native DLL or mesh bytes."""
    materials={m.id:m for m in scene.materials}
    bound=[i for i in scene.instances if isinstance(materials[i.material_id],DielectricMaterial)]
    if bound and mode not in ('smooth','ggx'):
        raise UnsupportedRequestError('native dielectric transmission requires explicit dielectric_mode=smooth')
    if mode=="ggx":
        from ._native_microfacet import validate_rough_interfaces
        validate_rough_interfaces(bound,materials)
    identities={}
    for instance in bound:
        m=materials[instance.material_id]
        if m.thin_walled or (mode=="smooth" and m.roughness!=0) or m.transmission!=1 or m.base_color!=(1,1,1):
            raise UnsupportedRequestError(
                f'dielectric {m.id!r} requires solid, transmission=1 and white base_color, with roughness=0 in smooth mode; '
                'thin walls, partial transmission and surface tint are not implemented')
        signature=(m.ior,m.attenuation_color,m.attenuation_distance)
        identity=m.interior_medium_id
        if identity in identities and identities[identity]!=signature:
            raise ValueError(f'interior medium {identity!r} has conflicting optical coefficients')
        identities[identity]=signature
    instances={i.id:i for i in scene.instances}
    eta=1.
    for identity in camera_media:
        instance=instances.get(identity)
        if instance is None or not isinstance(materials[instance.material_id],DielectricMaterial):
            raise ValueError(f'camera medium instance {identity} is absent or not dielectric')
        m=materials[instance.material_id]
        if _fp32(m.exterior_ior,'exterior_ior')!=_fp32(eta,'current IOR'):
            raise ValueError('camera media must be ordered outer-to-inner with matching exterior IOR')
        eta=m.ior
    return tuple(bound)


@dataclass(frozen=True)
class DielectricUpload:
    records: object
    camera_slots: tuple[int,...]
    declaration: dict


def pack_dielectrics(scene,decoded,*,max_events=16,samples=16,seed=0,camera_media=(),mode="smooth"):
    validate_options(mode,max_events,samples,seed,camera_media)
    bound=validate_scene_declaration(scene,mode,camera_media)
    materials={m.id:m for m in scene.materials}
    records=(ResidentDielectric*len(scene.instances))()
    mesh_reports={}
    declared=[]
    slots={i.id:slot for slot,i in enumerate(scene.instances)}
    for slot,instance in enumerate(scene.instances):
        m=materials[instance.material_id]
        if not isinstance(m,DielectricMaterial):
            continue
        if instance.mesh_id not in mesh_reports:
            mesh=decoded[instance.mesh_id]
            # Validate the same rounded positions that will reach Vulkan, not
            # only a higher-precision closed source that could collapse on upload.
            positions=tuple(tuple(_fp32(x,'dielectric position') for x in p) for p in mesh.positions)
            report=validate_dielectric_boundary(replace(mesh,positions=positions))
            mesh_reports[instance.mesh_id]=dict(
                faces=report.face_count,topology_vertices=report.topology_vertex_count,
                signed_volume_m3=report.signed_volume_m3,validation='uploaded FP32 positions')
        optical=tuple(_fp32(x,'dielectric optical coefficient') for x in (m.ior,m.exterior_ior,m.transmission))+(1.,)
        color=tuple(_fp32(x,'attenuation color') for x in m.attenuation_color)
        if m.ior!=m.exterior_ior and optical[0]==optical[1]:
            raise ValueError('dielectric IOR contrast disappears in native FP32')
        if m.attenuation_distance is not None and any(a<1 and b==1 for a,b in zip(m.attenuation_color,color)):
            raise ValueError('dielectric absorption disappears when attenuation color rounds to one in FP32')
        distance=0. if m.attenuation_distance is None else _fp32(m.attenuation_distance,'attenuation distance')
        records[slot].optical[:]=optical
        records[slot].attenuation[:]=(*color,distance)
        declared.append(dict(instance_id=instance.id,slot=slot,material_id=m.id,
                             medium_id=m.interior_medium_id,ior=optical[0],exterior_ior=optical[1],roughness=_fp32(m.roughness,'roughness'),
                             attenuation_color=list(color),attenuation_distance_m=distance or None))
    declaration=dict(mode=mode,max_events=max_events,samples_per_pixel=samples,seed=seed,
                     camera_medium_instances=list(camera_media),instances=declared,
                     geometry=mesh_reports,medium_policy='strict nested nonintersecting instance boundaries; explicit camera seed',
                     geometry_scope='closed outward FP32 topology; not an arbitrary self-intersection or containment proof',
                     sensor_scope='raster first geometric boundary; no refracted-background ID/depth or transmittance plane',
                     shadow_scope='straight segment Fresnel/Beer attenuation approximation; no refractive caustics',
                     budget_scope='finite interface events; terminations are counted, not an unbounded path tracer',
                     counter_scope='last attempted RGB optical draw, may include overdraw; not unique pixel or FPS counts',
                     rgb_ray_jitter_px=.025,
                     rgb_ray_sampling='one fixed offset per pixel and seed, independent of frame and path sample; not camera AA',
                     interface_model='exact Fresnel/Snell/TIR; stochastic paths with radiance eta-squared Jacobian',
                     shadow_event_budget=64)
    assert len(bound)==len(declared)
    return DielectricUpload(records,tuple(slots[i] for i in camera_media),declaration)


def dielectric_info(value):
    if value.dielectric_abi_version!=1:
        raise RuntimeError('unsupported dielectric diagnostics ABI')
    result={name:int(getattr(value,name)) for name in _INFO_NAMES if not name.startswith('reserved')}
    result.update(
        candidate_validation_abi_version=int(value.reserved[0]),
        candidate_validation_arithmetic_profile=('conditional binary64 scalar-arithmetic assumption; finite dynamic GPU conformance evidence must identify device/driver/compiler/bundle; not a Vulkan-wide precision guarantee' if value.reserved[0] else 'legacy'),
        candidate_validation_shader_float64_enabled=bool(value.reserved[1]),
        candidate_validation_precision=('conditional FP64 outward intervals from original FP32 inputs; ambiguous candidates retained' if value.reserved[0] else 'legacy hardware candidates'),
        candidate_validation_trigger=('optional shadow-precision info declares bounded whole-call recovery; older ABI86 bundles retain outside-only same-ray retry' if value.reserved[0] else 'not available; legacy hardware traversal'),
        candidate_checks=int(value.reserved[2]),candidate_rejections=int(value.reserved[3]),
        candidate_validation_limit='interval predicate alone does not recover missing hits or t ordering; optional whole-shadow precision ABI declares separate bounded recovery; optional main precision ABI declares separate membership-triggered whole-sample recovery',
        status_scope='last attempted RGB optical draw, including rejected attempts; may include raster overdraw',
        counters_valid=value.fatal_flags==0,
        reflection_origin_model=('incoming retreat plus geometric-normal reconstruction/transform error projection' if value.spawn_abi_version==1 else 'legacy incoming retreat'),
        reflection_origin_scope=('NVIDIA RTX traversal constants; affine world/local inverse consistency; not an arbitrary-mesh or sub-error-gap guarantee' if value.spawn_abi_version==1 else 'legacy shader; no triangle-error projection marker'),
        counter_overflow=bool(value.fatal_flags&32),
        counter_overflow_policy='uint32 atomic overflow sets fatal bit32; all failed-draw counters are invalid and may have wrapped; rejected RGB/HDR are never published',
        event_budget='nonfatal truncation counters record finite-path energy loss',
        fatal_policy='stack/IOR/nonfinite/overflow/clipped-boundary and bounded precision failures reject publication',
    )
    return result


def bind_dielectrics(device):
    if ct.sizeof(ResidentDielectric)!=32 or ct.sizeof(ResidentDielectricInfo)!=128:
        raise BackendUnavailableError('dielectric ABI structure layout mismatch')
    try:
        version=device._lib.pr_resident_dielectric_abi_version
        setter=device._lib.pr_resident_set_dielectrics
        query=device._lib.pr_resident_dielectric_info
    except AttributeError as error:
        raise BackendUnavailableError('native smooth dielectric ABI unavailable; no fallback') from error
    version.argtypes=[];version.restype=ct.c_uint32
    if version()!=1:
        raise BackendUnavailableError('unsupported native dielectric ABI')
    setter.argtypes=[ct.c_void_p,ct.POINTER(ResidentDielectric),ct.c_size_t,
                     ct.c_uint32,ct.c_uint32,ct.c_uint32,ct.POINTER(ct.c_uint32),ct.c_size_t]
    setter.restype=ct.c_int
    query.argtypes=[ct.c_void_p,ct.POINTER(ResidentDielectricInfo)];query.restype=ct.c_int
    device._dielectric_set=setter
    device._dielectric_info_function=query


def configure_dielectrics(device,upload):
    if not device._handle or not device._uploaded or device._has_captured:
        raise RuntimeError('dielectric setup requires an uploaded uncaptured session')
    if not getattr(device,'_dielectric_info_function',None):
        raise BackendUnavailableError('native dielectric binding missing; no fallback')
    declaration=upload.declaration
    slots=(ct.c_uint32*len(upload.camera_slots))(*upload.camera_slots)
    if device._dielectric_set(device._handle,upload.records,len(upload.records),
                              declaration['max_events'],declaration['samples_per_pixel'],
                              declaration['seed'],slots,len(slots)):
        raise BackendUnavailableError(device._error())
    info=ResidentDielectricInfo()
    if device._dielectric_info_function(device._handle,ct.byref(info)):
        raise BackendUnavailableError(device._error())
    actual=dielectric_info(info)
    expected=(1,1,len(upload.records),declaration['max_events'],declaration['samples_per_pixel'],
              declaration['seed'],len(upload.camera_slots))
    observed=tuple(actual[name] for name in ('enabled','shader_compatible','record_count','max_events',
                                           'samples_per_pixel','seed','camera_depth'))
    if observed!=expected:
        raise BackendUnavailableError('dielectric admission differs from the requested native configuration')
    device._dielectric_info=actual
    return declaration


class ResidentDielectricShadowPrecisionInfo(ct.Structure):
    _fields_=[(name,ct.c_uint32) for name in ('precision_abi_version','supported','enabled','valid','ray_budget','triangle_budget','hit_budget','error_flags','attempts','triangle_tests','hits','budget_failures','ambiguous_failures','segments_completed','reserved0','reserved1')]

def query_shadow_precision(device):
    if not getattr(device,'_dielectric_requested',False):return None
    query=getattr(device,'_dielectric_shadow_precision_query',None)
    if query is None and getattr(device,'_handle',None):
        try:
            version=device._lib.pr_resident_dielectric_shadow_precision_abi_version
            query=device._lib.pr_resident_dielectric_shadow_precision_info
        except AttributeError:return None
        version.argtypes=[];version.restype=ct.c_uint32
        if version() not in (1,2) or ct.sizeof(ResidentDielectricShadowPrecisionInfo)!=64:return None
        query.argtypes=[ct.c_void_p,ct.POINTER(ResidentDielectricShadowPrecisionInfo)];query.restype=ct.c_int
        device._dielectric_shadow_precision_query=query
    if query is not None and getattr(device,'_handle',None):
        value=ResidentDielectricShadowPrecisionInfo()
        if query(device._handle,ct.byref(value)):raise RuntimeError(device._error())
        if value.precision_abi_version not in (1,2):raise RuntimeError('unsupported shadow precision diagnostics ABI')
        result={name:int(getattr(value,name)) for name,_ in value._fields_ if not name.startswith('reserved')}
        result.update(node_tests=int(value.reserved1) if value.precision_abi_version>=2 else None,node_budget=16384 if value.precision_abi_version>=2 else None,acceleration=('interval world-box/threaded mesh BVH culling' if value.precision_abi_version>=2 else 'full original triangle scan'),shader_status_layout_abi=int(value.reserved0) or (2 if value.supported else 1),recovery_scope='entire original shadow-call origin/direction/range and initial medium stack; replaces speculative prefix throughput',
            trigger='geometric membership mismatch before strict boundary validation',
            distance='FP64 globally ordered interval midpoints and double segment differences; no FP32 interface offsets during recovery',
            arithmetic='conditional binary64 scalar arithmetic assumption; finite measured conformance is not a Vulkan-wide guarantee',
            failure_policy='budget fatal128 or unresolved interval/order fatal256 rejects and invalidates all current RGB/HDR/guides',
            statistics='last attempted draw; triangle tests include software geometry work separately from hardware ray query counts')
        device._dielectric_shadow_precision_info=result
    cached=getattr(device,'_dielectric_shadow_precision_info',None)
    return (dict(cached,valid=0) if not getattr(device,'_handle',None) else dict(cached)) if cached is not None else None


class ResidentDielectricMainPrecisionInfo(ct.Structure):
    _fields_=[(name,ct.c_uint32) for name in ('precision_abi_version','supported','enabled','valid','request_budget','query_budget','node_budget','triangle_budget','path_query_budget','error_flags','requests','queries','nodes','triangle_tests','hits','budget_failures','ambiguous_failures','paths_completed','status_layout_abi','reserved0')]

def query_main_precision(device):
    if not getattr(device,'_dielectric_requested',False):return None
    query=getattr(device,'_dielectric_main_precision_query',None)
    if query is None and getattr(device,'_handle',None):
        try:
            version=device._lib.pr_resident_dielectric_main_precision_abi_version
            query=device._lib.pr_resident_dielectric_main_precision_info
        except AttributeError:return None
        version.argtypes=[];version.restype=ct.c_uint32
        if version()!=1 or ct.sizeof(ResidentDielectricMainPrecisionInfo)!=80:return None
        query.argtypes=[ct.c_void_p,ct.POINTER(ResidentDielectricMainPrecisionInfo)];query.restype=ct.c_int
        device._dielectric_main_precision_query=query
    if query is not None and getattr(device,'_handle',None):
        value=ResidentDielectricMainPrecisionInfo()
        if query(device._handle,ct.byref(value)):raise RuntimeError(device._error())
        if value.precision_abi_version!=1:raise RuntimeError('unsupported main precision diagnostics ABI')
        result={name:int(getattr(value,name)) for name,_ in value._fields_ if not name.startswith('reserved')}
        result.update(trigger='main geometric membership mismatch or missing hit while inside, before medium/Fresnel/guide update',
            recovery_scope='whole uncommitted camera sample replay from original camera ray/stack/RNG; recovered paths continue interval nearest traversal across Snell/reflection direction changes',
            acceleration='original local threaded BVH with interval affine world bounds; interval triangle intersections, strict nearest ordering',
            distance='double physical ray parameter differences; matched-IOR transmission reuses the original line and global cursor; no interface offsets',
            arithmetic='conditional binary64 scalar arithmetic assumption; finite measured conformance is not a Vulkan-wide guarantee',
            budgets='request/query limits per optical draw; node/triangle limits per nearest query; path query bound per recovered sample',
            failure_policy='budget fatal512 or unresolved range/edge/order fatal1024 rejects RGB/HDR/guides; original strict medium validation remains',
            statistics='last attempted draw; software nodes/triangles are separate from hardware ray queries; failed-draw counters invalid')
        device._dielectric_main_precision_info=result
    cached=getattr(device,'_dielectric_main_precision_info',None)
    return (dict(cached,valid=0) if not getattr(device,'_handle',None) else dict(cached)) if cached is not None else None
