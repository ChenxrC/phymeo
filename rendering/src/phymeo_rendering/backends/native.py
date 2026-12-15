"""Vulkan offscreen raster backend for bounded opaque authored triangle meshes.

The native graphics implementation is independently built from _native/ and
_shaders/. No runtime, compiler or device is imported at module import time.
No path tracing or software fallback is provided. Textures, uniform environment
and rectangular studio emitters require their explicit resident extensions.
"""

import ctypes as ct
from collections.abc import Mapping, Set
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import dataclass, asdict
import hashlib
from itertools import islice
import json
import math
from numbers import Real
from pathlib import Path

from ..assets import TexturedMaterial, DielectricMaterial
from ..outputs import Capture, Channel
from ..studio import StudioLighting
from ..pipeline import DefaultPassPlanner, RenderPath
from ..scene import VisualScene, DirectionalLight, FrameKey, Pose, compose_pose
from ..cameras import Camera
from ..preparation import PreparedScene
from . import BackendUnavailableError, UnsupportedRequestError, ValidatedRenderSession
from ._native_resident import ResidentDevice, pack_scene, _limits
from ._native_camera_batch import MAX_TOTAL_PIXELS, MAX_VIEWS
from ._native_pixels import _image_planes
from ._native_ray_query import RayQueryResidentDevice
from ._native_studio import pack_studio
from ._native_texture import pack_textures
from ._native_filtering import validate_filtering,filtered_upload,set_filtered_maps
from ._native_environment import pack_environment
from ._native_display import configure_display
from ._native_msaa import configure_msaa
from ._native_normal import pack_normal_maps, configure_normal_maps
from ._native_reflection import reflection_declaration, configure_reflection
from ._native_indirect import indirect_declaration, configure_indirect
from ._native_progressive import configure_progressive
from ._native_linear import configure_linear
from ._native_dielectric_camera import validate_camera_options,configure_camera_quality
from ._native_dielectric_accumulation import validate_accumulation_option,configure_accumulation
from ._native_dielectric_guides import validate_guides_options,configure_guides,read_guides
from ._native_dielectric_adaptive import (DielectricAdaptiveSampling,normalize_adaptive,configure_adaptive,query_adaptive,read_sampling)
from ._dielectric_clip import validate_dielectric_clipping
from ._native_dielectric import (validate_options as validate_dielectric_options,
    validate_scene_declaration, pack_dielectrics, configure_dielectrics)
from ._native_spatial import configure_spatial, query_settling, settling_fraction
from ._native_device import (
    NativeDevice,
    Parameters,
    Vertex,
    default_library,
    require_library,
    validate_parameters,
)


def _rotation(pose):
    norm = math.hypot(*pose.orientation_xyzw)
    x, y, z, w = (v / norm for v in pose.orientation_xyzw)
    return (
        (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
        (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
        (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
    )


def _rotate(rotation, vector):
    return tuple(math.fsum(a * b for a, b in zip(row, vector, strict=True)) for row in rotation)


def _vertices(scene, meshes, frame):
    nodes = {node.node_id: node.world_pose for node in frame.nodes}
    materials = {material.id: material for material in scene.materials}
    count = sum(3 * len(meshes[item.mesh_id].triangles) for item in scene.instances)
    result = (Vertex * count)()
    cursor = 0
    for instance in scene.instances:
        pose = compose_pose(nodes[instance.node_id], instance.local_pose)
        rotation = _rotation(pose)
        mesh = meshes[instance.mesh_id]
        material = materials[instance.material_id]
        for triangle in mesh.triangles:
            triangle_id = cursor // 3
            for index in triangle:
                position = tuple(
                    a + b
                    for a, b in zip(
                        _rotate(rotation, mesh.positions[index]), pose.position_m, strict=True
                    )
                )
                normal = _rotate(rotation, mesh.normals[index])
                length = math.hypot(*normal)
                if not math.isfinite(length) or length == 0:
                    raise ValueError(f"mesh {instance.mesh_id!r} has an invalid normal")
                vertex = result[cursor]
                vertex.position[:] = (*position, 1.0)
                vertex.normal_metallic[:] = (*(x / length for x in normal), material.metallic)
                vertex.color_roughness[:] = (*material.base_color, material.roughness)
                vertex.ids[:] = (instance.id, triangle_id, 0, 0)
                cursor += 1
    return result


def _instance_matrices(scene, frame):
    """World-from-mesh rigid transforms in the static instance table order."""
    nodes = {node.node_id: node.world_pose for node in frame.nodes}
    result = (ct.c_float * (16 * len(scene.instances)))()
    # Material submeshes on the same link frequently have the same local pose.
    # Keep the cache inside this exposure so replay/reset cannot reuse old motion.
    packed = {}
    for index, instance in enumerate(scene.instances):
        key = (instance.node_id, id(instance.local_pose))
        matrix = packed.get(key)
        if matrix is None:
            pose = compose_pose(nodes[instance.node_id], instance.local_pose)
            rotation = _rotation(pose)
            matrix = (rotation[0][0], rotation[1][0], rotation[2][0], 0.,
                      rotation[0][1], rotation[1][1], rotation[2][1], 0.,
                      rotation[0][2], rotation[1][2], rotation[2][2], 0.,
                      *pose.position_m, 1.)
            packed[key] = matrix
        result[16*index:16*(index+1)] = matrix
    if not all(math.isfinite(value) for value in result):
        raise ValueError('resident transform FP32 conversion is nonfinite')
    return result


def _parameters(scene, request, triangle_count, exposure, *, lights=None, device_camera=False):
    camera = request.camera
    pose = Pose() if device_camera else camera.world_pose
    rotation = _rotation(pose)
    position = pose.position_m
    result = Parameters()
    # R^T is world-to-camera. Flatten by columns for GLSL's default matrix layout.
    result.view[:] = (
        *rotation[0],
        0.0,
        *rotation[1],
        0.0,
        *rotation[2],
        0.0,
        *(-math.fsum(rotation[i][j] * position[i] for i in range(3)) for j in range(3)),
        1.0,
    )
    result.intrinsics[:] = (camera.fx_px, camera.fy_px, camera.cx_px, camera.cy_px)
    result.clipping[:] = (camera.width, camera.height, camera.near_m, camera.far_m)
    result.camera[:] = (*position, 1.0)
    lights = scene.lights if lights is None else lights
    for index, light in enumerate(lights):
        length = math.hypot(*light.direction)
        result.light_directions[index][:] = (*(x / length for x in light.direction), 0.0)
        result.light_colors[index][:] = (*light.illuminance, 0.0)
    result.counts[:] = (len(lights), triangle_count, int(Channel.RGB in request.channels), 0)
    result.options[:] = (exposure, 1e-5, 0.0, 0.0)
    validate_parameters(result)
    return result


def _environment_sampling_diagnostics(device_info, indirect, progressive):
    """Interpret actual optional native flags, never a filename or requested HDR."""
    evidence = device_info.get('resident_environment_info')
    environment = evidence or {}
    compatible = bool(environment.get('importance_shader_compatible', False))
    active = bool(environment.get('importance_active', False))
    diffuse = indirect is not None and indirect.get('mode') == 'diffuse_bounce'
    if active and not (compatible and environment.get('loaded') and diffuse and progressive is not None):
        raise RuntimeError('active environment importance lacks a compatible progressive diffuse session')
    if active:
        mode = 'cosine-environment-balance-mis'
        state = 'uploaded-nonconstant-positive-map'
    elif not diffuse:
        mode = 'not-applicable'
        state = 'diffuse-indirect-disabled'
    elif not compatible:
        mode = 'stratified-cosine'
        state = 'compatible-native-evidence-unavailable'
    elif not environment.get('loaded'):
        mode = 'stratified-cosine'
        state = 'directional-map-not-loaded'
    else:
        mode = 'stratified-cosine'
        state = 'uploaded-producer-inactive-constant-or-black-map'
    two_hops = diffuse and progressive is not None and progressive.bounces == 2
    secondary = 'none'
    if two_hops:
        secondary = ('equal-probability cosine/environment mixture' if active else 'cosine hemisphere')
    return dict(
        mode=mode,
        shader_compatible=compatible,
        active=active,
        native_evidence_available=evidence is not None,
        activation_state=state,
        primary_cosine_samples=8 if active else (16 if diffuse else 0),
        primary_environment_samples=8 if active else 0,
        second_hop_proposal=secondary,
        sample_scope=(
            'proposal budgets per RGB batch and eligible diffuse pixel, not measured rays or hits; '
            'second hop takes one continuation, not another sixteen-way fanout'
        ),
        density=(
            'adjacent FP32 cubemap CDF difference divided by texel UV area, '
            'converted to solid-angle density with the inverse cube UV-to-solid-angle Jacobian; '
            'balance mixture q=0.5*(cosine_pdf+environment_pdf)' if active else None
        ),
        source_scope=(
            'queried device resident_environment_info flags; no capability inference '
            'from HDR presence, shader filename, library age, or image appearance'
        ),
    )


def _linear_exposure_metadata(history,dielectric=None):
    key=history.key
    exposure=key.get('exposure',(key.get('frame_key'),key.get('time_s')))
    dielectric=dielectric or {}
    return dict(frame_key=asdict(exposure[0]) if exposure[0] is not None else None,time_s=exposure[1],
        batch_index=history.batches-1,rgb_history_batches=history.batches,
        camera_samples_per_batch=getattr(history,'camera_samples',dielectric.get('camera_samples')),
        fresnel_samples_per_camera=getattr(history,'fresnel_samples',dielectric.get('samples_per_pixel')))


def _adaptive_exposure_metadata(delegate,*,raw=False,allow_partial=False):
    history=delegate.progressive_history
    if getattr(history,'adaptive',None) is None:return {}
    info=query_adaptive(delegate.device)
    if not info or not info['valid'] or info['production_batches']!=history.batches or (info['width'],info['height'])!=history.key['extent']:
        raise UnsupportedRequestError('adaptive statistics do not match accepted production history')
    partial=raw and info['last_active_pixels']<info['width']*info['height']
    if partial and not allow_partial:
        raise UnsupportedRequestError('adaptive raw batch is partial; use allow_partial=True together with read_sampling_stats activity mask')
    return dict(sampling_mode='independent-pilot-frozen-adaptive',pilot_excluded_from_mean=True,
        raw_is_partial=partial,complete_pixel_coverage=not partial,
        raw_inactive_policy='RGBA alpha0 / zero guide record means no production sample, not physical black or a missing-surface path',
        activity_mask='read_sampling_stats.last_active (same exposure/batch)',
        mean_denominator='per-pixel production_count, never global batch count or pilot',
        actual_production_camera_rays=info['production_camera_rays'],actual_pilot_camera_rays=info['pilot_camera_rays'],
        primary_samples_per_pixel=None,nominal_fresnel_path_budget_per_pixel=None,
        nominal_fresnel_paths_per_pixel=None,
        nominal_max_fresnel_paths_per_pixel=history.camera_samples*history.fresnel_samples*history.batches,
        nominal_max_primary_samples_per_pixel=history.camera_samples*history.batches)


class _NativeDelegate:
    def __init__(self, scene, meshes, device, exposure, *, resident=False, studio=None, textures=None, environment=None, shadow_mode='software', area_light_grid=2, secondary_area_light_grid=None, display_info=None, msaa_info=None, normal_info=None, reflection_info=None, indirect_info=None, progressive_history=None, spatial_info=None, dielectric_info=None, guides_enabled=False):
        self.scene, self.meshes, self.device, self.exposure = scene, meshes, device, exposure
        self.display_info = display_info or {'display_transform':'clip', 'display_transform_abi':None}
        self.resident = resident
        self.msaa_info = msaa_info or configure_msaa(None, 1)
        self.studio = deepcopy(studio)
        self.textures = deepcopy(textures)
        self.normal_info = deepcopy(normal_info)
        self.reflection_info = deepcopy(reflection_info)
        self.indirect_info = deepcopy(indirect_info)
        self.dielectric_info = dielectric_info
        self.guides_enabled = guides_enabled
        self.progressive_history = progressive_history
        self.spatial_info = spatial_info
        self._progressive_pending_publication = None
        self.effective_lights = scene.lights
        self.environment = deepcopy(environment)
        from ._native_secondary import secondary_grid
        secondary_area_light_grid = secondary_grid(area_light_grid, secondary_area_light_grid, resident=resident, shadow_mode=shadow_mode)
        self.shadow_mode = shadow_mode
        self.area_light_grid = area_light_grid
        self.secondary_area_light_grid = area_light_grid if secondary_area_light_grid is None else secondary_area_light_grid
        self.limits = device.info()
        self.triangles = sum(len(meshes[item.mesh_id].triangles) for item in scene.instances)
        self.last_passes = ()
        self.last_request = None
        values = {
            name: [mesh.positions, mesh.normals, mesh.triangles] for name, mesh in meshes.items()
        }
        self.geometry_sha256 = hashlib.sha256(
            json.dumps(values, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
        ).hexdigest()

    def supports(self, request):
        camera = request.camera
        if not (
            request.path is RenderPath.RASTER
            and camera.width <= self.limits["max_width"]
            and camera.height <= self.limits["max_height"]
            and camera.width * camera.height <= 4096 * 4096
        ):
            return False
        try:
            if getattr(self, 'dielectric_info', None) and Channel.RGB in request.channels and self.dielectric_info.get('camera_samples',1)>1:
                q=self.dielectric_info
                budget=camera.width*camera.height*q['camera_samples']*(1+q['samples_per_pixel']*(q['max_events']+1))
                if budget>2**32-1:return False
            _parameters(self.scene, request, self.triangles, self.exposure, lights=self.effective_lights)
        except (ValueError, OverflowError):
            return False
        return True

    def capture(self, frame, request, *, shared_matrices=None, shared_camera_index=None):
        camera = request.camera
        plan = DefaultPassPlanner().plan(request)
        vertices = shared_matrices
        if vertices is None:
            vertices = (_instance_matrices(self.scene, frame) if self.resident
                        else _vertices(self.scene, self.meshes, frame))
        parameters = _parameters(self.scene, request, self.triangles, self.exposure, lights=self.effective_lights,
                                 device_camera=shared_camera_index is not None)
        if self.resident:
            parameters.counts[3] = len(self.scene.instances)
        if self.dielectric_info and Channel.RGB in request.channels:
            validate_dielectric_clipping(self.scene,self.meshes,vertices,parameters,
                camera_media=tuple(self.dielectric_info['camera_medium_instances']))
        progressive_key = None
        progressive_reasons = []
        effective_lights = tuple(
            (tuple(parameters.light_directions[i]), tuple(parameters.light_colors[i]))
            for i in range(parameters.counts[0])
        )
        if self.progressive_history is not None and Channel.RGB in request.channels:
            progressive_key, progressive_reasons = self.progressive_history.prepare(frame, camera, effective_lights)
            self._progressive_pending_publication = (progressive_key, progressive_reasons)
            if self.device._progressive_begin(self.device._handle, int(bool(progressive_reasons))):
                raise RuntimeError(self.device._error())
        attachment_mask=15
        if self.resident and self.limits.get('resident_render_planes_available',False):
            attachment_mask=sum(1<<index for index,channel in enumerate(Channel) if channel in request.channels)
            if hasattr(self.device, 'render_image_planes'):
                camera_kwargs = {} if shared_camera_index is None else dict(shared_camera_index=shared_camera_index)
                planes=self.device.render_image_planes(vertices,parameters,camera.width,camera.height,request.channels,
                                                       **camera_kwargs)
                native_bytes=sum(len(plane.data) for plane in planes)
                if Channel.RGB in request.channels:
                    native_bytes+=camera.width*camera.height  # The native color attachment is RGBA8.
            else:
                raw=self.device.render_planes(vertices,parameters,camera.width,camera.height,attachment_mask)
                planes=_image_planes(raw,camera.width*camera.height,request.channels,attachment_mask)
                native_bytes=len(raw)
        else:
            raw=self.device.render(vertices,parameters,camera.width,camera.height)
            planes=_image_planes(raw,camera.width*camera.height,request.channels,attachment_mask)
            native_bytes=len(raw)
        result=Capture(frame.key,frame.time_s,camera,planes)
        self.last_passes = tuple(stage.value for stage in plan)
        if self.spatial_info is not None and Channel.RGB in request.channels:
            n = 1 if progressive_reasons else self.progressive_history.batches + 1
            if n == 1:
                self.last_passes += ('spatial-direct-guide',)
            if self.spatial_info['mode'] == 'guided_settling' and n < 16:
                self.last_passes += ('settling-display-after-mean-barrier',)
            elif self.spatial_info['mode'] == 'guided' and n == 1:
                self.last_passes += ('spatial-first-batch-display',)
        self.last_request = dict(
            width=camera.width,
            height=camera.height,
            channels=[channel.value for channel in request.channels],
            native_attachment_mask=attachment_mask,
            native_output_bytes=native_bytes,
            rgb_source=('scene-linear accumulated mean mapped once' if getattr(self.progressive_history,'dielectric_accumulation',False) else 'current RGB exposure'),
            effective_directional_lights=[dict(direction=list(direction[:3]),illuminance=list(color[:3])) for direction,color in effective_lights],
        )
        return result

    def _shared_view_rows(self, requests, shared_camera_indices):
        rows = []
        for request, slot in zip(requests, shared_camera_indices, strict=True):
            params = _parameters(self.scene, request, self.triangles, self.exposure,
                                 lights=self.effective_lights, device_camera=slot is not None)
            params.counts[3] = len(self.scene.instances)
            rows.append((params, request.camera.width, request.camera.height, request.channels, slot))
        return rows

    def capture_shared_batch(self, exposure, requests, *, shared_matrices, shared_camera_indices):
        rows = self._shared_view_rows(requests, shared_camera_indices)
        planes = self.device.render_shared_image_planes_batch(shared_matrices, rows)
        return tuple(Capture(exposure.key, exposure.time_s, request.camera, view)
                     for request, view in zip(requests, planes, strict=True))

    def capture_shared_device_batch(self, requests, slots, lease, stream):
        return self.device.render_shared_device_image_batch(
            lease, self._shared_view_rows(requests, slots), consumer_stream=stream)

    def diagnostics(self):
        device_info = self.device.info()
        sampling = _environment_sampling_diagnostics(
            device_info, self.indirect_info, self.progressive_history)
        indirect = deepcopy(self.indirect_info)
        if sampling['active']:
            indirect['estimator'] = (
                'balance MIS: rho_d * sum(Li * cosine_pdf / '
                '[0.5*(cosine_pdf+environment_pdf)])/16; '
                'eight stratified cosine and eight stratified cubemap CDF primary proposals'
            )
        if indirect is not None and indirect.get('mode') == 'diffuse_bounce' and self.progressive_history is not None:
            bounces = self.progressive_history.bounces
            if bounces == 2:
                continuation = sampling['second_hop_proposal']
                terminal = (
                    'two diffuse bounces: nearest first hit retains local direct lighting and '
                    'specular environment; replaces its diffuse IBL with one ' + continuation +
                    ' continuation, not a sixteen-way fanout; final hit evaluates original '
                    'direct/studio/environment lighting; final hit never recurses'
                )
            else:
                terminal = (
                    'one diffuse bounce: nearest current real TLAS hit evaluates original '
                    'direct/studio/environment lighting; final hit never recurses'
                )
            proposal = 'cosine/environment proposals' if sampling['active'] else 'shading-normal cosine proposals'
            spatial_mode = self.spatial_info['mode'] if self.spatial_info is not None else 'none'
            spatial_scope = {
                'none': 'unfiltered display',
                'guided': 'first/reset RGB batch only',
                'guided_settling': 'scheduled blend for RGB batches 1..15, zero from batch 16',
            }[spatial_mode]
            indirect.update(
                bounces=bounces,
                terminal_lighting=terminal,
                seed_scope=(
                    'uint32 seed + capture-local pixel XY + sample index + 0-based batch; '
                    'state changes reset batch zero; deterministic replay at the same state and seed'
                ),
                geometry_policy=(
                    proposal + ' clipped by shading hemisphere and oriented true face; '
                    'inward/degenerate sample=0, denominator stays 16; '
                    'secondary continuation uses the nearest hit current material and geometry'
                ),
                limitations=(
                    '16 primary proposals per batch and at most ' + str(bounces) +
                    ' diffuse bounces; terminal environment uses local IBL rather than further traced bounces; '
                    'state-reset GPU linear mean with explicit raw RGBA32F readback; '
                    'display-only ' + spatial_mode + ' (' + spatial_scope +
                    ') leaves the raw mean and sensors unchanged; finite-sample noise remains; '
                    'no temporal reprojection across changing states'
                ),
            )
        return dict(
            backend="phymeo-native-vulkan",
            path="raster",
            device=device_info,
            library_path=str(self.device.library_path),
            library_sha256=self.device.library_sha256,
            shader_sha256=dict(self.device.shader_sha256),
            scene_key=self.scene.key,
            decoded_geometry_sha256=self.geometry_sha256,
            triangles=self.triangles,
            light_count=len(self.effective_lights),
            effective_directional_lights=[dict(direction=light.direction,illuminance=light.illuminance) for light in self.effective_lights],
            max_lights=4,
            max_triangles=(self.limits.get('resident_max_instanced_triangles') if self.resident
                           else self.limits['max_vertices'] // 3),
            resident=self.resident,
            shadow_mode=self.shadow_mode,
            area_light_grid=self.area_light_grid,
            area_light_samples_per_panel=self.area_light_grid**2,
            secondary_area_light_grid=self.secondary_area_light_grid,
            secondary_area_light_samples_per_panel=self.secondary_area_light_grid**2,
            area_light_budget=dict(primary_grid=self.area_light_grid,secondary_grid=self.secondary_area_light_grid,
                primary_scope='camera-visible surfaces and direct guide',
                secondary_scope='diffuse first/terminal hits and near-reflection terminal hits',
                primary_samples_per_panel=self.area_light_grid**2,secondary_samples_per_panel=self.secondary_area_light_grid**2,
                brdf_samples_per_panel=8,compiled_contract=device_info.get('resident_secondary_light_budget'),
                fragment_sha256=self.device.shader_sha256.get('frag'),
                scope='per-panel proposal budgets, not measured ray counts or a universal quality guarantee'),
            area_light_brdf_samples_per_panel=8,
            geometry_residency=('static indexed meshes; shared CUDA instance matrices per world publication'
                                if getattr(self.device, '_shared_cuda_device', None) is not None else
                                ('static indexed meshes; per-frame instance matrices' if self.resident
                                 else 'expanded world triangles per capture')),
            msaa=dict(self.msaa_info),
            primary_visibility=("4-sample Vulkan color raster; independent pixel-center sensors" if self.msaa_info["actual_color_samples"]==4 else
                                "single-sample Vulkan raster, two-sided opaque triangles"),
            lighting=('native GGX/Smith/Schlick plus explicit resident studio shader' if self.studio else
                      'direct GGX/Smith/Schlick metallic-roughness; no ambient or IBL'),
            studio=deepcopy(self.studio),
            environment=deepcopy(self.environment),
            shadows=('GPU fragment Vulkan hardware ray queries against BLAS/TLAS; primary visibility remains raster' if self.shadow_mode=='ray_query' else
                     ('native resident finite-emitter visibility via mesh BVH; see bound shader' if self.studio
                     else ('GPU fragment hard-shadow mesh BVH rays' if self.resident
                           else 'GPU fragment hard-shadow triangle rays'))),
            shadow_bias_m=1e-5,
            minimum_perceptual_roughness=0.045,
            exposure=self.exposure,
            display=('clamp linear exposure to [0,1], then IEC sRGB once' if self.display_info['display_transform']=='clip'
                     else 'nonnegative linear exposure, Khronos PBR Neutral, then IEC sRGB once'),
            **self.display_info,
            readback='explicit synchronous host-visible staging after fence; actual flags in resident_readback when available',
            readback_channels_mode=('compact requested attachments' if self.resident and self.limits.get('resident_render_planes_available',False)
                                    else 'legacy all attachments'),
            published_ownership='immutable CPU bytes; private resident host buffer may be reused after each copy',
            attachment_formats=["RGBA32F -> GPU display -> RGBA8_UNORM" if getattr(self.progressive_history,"single_frame",False) else "RGBA32F -> GPU mean -> RGBA8_UNORM" if self.progressive_history else "RGBA8_UNORM", "R32_SFLOAT", "R32_UINT", "R8_UINT"],
            last_passes=list(self.last_passes),
            last_request=self.last_request,
            stage_execution=(("raster pixel-center sensors + fullscreen stratified camera rays + independent bounded Fresnel paths + scene-linear HDR box mean + one GPU display conversion" if self.dielectric_info.get("rgb_fullscreen",False) else "raster pixel-center sensors + bounded smooth dielectric RGB ray paths + GPU HDR/display") if self.dielectric_info else "visibility raster + direct lighting/sensors + single-frame GPU HDR/display compute" if getattr(self.progressive_history,"single_frame",False) else "visibility raster + bounded indirect lighting/sensors + GPU linear mean/display compute" if self.progressive_history else "visibility raster + fused fragment shadows/lighting/display/sensors") + ("; first/reset RGB adds direct-guide raster and guided display" if self.spatial_info else ""),
            lifecycle_counts="DLL-wide owned contexts, frames, and explicit Vulkan handles; pools own descriptor sets",
            path_trace=False,
            textures=self.textures is not None,
            texture_assets=deepcopy(self.textures),
            normal_maps=deepcopy(self.normal_info),
            reflection=deepcopy(self.reflection_info),
            indirect=indirect,
            environment_sampling=sampling,
            progressive=(self.progressive_history.diagnostics() if self.progressive_history and not getattr(self.progressive_history,'single_frame',False) else None),
            linear_output=(self.progressive_history.diagnostics() if getattr(self.progressive_history,'single_frame',False) else None),
            spatial_filter=(deepcopy(self.spatial_info) if self.spatial_info is not None else
                            dict(mode='none', last_capture_filtered=False, filtered_captures=0)),
            dielectric=(dict(deepcopy(self.dielectric_info),last_gpu=device_info.get('resident_dielectric_info')) if self.dielectric_info else None),
            physics_steps=0,
        )

    def close(self):
        self.device.close()


@dataclass(frozen=True, slots=True, eq=False)
class DevicePoseExposure:
    """Source identity and committed time for camera requests during one publication."""

    key: FrameKey
    time_s: float


@dataclass(slots=True)
class _DevicePosePublication:
    exposure: DevicePoseExposure
    lease: object
    workspace: object
    frame: object
    binding: object
    packed: object
    camera_poses: dict[int, Pose]


class NativeRenderSession(ValidatedRenderSession):
    """Checked session with native-specific device/provenance diagnostics."""

    def __init__(self, scene, delegate, *, shared_cuda_device=None):
        super().__init__(scene, delegate)
        self._shared_cuda_device = shared_cuda_device
        self._active_device_poses = None
        self._published_device_pose_batches = 0
        self._submitted_device_image_batches = 0
        self._device_image_status_d2h_bytes = 0

    def read_stage_timing(self):
        """Return optional bounded timing of the last RGB submission group.

        Requires NativeBackend(stage_timing=True). Scheduling completion is not
        optical acceptance. Sensors retain the prior RGB receipt; normal close
        retains the last live copy. No pixels or histories are changed.
        """
        with self._lock:
            from ._native_stage_timing import query_stage_timing
            return query_stage_timing(self._delegate.device)

    def publish_device_poses(self, binding, workspace, snapshot, *, producer_stream, time_s=None):
        """Publish one world's accepted pose once and expose it to any number of cameras."""
        return self._publish_world(binding, workspace, snapshot, producer_stream, time_s)

    def publish_packed_device_poses(self, packed_batch, workspace, world_key):
        """Lend one world from a multi-world pack, rechecking its source at acquisition."""
        from ..device_pose_packing import _PackedVisualWorlds

        if not isinstance(packed_batch, _PackedVisualWorlds):
            raise TypeError("expected a packed DeviceVisualBatchBinding publication")
        binding, records, camera_poses = packed_batch._view(world_key)
        return self._publish_world(binding, workspace, packed_batch.snapshot, packed_batch.stream, None,
                                   (records, camera_poses))

    @contextmanager
    def _publish_world(self, binding, workspace, snapshot, producer_stream, time_s, prepared=None):
        with ExitStack() as pending:
            with self._lock:
                self._check_open()
                if self._shared_cuda_device is None:
                    raise UnsupportedRequestError("device poses require a shared_cuda_device session")
                if self._active_device_poses is not None:
                    raise RuntimeError("a device pose publication is already active")
                if binding.scene is not self._scene:
                    raise ValueError("device binding belongs to a different visual scene")
                if len(binding.camera_mounts) != self._delegate.device._shared_camera_capacity:
                    raise ValueError("camera mount count differs from shared camera capacity")
                key = binding.frame_key(snapshot)
                source_time = workspace.accepted_frame_time(snapshot.frame, binding.world_key)
                if time_s is not None and time_s != source_time:
                    raise ValueError("exposure time differs from the accepted physics clock")
                import torch

                ordinal = self._shared_cuda_device
                if (not isinstance(producer_stream, torch.cuda.Stream)
                        or producer_stream.device != torch.device("cuda", ordinal)
                        or producer_stream == torch.cuda.default_stream(ordinal)):
                    raise ValueError("pose producer needs a non-default CUDA stream on the matched device")
                exchange = self._delegate.device.open_shared_matrices(cuda_device=ordinal)
                if prepared is None:
                    with torch.cuda.stream(producer_stream):
                        packed = binding.pack(snapshot)
                    camera_poses = {}
                else:
                    packed, camera_poses = prepared
                lease = pending.enter_context(exchange.publish(packed, producer_stream=producer_stream))
                workspace.accepted_frame_time(snapshot.frame, binding.world_key)
                exposure = DevicePoseExposure(key, source_time)
                self._active_device_poses = _DevicePosePublication(
                    exposure, lease, workspace, snapshot.frame, binding, packed, camera_poses)
            try:
                yield exposure
            finally:
                with self._lock:
                    try:
                        pending.close()
                    finally:
                        self._active_device_poses = None

    def _current_publication(self, exposure):
        self._check_open()
        active = self._active_device_poses
        if active is None or exposure is not active.exposure:
            raise ValueError("foreign or expired device pose exposure")
        active.workspace.accepted_frame_time(active.frame, active.binding.world_key)
        return active

    def mounted_camera(self, exposure, camera_id, *, width, height, fx_px, fy_px, cx_px, cy_px, near_m, far_m):
        """Resolve public metadata once per mount and exposure. Vulkan reads the view on device."""
        with self._lock:
            active = self._current_publication(exposure)
            slot = active.binding.camera_slot(camera_id)
            if slot is None:
                raise ValueError("unknown device camera mount")
            if slot not in active.camera_poses:
                active.camera_poses[slot] = active.binding.camera_metadata(active.packed, slot)
            return Camera(camera_id, exposure.key, active.camera_poses[slot], width, height, fx_px, fy_px, cx_px, cy_px,
                          near_m, far_m)

    def _device_camera_slot(self, active, request):
        self._check_request(request)
        if active.exposure.key != request.camera.frame_key:
            raise ValueError("camera frame key differs from the device pose publication")
        if not self._supported(request):
            raise UnsupportedRequestError("unsupported camera request for shared raster")
        slot = active.binding.camera_slot(request.camera.id)
        if slot is not None and active.camera_poses.get(slot) != request.camera.world_pose:
            raise ValueError("mounted camera metadata differs from this publication")
        return slot

    def capture_device_poses(self, exposure, request):
        """Draw a camera from an active publication, preserving normal sensor validation."""
        with self._lock:
            active = self._current_publication(exposure)
            slot = self._device_camera_slot(active, request)
            camera_kwargs = {} if slot is None else dict(shared_camera_index=slot)
            result = self._delegate.capture(exposure, request, shared_matrices=active.lease, **camera_kwargs)
            active.workspace.accepted_frame_time(active.frame, active.binding.world_key)
            return self._validate_publication(result, exposure.key, exposure.time_s, request)

    def _shared_batch_inputs(self, exposure, requests):
        active = self._current_publication(exposure)
        if isinstance(requests, (Mapping, Set, str, bytes)):
            raise TypeError("camera batch requests must be an ordered iterable of CaptureRequest")
        views = tuple(islice(requests, MAX_VIEWS + 1))
        if not 1 <= len(views) <= MAX_VIEWS:
            raise ValueError(f"camera batch requires 1..{MAX_VIEWS} views")
        slots = tuple(self._device_camera_slot(active, request) for request in views)
        if sum(r.camera.width * r.camera.height for r in views) > MAX_TOTAL_PIXELS:
            raise ValueError("camera batch total pixel budget exceeded")
        self._current_publication(exposure)
        return active, views, slots

    def capture_device_poses_batch(self, exposure, requests) -> tuple[Capture, ...]:
        """Capture 1..16 ordered fixed or mounted views in one native submission.

        Requests share the active world exposure and a combined budget of 4096**2
        pixels. View dimensions and channels may differ. The entire tuple is
        validated before publication, and each plane owns its immutable bytes.
        """
        with self._lock:
            active, views, slots = self._shared_batch_inputs(exposure, requests)
            results = self._delegate.capture_shared_batch(exposure, views, shared_matrices=active.lease,
                                                          shared_camera_indices=slots)
            if not isinstance(results, tuple) or len(results) != len(views):
                raise ValueError("native camera batch returned the wrong number or type of captures")
            checked = tuple(self._validate_publication(result, exposure.key, exposure.time_s, request)
                            for result, request in zip(results, views, strict=True))
            self._current_publication(exposure)
            self._published_device_pose_batches += 1
            return checked

    def capture_device_poses_device_batch(self, exposure, requests, *, consumer_stream):
        """Submit an ordered world and return owned device images with a completion event."""
        from ..device_images import check_image_stream, publish_device_images

        with self._lock:
            active, views, slots = self._shared_batch_inputs(exposure, requests)
            check_image_stream(consumer_stream, self._shared_cuda_device)
            planes = self._delegate.capture_shared_device_batch(views, slots, active.lease, consumer_stream)
            ticket = publish_device_images(active, views, planes, self._instance_ids, consumer_stream)
            self._device_image_status_d2h_bytes += int(any(
                channel is not Channel.RGB for view in views for channel in view.channels))
            self._current_publication(exposure)
            self._submitted_device_image_batches += 1
            return ticket

    def close(self):
        with self._lock:
            if self._active_device_poses is not None:
                raise RuntimeError("release the active device pose publication before closing")
            if self._shared_cuda_device is not None and isinstance(self._close_error, TimeoutError):
                # A native fence timeout retains ownership. Keep public capture
                # closed while allowing the device to finish its pending release.
                try:
                    self._delegate.close()
                except BaseException as error:
                    self._close_error = error
                    raise
                self._close_error = None
                return
            super().close()

    def diagnostics(self):
        with self._lock:
            return dict(self._delegate.diagnostics(), published_device_pose_batches=self._published_device_pose_batches,
                        submitted_device_image_batches=self._submitted_device_image_batches,
                        device_image_status_d2h_bytes=self._device_image_status_d2h_bytes)


    def capture(self, frame, request):
        # Native computation completes before the public Capture/scene gates.
        # Commit HOST history only after those gates; a rejected publication
        # discards the GPU mean rather than carrying unpublished data forward.
        with self._lock:
            if self._shared_cuda_device is not None:
                self._check_open()
                raise UnsupportedRequestError("use capture_device_poses on a shared pose session")
            try:
                result = super().capture(frame, request)
                settling_info = None
                spatial = getattr(self._delegate, 'spatial_info', None)
                if spatial is not None and spatial['mode'] == 'guided_settling':
                    # Diagnostics are part of publication: failure must discard
                    # the just-computed RGB batch before HOST history commits.
                    settling_info = query_settling(self._delegate.device)
            except BaseException:
                if (getattr(self._delegate, "_progressive_pending_publication", None) is not None or
                        getattr(getattr(self._delegate,"progressive_history",None),"dielectric_accumulation",False) or
                        getattr(self._delegate,"guides_enabled",False)):
                    device = self._delegate.device
                    device._progressive_reset(device._handle)
                    self._delegate.progressive_history.reset('failed_capture')
                    if self._delegate.spatial_info is not None:
                        self._delegate.spatial_info['last_capture_filtered'] = False
                        if self._delegate.spatial_info['mode'] == 'guided_settling':
                            self._delegate.spatial_info.update(last_batch=0, last_filtered_fraction=0., scheduled_filtered_fraction=0., last_filtered_primary_samples=0)
                    self._delegate._progressive_pending_publication = None
                raise
            pending = getattr(self._delegate, "_progressive_pending_publication", None)
            if pending is not None:
                self._delegate.progressive_history.commit(*pending)
                self._delegate._progressive_pending_publication = None
            spatial = getattr(self._delegate, 'spatial_info', None)
            if spatial is not None:
                filtered = pending is not None and self._delegate.progressive_history.batches == 1
                spatial['last_capture_filtered'] = filtered
                if spatial['mode'] == 'guided_settling':
                    n = self._delegate.progressive_history.batches if pending is not None else 0
                    info = settling_info
                    filtered = n > 0 and n < 16
                    spatial.update(
                        last_batch=n, last_capture_filtered=filtered,
                        last_filtered_fraction=info['last_filtered_fraction'],
                        scheduled_filtered_fraction=settling_fraction(n) if n else 0.,
                        last_filtered_primary_samples=16*n if filtered else 0,
                    )
                    spatial['filtered_primary_samples'] += 16*n if filtered else 0
                spatial['filtered_captures'] += int(filtered)
            return result

    def reset_accumulation(self):
        """Discard this session's progressive history; next RGB repeats batch zero."""
        with self._lock:
            self._check_open()
            delegate = self._delegate
            if delegate.progressive_history is None or getattr(delegate.progressive_history,'single_frame',False):
                raise UnsupportedRequestError('reset_accumulation requires progressive=True')
            if delegate.device._progressive_reset(delegate.device._handle):
                raise RuntimeError(delegate.device._error())
            delegate.progressive_history.reset()
            if delegate.spatial_info is not None:
                delegate.spatial_info['last_capture_filtered'] = False
                if delegate.spatial_info['mode'] == 'guided_settling':
                    delegate.spatial_info.update(last_batch=0, last_filtered_fraction=0., scheduled_filtered_fraction=0., last_filtered_primary_samples=0)

    def set_directional_lights(self, lights):
        """Atomically override 0..4 lights in a progressive or linear-output session."""
        with self._lock:
            self._check_open()
            if self._delegate.progressive_history is None:
                raise UnsupportedRequestError('set_directional_lights requires progressive=True or linear_output=True')
            if not isinstance(lights, tuple) or any(not isinstance(light, DirectionalLight) for light in lights):
                raise TypeError('lights must be a tuple of DirectionalLight')
            if len(lights) > 4:
                raise ValueError('at most four directional lights are supported')
            for light in lights:
                DirectionalLight(light.direction, light.illuminance)
                length = math.hypot(*light.direction)
                values = (*[x / length for x in light.direction], *light.illuminance)
                if any(not math.isfinite(ct.c_float(x).value) for x in values):
                    raise ValueError('directional light is not finite in FP32')
            if ((getattr(self._delegate.progressive_history,'dielectric_accumulation',False) or self._delegate.guides_enabled)
                    and lights!=self._delegate.effective_lights):
                if self._delegate.device._progressive_reset(self._delegate.device._handle):
                    raise RuntimeError(self._delegate.device._error())
                self._delegate.progressive_history.reset('lights')
            self._delegate.effective_lights = lights

    def read_spatial_guide(self):
        """Copy the latest filtered RGB exposure guide; never advances sampling."""
        with self._lock:
            self._check_open()
            delegate = self._delegate
            if delegate.spatial_info is None or not delegate.spatial_info['last_capture_filtered']:
                raise UnsupportedRequestError('read_spatial_guide requires the latest accepted capture to be filtered RGB')
            width, height = delegate.progressive_history.key['extent']
            output = (ct.c_ubyte * (width * height * 4))()
            if delegate.device._spatial_read(delegate.device._handle, output, ct.sizeof(output)):
                raise RuntimeError(delegate.device._error())
            return dict(width=width, height=height, format='RGBA8_UNORM',
                        space='display-srgb-direct', data=bytes(output))

    def read_linear_frame(self):
        """Copy the last accepted single-frame HDR RGB exposure, without sampling.

        RGBA32F_LE contains scene-linear radiance before exposure/display mapping.
        Alpha is one, not opacity or coverage. Sensor-only captures preserve it;
        failed RGB publication invalidates it. Requires linear_output=True.
        """
        with self._lock:
            self._check_open()
            delegate = self._delegate
            history = delegate.progressive_history
            if history is None or not getattr(history,'single_frame',False) or not history.batches:
                raise UnsupportedRequestError('read_linear_frame requires an accepted linear_output RGB exposure')
            width,height = history.key['extent']
            output = (ct.c_ubyte * (width*height*16))()
            if delegate.device._progressive_read(delegate.device._handle,output,ct.sizeof(output)):
                raise RuntimeError(delegate.device._error())
            return dict(width=width,height=height,format='RGBA32F_LE',
                        space='scene-linear-before-exposure',alpha='constant-one',
                        primary_visibility_samples=(delegate.dielectric_info.get('camera_samples',1) if delegate.dielectric_info else 1),
                        sensor_visibility_samples=1,exposure=delegate.exposure,
                        dielectric_samples_per_pixel=(delegate.dielectric_info['samples_per_pixel'] if delegate.dielectric_info else None),
                        camera_samples_per_pixel=(delegate.dielectric_info.get('camera_samples',1) if delegate.dielectric_info else 1),
                        max_fresnel_paths_per_pixel=(delegate.dielectric_info.get('max_paths_per_pixel') if delegate.dielectric_info else None),
                        rgb_ray_jitter_px=(delegate.dielectric_info['rgb_ray_jitter_px'] if delegate.dielectric_info else 0.),
                        rgb_ray_sampling=(delegate.dielectric_info['rgb_ray_sampling'] if delegate.dielectric_info else 'pixel-center'),
                        sensor_visibility='pixel-center first geometric boundary',
                        data=bytes(output),**_linear_exposure_metadata(history,delegate.dielectric_info))

    def read_denoising_guides(self,*,accumulated=True,allow_partial=False):
        """Read noisy terminal guides matching the accepted RGB raw/mean history.

        The guides identify opaque terminals after dielectric events, not the
        unchanged first-boundary sensor IDs. Mean normals remain unnormalized.
        """
        with self._lock:
            self._check_open();delegate=self._delegate;history=delegate.progressive_history
            if not delegate.guides_enabled or history is None or not history.batches or history.key is None:
                raise UnsupportedRequestError('read_denoising_guides requires matching accepted RGB history and dielectric_guides=True')
            if type(allow_partial) is not bool:raise TypeError('allow_partial must be bool')
            adaptive_metadata=_adaptive_exposure_metadata(delegate,raw=not accumulated,allow_partial=allow_partial)
            result=read_guides(delegate.device,accumulated=accumulated)
            if result['rgb_history_batches']!=history.batches or (result['width'],result['height'])!=history.key['extent']:
                raise RuntimeError('native denoising guides do not match the accepted RGB history')
            result.update(_linear_exposure_metadata(history,delegate.dielectric_info))
            result.update(adaptive_metadata)
            return result

    def read_sampling_stats(self):
        """Read same-exposure actual counts/mask and separate pilot/work costs."""
        with self._lock:
            self._check_open();delegate=self._delegate;history=delegate.progressive_history
            if getattr(history,'adaptive',None) is None or not history.batches:
                raise UnsupportedRequestError('sampling statistics require an accepted adaptive production capture')
            _adaptive_exposure_metadata(delegate)
            result=read_sampling(delegate.device)
            result.update(_linear_exposure_metadata(history,delegate.dielectric_info))
            return result

    def read_linear_batch(self,*,allow_partial=False):
        """Copy the latest independent dielectric RGB batch, before exposure.

        Accumulating capture RGB displays the mean. This separate raw image is
        retained across successful sensor-only captures and never advances RNG.
        """
        with self._lock:
            self._check_open();delegate=self._delegate;history=delegate.progressive_history
            if not getattr(history,'dielectric_accumulation',False) or not history.batches:
                raise UnsupportedRequestError('read_linear_batch requires an accepted dielectric accumulation batch')
            if type(allow_partial) is not bool:raise TypeError('allow_partial must be bool')
            adaptive_metadata=_adaptive_exposure_metadata(delegate,raw=True,allow_partial=allow_partial)
            width,height=history.key['extent'];output=(ct.c_ubyte*(width*height*16))()
            if delegate.device._dielectric_batch_read(delegate.device._handle,output,ct.sizeof(output)):
                raise RuntimeError(delegate.device._error())
            result=dict(width=width,height=height,format='RGBA32F_LE',space='scene-linear-before-exposure',
                source='single independent dielectric batch',batches=1,
                camera_samples_per_pixel=history.camera_samples,
                sensor_visibility='pixel-center first geometric boundary',alpha='one, not opacity/coverage',data=bytes(output),
                **_linear_exposure_metadata(history,delegate.dielectric_info))

            result.update(adaptive_metadata)
            if adaptive_metadata:result['alpha']='one for active production samples, zero for inactive pixels; not opacity'
            return result

    def read_linear_mean(self):
        """Read the current GPU mean without a new exposure or sample batch."""
        with self._lock:
            self._check_open()
            delegate = self._delegate
            history = delegate.progressive_history
            if history is None or getattr(history,'single_frame',False) or not history.batches:
                raise UnsupportedRequestError('read_linear_mean requires an accumulated RGB exposure')
            width, height = history.key['extent']
            output = (ct.c_ubyte * (width * height * 16))()
            if delegate.device._progressive_read(delegate.device._handle, output, ct.sizeof(output)):
                raise RuntimeError(delegate.device._error())
            result=dict(width=width, height=height, batches=history.batches,
                        primary_samples_per_pixel=(history.camera_samples if getattr(history,'dielectric_accumulation',False) else 16) * history.batches,
                        source='scene-linear accumulated mean',
                        nominal_fresnel_path_budget_per_pixel=(history.camera_samples*history.fresnel_samples*history.batches if getattr(history,'dielectric_accumulation',False) else None),
                        format='RGBA32F_LE', space='scene-linear-before-exposure', data=bytes(output),
                        **_linear_exposure_metadata(history,delegate.dielectric_info))

            result.update(_adaptive_exposure_metadata(delegate))
            return result

class NativeBackend:
    """Open one real Vulkan raster session; unsupported paths never fall back.

    Paths are explicit build/install artifacts. With no override, the loader
    searches only the package's private _native directory, never another engine.
    Validation is opt-in and requires the requested Khronos layer to exist.
    resident=True requires the resident ABI and shaders, uploads indexed assets
    once, and submits rigid instance matrices per frame. The default False keeps
    the original ABI2-only library contract; neither mode falls back to the other.
    shared_cuda_device selects a same-GPU Win32 matrix buffer. Publish device
    poses once per world endpoint, then use capture_device_poses for each camera.
    Software shadows traverse the current instances and their static mesh BVHs.
    Hardware shadows build or update the TLAS from device-produced instances once
    per publication. Both paths support single-sample and four-sample color.
    shared_camera_capacity appends 0..64 mounted-camera matrix records after the
    visual instances. Its default of zero uses ordinary host camera uniforms.
    studio=StudioLighting(...) is separately opt-in and requires the resident
    studio export. None retains only the declared scene lights.
    shadow_mode='ray_query' additionally requires resident=True, the hardware
    extension and dedicated shaders. Default 'software' retains the old path;
    an unsupported hardware request never falls back.
    area_light_grid=4 or 8 selects a separate resident fragment shader with
    midpoint panel integration; default 2 retains the original shader artifact.
    secondary_area_light_grid=None inherits it. Explicit equality uses the same
    original artifact; the sole split option is 8/2 with resident ray_query.
    That option keeps visible/direct-guide integration at 8 and terminal hits at
    2, retaining eight GGX proposals and matched MIS normalization per panel.
    BRDF samples remain eight. Missing dense artifacts never fall back.
    reflection_mode='single_bounce' requires resident hardware ray query and a
    separate shader ABI. Only uploaded metallic>=.99 / roughness factor<=.10
    surfaces emit ideal mirror rays; zero receivers is legal. Hits use terminal
    lighting, misses keep the environment. No rough reflection or recursion.
    reflection_mode='rough_specular' traces bounded, deterministic GGX lobe
    samples on opaque surfaces, including nonmetals. rough_reflection_samples
    is 1..16 per lobe (default 4). Clearcoat has its own incident-light estimate.
    For opaque ray-query footprint captures, indirect_mode='ambient_occlusion'
    replaces diffuse fill with visible sky. 'occluded_bounce' also returns
    hit radiance with up to two diffuse bounces and secondary sky visibility.
    texture_prefilter_sigma widens the periodic material prefilter in source
    texels (0..4). Use zero for the unmodified sample footprint.
    indirect_mode='diffuse_bounce' replaces diffuse IBL with sixteen stratified
    cosine samples of terminal nearest-hit light / raw environment. uint32 seed
    is stable at pixel XY, with no frame accumulation. Compatible progressive
    shaders and nonconstant positive directional maps instead use an 8+8 cosine/
    environment balance-MIS proposal budget; diagnostics expose actual native
    compatibility and activation separately. Constant/black maps and genuinely
    old shaders retain cosine sampling. Requires hardware resident shaders;
    may combine with single_bounce specular. Default none needs no ABI.
    progressive=True adds GPU RGBA32F scene-linear averaging before exposure and
    display, with indirect_bounces=1 or 2 and sixteen primary paths per batch.
    The second hop takes only one continuation per path. This opt-in requires
    MSAA1 and compatible compute/fragment/sky artifacts. Up to 4096 static RGB
    batches accumulate; camera/world/epoch/extent/node/light changes reset them.
    Non-RGB captures leave history alone. reset_accumulation starts batch zero;
    read_linear_mean explicitly copies the last accepted RGB mean without a new
    exposure. Static materials/panels belong to a session; direction lights may
    be changed atomically with set_directional_lights in progressive sessions.
    spatial_filter='guided' is an explicit progressive-only first/reset RGB
    preview: same-ID/valid, relative depth .003 and direct-guide RGB8 difference
    <=2 gate a 5x5 binomial kernel. The current direct/environment guide uses
    an extra GPU raster pass only on the first batch, including its shadow tests.
    Raw mean and later RGB batches use the original primary shader unchanged.
    A separate compute ABI and guide image are required; old devices
    never silently approximate it. read_spatial_guide is explicit debug readback.
    spatial_filter='guided_settling' filters the complete unexposed raw mean
    with fraction 1-sqrt((n-1)/15) for RGB batches n=1..15; n>=16 is unfiltered.
    A second compute dispatch reads the finished mean after a real GPU barrier.
    The guide belongs to RGB history, surviving sensor-only target recreation.
    First output matches guided; the sixteenth onward matches none. Both anchors
    preserve the raw mean and sensors exactly. This mode needs its own optional ABI.
    linear_output=True retains a single-frame GPU RGBA32F image before exposure,
    with one GPU display conversion. Opaque mode requires independent resident
    software direct lighting and MSAA1; no averaging, indirect bounce or shared poses.
    Explicit dielectric_mode=smooth instead uses ray_query and the same HDR output.
    read_linear_frame() explicitly copies the last accepted RGB exposure.
    Sensor-only captures preserve it; failed RGB publication invalidates it.
    texture_filtering='footprint' on opaque resident scenes uses per-pixel UV
    derivatives, anisotropic semantic mips, normal variance for base and coat,
    and centroid interpolation at MSAA edges. Single-bounce texture footprints
    use a projected pixel cone. The dielectric path uses FP32 field shaders.
    This path uses fullscreen camera rays in smooth or GGX dielectric mode.
    Ray differentials describe the original camera stratum, never shrink with
    accumulation batches, and project through smooth reflection/refraction.
    Colour-only minification uses bounded anisotropic linear-colour mip taps.
    Normal and roughness L0 retain the authored raw bilinear fields. Resolved
    cells preserve the point estimator; unresolved cells integrate complete
    joint colour/normal/roughness BRDFs at texture_field_samples=4/16/64 nodes.
    The default texture_field_sampling='stratified' uses an independent pixel,
    batch, camera/path and terminal-slot namespace, with equal weights. 'gauss'
    retains the deterministic diagnostic control. Neither advances ray RNG.
    Node placement restores the original stratum centre using its UV Jacobian.
    Geometry and light visibility share the actual hit. Full transport jointly
    reconstructs view direction at the same material nodes, without a second
    angular box, K-fold visibility queries or moment-based radiance replacement.
    Guides average the same reconstruction nodes without throughput weighting
    or renormalizing the mean normal. Illegal geometry fails closed; unknown
    derivatives use the explicit conservative filtering approximations below.
    Stratified full transport retains source-HDR resolution in a dedicated
    linear equirectangular image, repeat-U/clamp-V with original yaw once.
    It is independent of the unchanged material GGX-prefilter cube. Continuous same-u
    fixed-Ng JVPs propagate rough-ray footprints with finite axis guards.
    Unstable branch/chart/critical footprints use explicit broadest-mip and
    full-period K64 field approximations, tracked separately from ray counts.
    This local reconstruction does not certify visibility over a whole cell.
    Gauss retains the earlier smooth-only diagnostic path. Legacy is unchanged.
    dielectric_mode=smooth enables bounded stochastic smooth-solid transport.
    It requires resident ray_query, linear_output, MSAA1, white base color,
    roughness zero and full transmission. It supports strict nested boundaries;
    initial water/glass camera media are explicit outer-to-inner instance IDs.
    Default RGB uses one fixed seed/pixel micro-jitter within +/-0.025px.
    dielectric_camera_samples=4/16/64 instead stratifies the complete pixel in a
    fullscreen RGB pass, re-intersecting each camera ray and box-averaging linear
    HDR before one display conversion. dielectric_samples independently controls
    Fresnel paths; their product must be <=256. Resolution/events also have an
    explicit uint32 optical-counter budget; no silent sample reduction.
    dielectric_smooth_normals=True uses validated interpolated optical normals
    with complete geometric-normal fallback. Sensor depth/ID/valid always remain
    pixel-center first geometry, not refracted-background labels. No rough
    BTDF, thin wall, caustics, arbitrary overlap or automatic camera containment.
    Event limits and straight-ray shadow approximations are explicit diagnostics.
    dielectric_mode='ggx' selects separate single-scatter isotropic GGX/Smith
    VNDF shaders. Alpha=r*r; r0 retains the original delta/RNG contract. Nonzero
    r must be in [.02,1], IORs in [1,4], with exact matched IOR or symmetric
    abs(ni-nt)/max(ni,nt)>=.05 in both original request and uploaded FP32. All
    possible surrounding media admitted by the existing exterior-IOR contract
    are checked before native creation. In GGX mode dielectric_smooth_normals
    applies ONLY to r0; r>0 always uses Ng and does not claim a rough Ns energy
    correction. Thin walls, partial transmission and surface tint remain unsupported.
    GGX supports stratified full footprints; adaptive and Gauss-footprint
    combinations remain explicitly unsupported.
    Three independent open rough uniforms have no legacy Fresnel stratification.
    Invalid macro-hemisphere samples are zero-contribution model-null paths,
    retained in RGB/AOV denominators; no resampling. Numerical unsupported sets
    fatal2048 and rejects publication. No arbitrary light/energy clamp is used.
    Throughput is f*abs(cos)/mixture_pdf with radiance eta-squared exactly once;
    single-scatter masking may lose energy. Straight-shadow approximation is
    unchanged and does not implement rough shadow connections or caustics.
    GGX noisy guides use explicit ABI2/64-byte records, appending separate null
    coverage to the legacy48 fields; old schemas must reject the new format.
    dielectric_accumulation=True independently resamples each accepted batch and
    keeps separate raw-batch/mean GPU FP32 images; capture RGB displays the mean.
    read_linear_batch/read_linear_mean distinguish the two. The complete frame
    key/time, camera, transforms, lights and extent reset history; even revision-
    only changes reset. Repeat the same exposure to accumulate up to4096 batches.
    Failed captures discard history; reset_accumulation repeats batch zero.
    There is no motion reprojection or averaging across distinct movie frames.
    dielectric_tile_size=None uses 64px independent GPU submissions for GGX
    already configured with unique fullscreen camera integration. Explicit 0
    retains monolithic recording; 32/64/128/256 require that same fullscreen
    path. Scissors preserve global pixel coordinates and all optical samples.
    Status/budgets reset once and RGB/guide/history publish only after the full
    exposure completes. Smooth/raster-only defaults keep their original path.
    Pixel area is bounded, not arbitrary optical execution time.

    dielectric_guides=True adds optional noisy terminal albedo/world-normal/path
    guides with exactly the RGB camera/Fresnel/batch weights. Read with
    read_denoising_guides(accumulated=False/True); cleanAux is explicitly false.
    It requires a fullscreen RGB pass (camera_samples>1 or accumulation).
    FP64 interval candidate bundles require shaderFloat64. Their interval error
    model assumes binary64 scalar arithmetic; finite same-fragment probes record
    measured device/driver/compiler/bundle evidence, not a Vulkan-wide guarantee.
    A bounded recovery triggers before a straight-shadow membership failure.
    It recomputes the entire original shadow call using ordered FP64 geometry
    intervals and segment lengths, replacing speculative prefix throughput.
    Per call:65536 triangles/64 hits; per-draw recovered-call budget is
    reported by diagnostics (layout2:4, layout3:16). Newer bundles also recover
    main membership failures by replaying the uncommitted camera sample from
    its original ray/stack/RNG with bounded interval-BVH nearest interfaces.
    Recovered main paths preserve double physical segments across Snell and
    reflection; matched-IOR straight segments retain the original ray cursor.
    Main limits:32 activation requests/256 nearest queries per draw, each query
    at most16384 nodes/4096 triangles; each recovered sample at most33 queries.
    Budget exhaustion or unresolved intervals reject publication. Explicit old
    shader bundles retain their declared legacy or outside-only recovery behavior.

    dielectric_adaptive=True or DielectricAdaptiveSampling(...) is experimental:
    independent private pilot captures freeze a bounded production schedule;
    pilot colors never enter production RGB/AOV means. Periodic exploration is
    finite and does not guarantee every rare event. read_sampling_stats exposes
    actual counts and pilot+production costs. Inactive raw pixels require explicit
    allow_partial=True plus the same-batch activity mask; mean stays valid.
    Thresholds use exposure-before-display luminance. For the conditional
    no-stopping-bias claim, choose the global production count without inspecting
    production image values. Defaults remain fixed-budget accumulation.
    display_transform='pbr-neutral' requires a declared resident display ABI;
    default 'clip' preserves the previous output and never probes that extension.
    dielectric_camera_samples_per_submit=0 preserves whole-camera draws. A
    positive integer smaller than dielectric_camera_samples explicitly partitions
    every spatial tile into complete contiguous sample ranges, retaining the
    global sample indices/RNG and online RGB/guide accumulation order. Requires
    tiled full-stratified GGX, accumulation, GUIDE64 and no adaptive sampling.
    It changes execution granularity, never the physical sample budget. Missing
    optional DLL capability is rejected before device creation. Explicit tile16
    likewise requires its optional native minimum-tile capability.
    stage_timing=True independently enables bounded resident CPU/GPU stage
    receipts, read through session.read_stage_timing() or device diagnostics.
    It changes no shaders, sampling, history or rendering schedule. Default False
    does not require optional DLL exports. Timings describe the last RGB native
    submission group, not optical acceptance; normal close retains its snapshot.
    """

    def __init__(
        self,
        *,
        library_path=None,
        shader_directory=None,
        device_index=0,
        validation=False,
        exposure=1.0,
        resident=False,
        shared_cuda_device=None,
        shared_camera_capacity=0,
        studio=None,
        shadow_mode='software',
        area_light_grid=2,
        secondary_area_light_grid=None,
        display_transform='clip',
        msaa_samples=1,
        reflection_mode='environment',
        rough_reflection_samples=None,
        indirect_mode='none',
        indirect_seed=0,
        progressive=False,
        linear_output=False,
        texture_filtering='legacy',
        texture_prefilter_sigma=0.0,
        texture_max_anisotropy=8,
        texture_field_samples=16,
        texture_field_sampling='stratified',
        dielectric_mode='none',
        dielectric_max_events=16,
        dielectric_samples=16,
        dielectric_camera_samples=1,
        dielectric_smooth_normals=False,
        dielectric_accumulation=False,
        dielectric_guides=False,
        dielectric_adaptive=False,
        dielectric_tile_size=None,
        dielectric_camera_samples_per_submit=0,
        stage_timing=False,
        dielectric_seed=0,
        dielectric_camera_media=(),
        indirect_bounces=1,
        spatial_filter='none',
    ):
        if isinstance(device_index, bool) or not isinstance(device_index, int):
            raise TypeError("device_index must be an integer, not bool")
        if not 0 <= device_index <= 2**32 - 1:
            raise ValueError("device_index must be a nonnegative uint32")
        if type(resident) is not bool:
            raise TypeError('resident must be bool')
        self.resident = resident
        from ._native_stage_timing import validate_stage_timing
        self.stage_timing=validate_stage_timing(stage_timing,resident=resident,shared_cuda_device=shared_cuda_device)
        if shared_cuda_device is not None:
            if type(shared_cuda_device) is not int or shared_cuda_device < 0:
                raise ValueError("shared_cuda_device must be a nonnegative CUDA ordinal")
            if not resident:
                raise UnsupportedRequestError("shared poses require a resident renderer")
        self.shared_cuda_device = shared_cuda_device
        from ._native_shared_matrices import validate_camera_capacity
        validate_camera_capacity(shared_camera_capacity, shared_cuda_device)
        self.shared_camera_capacity = shared_camera_capacity
        if not isinstance(display_transform, str):
            raise TypeError('display_transform must be clip or pbr-neutral')
        if display_transform not in ('clip', 'pbr-neutral'):
            raise ValueError('display_transform must be clip or pbr-neutral')
        if display_transform != 'clip' and not resident:
            raise ValueError('pbr-neutral display_transform requires resident=True')
        self.display_transform = display_transform
        if type(msaa_samples) is not int:
            raise TypeError('msaa_samples must be a strict integer, not bool')
        if msaa_samples not in (1,4):
            raise ValueError('msaa_samples must be 1 or 4')
        if msaa_samples!=1 and not resident:
            raise UnsupportedRequestError('4x MSAA requires resident=True')
        self.msaa_samples=msaa_samples
        if type(area_light_grid) is not int:
            raise TypeError('area_light_grid must be an integer, not bool')
        if area_light_grid not in (2, 4, 8):
            raise ValueError('area_light_grid must be 2, 4 or 8')
        if area_light_grid != 2 and not resident:
            raise UnsupportedRequestError('dense area-light quadrature requires resident=True')
        if not isinstance(shadow_mode,str):
            raise TypeError('shadow_mode must be software or ray_query')
        if shadow_mode not in ('software','ray_query'):
            raise ValueError('shadow_mode must be software or ray_query')
        if shadow_mode=='ray_query' and not resident:
            raise UnsupportedRequestError('hardware ray query shadows require resident=True')
        if not isinstance(reflection_mode,str):
            raise TypeError('reflection_mode must be environment, single_bounce or rough_specular')
        if reflection_mode not in ('environment','single_bounce','rough_specular'):
            raise ValueError('reflection_mode must be environment, single_bounce or rough_specular')
        if reflection_mode!='environment' and (not resident or shadow_mode!='ray_query'):
            raise UnsupportedRequestError(f'{reflection_mode} reflection requires resident=True and shadow_mode=ray_query')
        if rough_reflection_samples is not None:
            if reflection_mode!='rough_specular' or type(rough_reflection_samples) is not int or not 1<=rough_reflection_samples<=16:
                raise ValueError('rough_reflection_samples requires rough_specular and an integer from 1 to 16')
        self.rough_reflection_samples=4 if rough_reflection_samples is None else rough_reflection_samples
        self.reflection_mode=reflection_mode
        from ._native_indirect import TRANSPORT_SHADERS
        if not isinstance(indirect_mode, str):
            raise TypeError('indirect_mode must be a string')
        if indirect_mode not in ('none', 'diffuse_bounce', *TRANSPORT_SHADERS):
            raise ValueError('indirect_mode must be none, diffuse_bounce, ambient_occlusion or occluded_bounce')
        if indirect_mode in TRANSPORT_SHADERS and texture_filtering != 'footprint':
            raise UnsupportedRequestError('indirect visibility requires texture_filtering=footprint')
        from ..texture_filtering import validate_prefilter_sigma
        texture_prefilter_sigma = validate_prefilter_sigma(texture_prefilter_sigma)
        if texture_prefilter_sigma and (texture_filtering != 'footprint' or dielectric_mode in ('smooth', 'ggx')):
            raise UnsupportedRequestError('material prefilter requires opaque footprint textures')
        self.texture_prefilter_sigma = float(texture_prefilter_sigma)
        if type(indirect_seed) is not int:raise TypeError('indirect_seed must be a uint32 integer, not bool')
        if not 0<=indirect_seed<=2**32-1:raise ValueError('indirect_seed outside uint32')
        if indirect_mode!='none' and (not resident or shadow_mode!='ray_query'):
            raise UnsupportedRequestError('diffuse_bounce requires resident=True and shadow_mode=ray_query')
        self.indirect_mode,self.indirect_seed=indirect_mode,indirect_seed
        validate_filtering(texture_filtering,texture_max_anisotropy)
        if texture_filtering == 'footprint' and not resident:
            raise UnsupportedRequestError("footprint filtering requires resident=True (opaque, smooth or ggx)")
        self.texture_filtering=texture_filtering
        self.texture_max_anisotropy=texture_max_anisotropy
        if type(texture_field_samples) is not int or texture_field_samples not in (4,16,64):
            raise UnsupportedRequestError('texture_field_samples must be 4/16/64')
        self.texture_field_samples=texture_field_samples
        if texture_field_sampling not in ('gauss','stratified'):
            raise UnsupportedRequestError('texture_field_sampling must be gauss or stratified')
        self.texture_field_sampling=texture_field_sampling
        if texture_filtering=='footprint' and dielectric_mode=='ggx' and texture_field_sampling!='stratified':
            raise UnsupportedRequestError('GGX footprint transport requires stratified reconstruction')
        validate_dielectric_options(dielectric_mode,dielectric_max_events,dielectric_samples,
                                    dielectric_seed,dielectric_camera_media)
        validate_camera_options(dielectric_mode,dielectric_camera_samples,dielectric_smooth_normals,dielectric_samples)
        if dielectric_mode=="ggx" and dielectric_adaptive is not False:
            raise UnsupportedRequestError("GGX adaptive sampling is not supported in this slice")
        validate_accumulation_option(dielectric_accumulation,dielectric_mode)
        validate_guides_options(dielectric_guides,mode=dielectric_mode,camera_samples=dielectric_camera_samples,accumulation=dielectric_accumulation)
        adaptive=normalize_adaptive(dielectric_adaptive,mode=dielectric_mode,accumulation=dielectric_accumulation,camera_samples=dielectric_camera_samples,fresnel_samples=dielectric_samples)
        if dielectric_mode in ('smooth','ggx') and (not resident or shadow_mode!='ray_query' or not linear_output
                                          or progressive or indirect_mode!='none' or reflection_mode!='environment'
                                          or msaa_samples!=1 or shared_cuda_device is not None):
            raise UnsupportedRequestError('smooth dielectrics require independent resident ray_query linear_output MSAA1; no progressive/shared/indirect fallback')
        if type(linear_output) is not bool:
            raise TypeError('linear_output must be bool')
        if linear_output and (not resident or progressive or (shadow_mode!='software' and dielectric_mode not in ('smooth','ggx')) or indirect_mode!='none'
                              or reflection_mode!='environment' or msaa_samples!=1 or shared_cuda_device is not None):
            raise UnsupportedRequestError('linear_output requires independent resident software direct-light MSAA1; no progressive/shared/reflection/indirect fallback')
        self.linear_output = linear_output
        from ._native_work_schedule import resolve_tile_size
        self.dielectric_tile_size=resolve_tile_size(dielectric_tile_size,mode=dielectric_mode,
            camera_samples=dielectric_camera_samples,accumulation=dielectric_accumulation,filtering=texture_filtering)
        from ._native_camera_slices import validate_camera_slices
        self.dielectric_camera_samples_per_submit=validate_camera_slices(
            dielectric_camera_samples_per_submit,mode=dielectric_mode,camera_samples=dielectric_camera_samples,
            tile_size=self.dielectric_tile_size,accumulation=dielectric_accumulation,guides=dielectric_guides,
            adaptive=dielectric_adaptive,filtering=texture_filtering,field_sampling=texture_field_sampling)
        self.dielectric_mode=dielectric_mode
        self.dielectric_max_events=dielectric_max_events
        self.dielectric_samples=dielectric_samples
        self.dielectric_camera_samples=dielectric_camera_samples
        self.dielectric_smooth_normals=dielectric_smooth_normals
        self.dielectric_accumulation=dielectric_accumulation
        self.dielectric_guides=dielectric_guides
        self.dielectric_adaptive=adaptive
        self.dielectric_seed=dielectric_seed
        self.dielectric_camera_media=dielectric_camera_media
        if type(progressive) is not bool:
            raise TypeError('progressive must be bool')
        if type(indirect_bounces) is not int:
            raise TypeError('indirect_bounces must be an integer, not bool')
        if indirect_bounces not in (1, 2):
            raise ValueError('indirect_bounces must be 1 or 2')
        if progressive and (not resident or shadow_mode != 'ray_query' or indirect_mode != 'diffuse_bounce' or msaa_samples != 1):
            raise UnsupportedRequestError('progressive requires resident ray_query diffuse_bounce with msaa_samples=1')
        if not progressive and indirect_bounces != 1:
            raise UnsupportedRequestError('two diffuse bounces require progressive=True')
        if not isinstance(spatial_filter, str):
            raise TypeError('spatial_filter must be none, guided or guided_settling')
        if spatial_filter not in ('none', 'guided', 'guided_settling'):
            raise ValueError('spatial_filter must be none, guided or guided_settling')
        if spatial_filter != 'none' and not progressive:
            raise UnsupportedRequestError('guided spatial filtering requires progressive=True')
        if shared_cuda_device is not None and (area_light_grid != 2 or reflection_mode != 'environment'
                                               or indirect_mode != 'none' or progressive):
            raise UnsupportedRequestError('shared poses require standard resident direct-light raster shaders')
        self.spatial_filter = spatial_filter
        self.progressive = progressive
        self.indirect_bounces = indirect_bounces
        from ._native_secondary import secondary_grid
        secondary_area_light_grid = secondary_grid(area_light_grid, secondary_area_light_grid, resident=resident, shadow_mode=shadow_mode)
        self.shadow_mode = shadow_mode
        self.area_light_grid = area_light_grid
        self.secondary_area_light_grid = area_light_grid if secondary_area_light_grid is None else secondary_area_light_grid
        if studio is not None:
            if not isinstance(studio, StudioLighting):
                raise TypeError('studio must be StudioLighting or None')
            if not resident:
                raise UnsupportedRequestError('native studio requires resident=True; no legacy approximation')
        self.studio = studio
        if type(validation) is not bool:
            raise TypeError("validation must be bool")
        if isinstance(exposure, bool) or not isinstance(exposure, Real):
            raise TypeError("exposure must be a real number, not bool")
        try:
            finite = math.isfinite(exposure)
        except OverflowError:
            finite = False
        if not finite or not 0 <= exposure <= 3.4028234663852886e38:
            raise ValueError("exposure must be finite nonnegative FP32")
        self.library_path = Path(library_path) if library_path is not None else default_library()
        self.shader_directory = (
            Path(shader_directory) if shader_directory is not None else self.library_path.parent
        )
        self.device_index, self.validation, self.exposure = device_index, validation, exposure

    def prepare_scene(self, scene: VisualScene, *, usage='sensor', cameras=(), preserve_detail=(),
                      preserve_meshes=(), preserve_materials=(), cache_dir=None) -> PreparedScene:
        """Fit immutable visual resources to this resident renderer before upload.

        Cameras are (source SceneFrame, Camera) pairs. Film and preview may adapt;
        sensor requires original resources. Pass the result to open_scene().
        """
        from ..preparation import prepare_for_limits
        if not isinstance(scene, VisualScene):
            raise TypeError("scene must be VisualScene")
        if not self.resident:
            raise UnsupportedRequestError("scene preparation requires resident Vulkan")
        require_library(self.library_path)
        device = self._scene_device(scene)
        try:
            info = device.info()
        finally:
            device.close()
        geometry = _limits(info)
        if any('resident_' + name not in info for name in geometry):
            raise BackendUnavailableError("resident geometry limits unavailable")
        def array_limits(extension):
            caps = info.get(extension) or {}
            return {key: caps.get(key, 0) for key in
                    ('max_textures', 'max_layers', 'max_width', 'max_height', 'max_array_bytes')}
        return prepare_for_limits(
            scene, usage=usage, cameras=cameras, preserve_detail=preserve_detail,
            preserve_meshes=preserve_meshes, preserve_materials=preserve_materials, cache_dir=cache_dir,
            geometry_limits=geometry, color_limits=array_limits('resident_texture_info'),
            normal_limits=array_limits('resident_normal_info'),
            device={'name': info['device_name'], 'uuid': info['device_uuid']})

    def open_scene(self, scene: VisualScene | PreparedScene) -> NativeRenderSession:
        selected_meshes = None
        if isinstance(scene, PreparedScene):
            selected_meshes = scene.report['geometry']['meshes']
            scene = scene.scene
        if not isinstance(scene, VisualScene):
            raise TypeError("scene must be VisualScene")
        bound_materials={item.material_id for item in scene.instances}
        if any(m.id in bound_materials and m.coat_weight for m in scene.materials):
            if not self.resident or self.dielectric_mode != 'none':
                raise UnsupportedRequestError('clearcoat requires the native opaque resident renderer')
        validate_scene_declaration(scene,self.dielectric_mode,self.dielectric_camera_media)
        if not self.resident and any(isinstance(m,TexturedMaterial) and m.has_maps for m in scene.materials):
            raise UnsupportedRequestError('native base-color textures require resident=True; no legacy approximation')
        reflection = reflection_declaration(scene,self.reflection_mode,self.rough_reflection_samples)
        indirect=indirect_declaration(self.indirect_mode,self.indirect_seed)
        require_library(self.library_path)
        if len(scene.lights) > 4:
            raise UnsupportedRequestError(
                "native raster currently supports at most four directional lights"
            )
        # Shared deterministic decoder; this is deliberately not a backend-local parser.
        from ..mesh_data import load_mesh

        meshes = {mesh.id: load_mesh(mesh) for mesh in scene.meshes}
        if selected_meshes is not None:
            for mesh_id, decoded in meshes.items():
                if decoded.source_sha256 != selected_meshes[mesh_id]['output_sha256']:
                    raise ValueError(f"prepared mesh {mesh_id!r} changed before upload")
        dielectric_upload=(pack_dielectrics(scene,meshes,max_events=self.dielectric_max_events,
                                             samples=self.dielectric_samples,seed=self.dielectric_seed,
                                             camera_media=self.dielectric_camera_media,mode=self.dielectric_mode)
                           if self.dielectric_mode in ('smooth','ggx') else None)
        triangles = sum(len(meshes[item.mesh_id].triangles) for item in scene.instances)
        if not self.resident and triangles > 4096:
            raise UnsupportedRequestError("native raster currently supports at most 4096 triangles")
        device = self._scene_device(scene)
        try:
            display_info = configure_display(device, self.display_transform)
            if not self.resident and triangles * 3 > device.info()["max_vertices"]:
                raise UnsupportedRequestError("scene exceeds native device storage-buffer capacity")
            if self.resident:
                device.upload(*pack_scene(scene, meshes, device.info()))
            texture_info = None
            filter_options = dict(max_anisotropy=self.texture_max_anisotropy)
            if self.texture_prefilter_sigma:
                filter_options.update(prefilter_sigma=self.texture_prefilter_sigma)
            if dielectric_upload is not None:
                filter_options.update(field_samples=self.texture_field_samples, field_sampling=self.texture_field_sampling)
            if self.resident:
                textures = pack_textures(scene,meshes,device.info())
                if textures is not None:
                    if self.texture_filtering=="footprint":
                        textures = filtered_upload(textures, **filter_options)
                        set_filtered_maps(device,textures)
                    else:device.set_textures(textures)
                    texture_info = textures.diagnostics
            environment_info = None
            if self.studio is not None and self.studio.environment_map is not None:
                if not device.info().get('resident_environment_available',False):
                    raise BackendUnavailableError('native resident directional environment ABI/shaders are unavailable')
            studio_info = None
            if self.studio is not None:
                payload, studio_info = pack_studio(self.studio)
                device.set_studio(payload)
                if self.studio.environment_map is not None:
                    from ..environment import prepare_native_environment
                    public_environment=prepare_native_environment(self.studio.environment_map)
                    environment = pack_environment(public_environment)
                    device.set_environment(environment)
                    environment_info = environment.diagnostics
                    if dielectric_upload is not None and self.texture_filtering=='footprint' and self.texture_field_sampling=='stratified':
                        if getattr(device,'_panorama_footprint_requested',False):
                            from ..panorama_footprint import panorama_environment_mips
                            from ._native_panorama import set_panorama
                            pixel_info=set_panorama(device,panorama_environment_mips(self.studio.environment_map),max_anisotropy=self.texture_max_anisotropy)
                        else:
                            # Explicit private old-full variant retains its original
                            # 6-face resource, never reinterprets it as a panorama.
                            from ..environment_footprint import pixel_environment_mips
                            from ._native_footprint import set_pixel_environment
                            pixel_info=set_pixel_environment(device,pixel_environment_mips(public_environment),max_anisotropy=self.texture_max_anisotropy)
                        environment_info=dict(environment_info,pixel_footprint=pixel_info)
                    studio_info['environment']['active_lighting'] = False
                    studio_info['environment']['replaced_by'] = 'directional environment map'
            normals=pack_normal_maps(scene, meshes, device.info()) if self.resident else None
            if self.texture_filtering=="footprint" and normals is not None:
                normals = filtered_upload(normals, normals=True, **filter_options)
                set_filtered_maps(device,normals);normal_info=normals.diagnostics
            else:normal_info=configure_normal_maps(device,normals) if self.resident else None
            reflection_info=configure_reflection(device,reflection)
            indirect_info=configure_indirect(device,indirect)
            msaa_info = configure_msaa(device, self.msaa_samples)
            dielectric_info=(configure_dielectrics(device,dielectric_upload) if dielectric_upload else None)
            if dielectric_info is not None:
                if self.texture_filtering=='footprint' and self.texture_field_sampling=='stratified':
                    from ._native_footprint import configure_footprint
                    configure_footprint(device,self.texture_field_samples,self.texture_max_anisotropy)
                configure_camera_quality(device,self.dielectric_camera_samples,self.dielectric_smooth_normals,force_fullscreen=self.dielectric_accumulation or self.texture_filtering=="footprint")
                dielectric_info.update(camera_samples=self.dielectric_camera_samples,
                    fresnel_samples_per_camera_ray=self.dielectric_samples,
                    max_paths_per_pixel=self.dielectric_camera_samples*self.dielectric_samples,
                    camera_path_product_limit=256,smooth_normals=self.dielectric_smooth_normals,
                    accumulation=self.dielectric_accumulation,
                    reconstruction_filter='linear HDR box average' if self.dielectric_camera_samples>1 or self.dielectric_accumulation or self.texture_filtering=='footprint' else 'legacy single camera ray',
                    rgb_fullscreen=self.dielectric_camera_samples>1 or self.dielectric_accumulation or self.texture_filtering=='footprint',
                    rgb_ray_jitter_px=.5 if self.dielectric_camera_samples>1 or self.dielectric_accumulation or self.texture_filtering=='footprint' else .025,
                    rgb_ray_sampling='seeded jittered square pixel strata; each primary ray independently intersects current TLAS' if self.dielectric_camera_samples>1 or self.dielectric_accumulation or self.texture_filtering=='footprint' else dielectric_info['rgb_ray_sampling'],
                    normal_scope=('validated optical Ns for r0 only; nonzero roughness geometric Ng' if self.dielectric_mode=='ggx' else 'validated interpolated optical Ns with geometric Ng stack/offset/filter and full Ng fallback') if self.dielectric_smooth_normals else 'geometric facet optical normals')
            progressive_history = (configure_linear(device) if self.linear_output else
                                   configure_progressive(device, self.progressive, self.indirect_bounces))
            if self.dielectric_accumulation:
                progressive_history=configure_accumulation(device,self.dielectric_camera_samples,self.dielectric_samples)
            if self.dielectric_adaptive is not None:
                configure_adaptive(device,self.dielectric_adaptive)
                progressive_history.adaptive=self.dielectric_adaptive
            configure_guides(device,self.dielectric_guides)
            from ._native_work_schedule import configure_work_schedule
            configure_work_schedule(device,self.dielectric_tile_size)
            spatial_info = configure_spatial(device, self.spatial_filter)
            if self.progressive:
                indirect_info = dict(indirect_info)
                indirect_info['bounces'] = self.indirect_bounces

                indirect_info['seed_scope'] = 'seed + capture-local pixel + 0-based batch; state changes reset batch zero'
            return NativeRenderSession(scene, _NativeDelegate(
                scene, meshes, device, self.exposure, resident=self.resident, studio=studio_info, textures=texture_info, environment=environment_info, shadow_mode=self.shadow_mode, area_light_grid=self.area_light_grid, secondary_area_light_grid=self.secondary_area_light_grid, display_info=display_info, msaa_info=msaa_info, normal_info=normal_info, reflection_info=reflection_info, indirect_info=indirect_info, progressive_history=progressive_history, spatial_info=spatial_info, dielectric_info=dielectric_info, guides_enabled=self.dielectric_guides), shared_cuda_device=self.shared_cuda_device)
        except BaseException as primary:
            try:
                device.close()
            except BaseException as cleanup:
                raise BaseExceptionGroup("native scene open and cleanup failed", [primary, cleanup])
            raise

    def _scene_device(self, scene):
        device_type = (RayQueryResidentDevice if self.shadow_mode=='ray_query' else
                       (ResidentDevice if self.resident else NativeDevice))
        bound_materials={instance.material_id for instance in scene.instances}
        has_normal_maps=any(isinstance(material,TexturedMaterial) and material.normal_map is not None
                            and material.id in bound_materials for material in scene.materials)
        from ._native_indirect import TRANSPORT_SHADERS
        sampling = {}
        if self.indirect_mode in TRANSPORT_SHADERS:
            sampling['transport'] = TRANSPORT_SHADERS[self.indirect_mode]
        if self.texture_filtering == 'footprint':
            sampling['footprint'] = True
            if self.dielectric_mode in ('smooth', 'ggx'):
                stratified = self.texture_field_sampling == 'stratified'
                sampling.update(field_filtering=True, field_sampling=self.texture_field_sampling,
                                full_footprint=stratified, panorama_footprint=stratified)
        return device_type(
            self.library_path, self.shader_directory, self.device_index, self.validation,
            **({'shared_cuda_device': self.shared_cuda_device} if self.shared_cuda_device is not None else {}),
            **({'shared_camera_capacity': self.shared_camera_capacity} if self.shared_camera_capacity else {}),
            **({'area_light_grid': self.area_light_grid} if self.area_light_grid != 2 else {}),
            **({'secondary_area_light_grid': self.secondary_area_light_grid} if self.secondary_area_light_grid != self.area_light_grid else {}),
            **({'normal_maps': True} if has_normal_maps else {}),
            **({'reflection': True} if self.reflection_mode!='environment' else {}),
            **({'indirect': True} if self.indirect_mode!='none' else {}),
            **({'progressive': True} if self.progressive else {}),
            **({'linear_output': True} if self.linear_output else {}),
            **({'dielectric': True} if self.dielectric_mode in ('smooth','ggx') else {}),
            **({'microfacet': True} if self.dielectric_mode=='ggx' else {}),
            **({'work_schedule': True,'work_schedule_tile_size': self.dielectric_tile_size} if self.dielectric_tile_size else {}),
            **({'camera_samples_per_submit': self.dielectric_camera_samples_per_submit} if self.dielectric_camera_samples_per_submit else {}),
            **({'stage_timing': True} if self.stage_timing else {}),
            **sampling,
            **({'spatial': True} if self.spatial_filter != 'none' else {}),
            **({'settling': True} if self.spatial_filter == 'guided_settling' else {})
        )
