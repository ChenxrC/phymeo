"""Conservative primary-camera clipping admission for solid dielectric meshes.

The optical fragment starts from the camera. A near-clipped boundary can remove
an unrecorded medium transition; a far-clipped boundary can leave a path seeded
in a medium without ever invoking transport on sky-only pixels. This opt-in gate
checks only bound dielectric instances. It does not determine camera containment,
validate mesh topology, or restrict off-screen/behind-camera secondary geometry.

Each triangle is clipped against the four SIDE planes before depth checks. An
AABB near/far test would incorrectly reject the side/back faces of a legitimate
underwater box. Seeded camera boundaries additionally require ALL vertices before
far, a deliberately stronger policy independent of side visibility.

Inputs and world/view products are rounded to FP32 as in the native vertex path.
GLSL may contract/reorder those products, so a conservative error envelope of
16 FP32 eps per dot product is propagated through both transforms. Side planes
are expanded by that envelope plus projection roundoff. Near/far margins use the
same envelope; touching or numerically ambiguous boundaries are rejected rather
than guessed. This is an admission check, not an exact Vulkan raster coverage
emulator. It never changes the scene, frame, GPU state or input buffers.
"""

import ctypes as ct
import math

from . import UnsupportedRequestError
from ..assets import DielectricMaterial

_ROUND_GUARD = 16 * 2.**-23


def _f32(value):
    try:
        result = ct.c_float(value).value
    except (TypeError, ValueError, OverflowError) as error:
        raise UnsupportedRequestError('dielectric clipping transform is not usable in FP32') from error
    if not math.isfinite(result):
        raise UnsupportedRequestError('dielectric clipping transform is nonfinite in FP32')
    return result


def _matvec(matrix, vector, errors=(0., 0., 0., 0.)):
    result, propagated = [], []
    for row in range(4):
        terms = [matrix[4*column+row] * vector[column] for column in range(4)]
        rounded = _f32(terms[0])
        for term in terms[1:]:
            rounded = _f32(rounded + _f32(term))
        result.append(rounded)
        propagated.append(_ROUND_GUARD * math.fsum(abs(t) for t in terms)
                          + math.fsum(abs(matrix[4*c+row]) * errors[c] for c in range(4)))
    return tuple(result), tuple(propagated)


def _plane_value(point, plane):
    return math.fsum(a*b for a, b in zip(point, plane))


def _clip_side(polygon, plane, expansion):
    """Sutherland-Hodgman clipping against one expanded homogeneous side plane."""
    if not polygon:
        return []
    result = []
    previous = polygon[-1]
    previous_value = _plane_value(previous, plane) + expansion
    for current in polygon:
        current_value = _plane_value(current, plane) + expansion
        if (previous_value >= 0) != (current_value >= 0):
            fraction = previous_value / (previous_value-current_value)
            result.append(tuple(a + fraction*(b-a) for a, b in zip(previous, current)))
        if current_value >= 0:
            result.append(current)
        previous, previous_value = current, current_value
    return result


def validate_dielectric_clipping(scene, decoded, instance_matrices, parameters, *, camera_media=()) -> None:
    """Reject unrepresentable primary near/far dielectric boundary clipping.

    ``instance_matrices`` is the flat array of column-major FP32 world matrices in
    scene.instances order; ``parameters`` exposes view/intrinsics/clipping, with
    clipping=(width,height,near,far). Parameters and explicit camera IDs are already
    validated by the caller. Only RGB native transport should invoke this check.

    A visible polygon entirely before near is rejected as well as a near cut.
    Unseeded polygons entirely beyond far are allowed for secondary-ray use, as
    are side/behind-camera polygons. Crossing/touching far is rejected. Seeded
    instances require every vertex at forward depth < far, with a roundoff margin.
    No automatic inside/outside test or stack repair is performed.
    """
    materials = {m.id: m for m in scene.materials}
    bound = [(slot, instance) for slot, instance in enumerate(scene.instances)
             if isinstance(materials[instance.material_id], DielectricMaterial)]
    if not bound:
        return
    if len(instance_matrices) != 16 * len(scene.instances):
        raise ValueError('dielectric clipping requires one column-major matrix per instance')
    width, height, near, far = map(float, parameters.clipping)
    fx, fy, cx, cy = map(float, parameters.intrinsics)
    view = tuple(_f32(x) for x in parameters.view)
    # Include pre-cancellation viewport/principal-point terms in the roundoff
    # scale. Using only (width-cx), for example, misses native projection error
    # when cx is at the right edge and that rewritten coefficient is near zero.
    planes = (((fx, 0., cx), abs(width)+2*abs(cx)),
              ((-fx, 0., width-cx), abs(width)+2*abs(cx)),
              ((0., -fy, cy), abs(height)+2*abs(cy)),
              ((0., fy, height-cy), abs(height)+2*abs(cy)))
    seeded = set(camera_media)
    for slot, instance in bound:
        mesh = decoded[instance.mesh_id]
        matrix = tuple(_f32(x) for x in instance_matrices[16*slot:16*(slot+1)])
        points, errors = [], []
        for position in mesh.positions:
            vertex = tuple(_f32(c) for c in position) + (1.,)
            world, world_error = _matvec(matrix, vertex)
            point, error = _matvec(view, world, world_error)
            points.append((point[0], point[1], -point[2]))
            errors.append((error[0], error[1], error[2]))
        if instance.id in seeded:
            for point, error in zip(points, errors):
                far_guard = error[2] + _ROUND_GUARD * max(abs(point[2]), abs(far))
                if point[2] >= far - far_guard:
                    raise UnsupportedRequestError(
                        f'dielectric camera medium instance {instance.id} must have every vertex before far '
                        '(including FP32 margin); explicit seed cannot bypass far clipping')
        for face_index, face in enumerate(mesh.triangles):
            polygon = [points[index] for index in face]
            vertex_errors = tuple(max(errors[index][axis] for index in face) for axis in range(3))
            depth_scale = max(abs(point[2]) for point in polygon)
            for plane, projection_scale in planes:
                scale = max(math.fsum(abs(a*b) for a, b in zip(point, plane)) for point in polygon)
                scale += projection_scale * max(abs(point[2]) for point in polygon)
                expansion = (_ROUND_GUARD * scale
                             + math.fsum(abs(a)*e for a, e in zip(plane, vertex_errors)))
                polygon = _clip_side(polygon, plane, expansion)
                if not polygon:
                    break
            if not polygon:
                continue
            low, high = min(p[2] for p in polygon), max(p[2] for p in polygon)
            near_guard = vertex_errors[2] + _ROUND_GUARD * max(depth_scale, abs(near))
            far_guard = vertex_errors[2] + _ROUND_GUARD * max(depth_scale, abs(far))
            # Expanded side planes can include a tiny negative-depth interval at
            # their apex. It remains ambiguous primary geometry, not a guessed hit.
            if low <= near + near_guard:
                raise UnsupportedRequestError(
                    f'dielectric instance {instance.id} triangle {face_index} lies before or cuts primary near '
                    '(including FP32 margin); medium entry cannot be silently clipped')
            if low <= far + far_guard and high >= far - far_guard:
                raise UnsupportedRequestError(
                    f'dielectric instance {instance.id} triangle {face_index} cuts primary far '
                    '(including FP32 margin); boundary transport cannot be silently clipped')
