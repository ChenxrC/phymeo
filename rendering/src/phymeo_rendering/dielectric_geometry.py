"""Opt-in topology checks for metre-frame dielectric triangle boundaries.

This module does not repair, upload, render, or mutate geometry. A solid boundary
must be a closed, consistently wound two-manifold, with each edge-connected
component wound counterclockwise when viewed from outside in a right-handed
frame. Negative-determinant transforms must have their winding corrected by the
caller before validation. Scene Pose currently carries only rigid transforms.

Exactly equal authored positions count as one topology vertex, so normal/UV
seams do not turn a geometrically closed object into an open one. No tolerance
welding is performed. Thin walls may have open boundaries and do not define an
enclosed volume, but still require manifold, consistently wound geometry.

Passing these checks is not a self-intersection or containment proof. Separate
overlapping objects, nested cavities, ray-origin offsets and shading-normal
correction belong to subsequent intersection/transport work. In particular,
negative-volume cavity shells inside one mesh are not silently classified as
nested media; declare their boundaries separately until that policy exists.
"""

import math
from dataclasses import dataclass
from decimal import Decimal
from numbers import Real

from .mesh_data import TriangleMesh


@dataclass(frozen=True, slots=True)
class DielectricBoundaryIssue:
    """A diagnostic with zero-based indices in the original authored mesh."""

    code: str
    detail: str
    face_indices: tuple[int, ...] = ()
    vertex_indices: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class DielectricBoundaryReport:
    """Immutable validation result; volume is only defined for closed solids."""

    thin_walled: bool
    vertex_count: int
    topology_vertex_count: int
    face_count: int
    component_count: int
    closed: bool
    component_signed_volumes_m3: tuple[float | None, ...]
    signed_volume_m3: float | None
    issues: tuple[DielectricBoundaryIssue, ...]

    @property
    def valid(self) -> bool:
        return not self.issues


class DielectricBoundaryError(ValueError):
    """Rejected dielectric geometry, retaining all face-level diagnostics."""

    def __init__(self, report: DielectricBoundaryReport):
        self.report = report
        examples = "; ".join(
            f"{issue.code}: {issue.detail}" for issue in report.issues[:4]
        )
        super().__init__(f"invalid dielectric boundary ({len(report.issues)} issues): {examples}")


def _vector(value):
    if not isinstance(value, tuple) or len(value) != 3:
        return None
    if any(isinstance(x, bool) or not isinstance(x, (Real, Decimal)) for x in value):
        return None
    try:
        result = tuple(float(x) for x in value)
    except (OverflowError, ValueError):
        return None
    return result if all(math.isfinite(x) for x in result) else None


def _cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def _components(adjacency, faces):
    pending = set(faces)
    result = []
    for first in sorted(pending):
        if first not in pending:
            continue
        pending.remove(first)
        found, stack = [first], [first]
        while stack:
            face = stack.pop()
            for neighbor in adjacency[face]:
                if neighbor in pending:
                    pending.remove(neighbor)
                    found.append(neighbor)
                    stack.append(neighbor)
        result.append(tuple(sorted(found)))
    return result


def analyze_dielectric_boundary(mesh: TriangleMesh, *, thin_walled: bool = False) -> DielectricBoundaryReport:
    """Check a loaded TriangleMesh without imposing this policy on opaque assets.

    TriangleMesh already validates decoded scalar values. These checks repeat
    scalar/index validity defensively, keeping diagnostics tied to original
    faces even for a corrupted/bypassed input. Policy/type errors raise; geometry
    errors are returned in ``issues``. Runtime is linear in faces and vertices
    apart from deterministic diagnostic ordering.
    """
    if not isinstance(mesh, TriangleMesh):
        raise TypeError("mesh must be TriangleMesh")
    if type(thin_walled) is not bool:
        raise TypeError("thin_walled must be bool")
    if not all(isinstance(getattr(mesh, name), tuple) for name in ('positions', 'normals', 'triangles')):
        raise TypeError("TriangleMesh positions, normals and triangles must be immutable tuples")

    positions, normals, triangles = mesh.positions, mesh.normals, mesh.triangles
    issues = []
    def issue(code, detail, faces=(), vertices=()):
        issues.append(DielectricBoundaryIssue(code, detail, tuple(faces), tuple(vertices)))

    if not positions or not triangles:
        issue('empty_geometry', 'a boundary needs positions and triangles')
    decoded = {}
    canonical = {}
    position_ids = {}
    for index, position in enumerate(positions):
        vector = _vector(position)
        if vector is None:
            issue('invalid_position', f'vertex {index} must have three finite representable metre coordinates', vertices=(index,))
            continue
        decoded[index] = vector
        # Original numeric values define equality, not their rounded float image.
        canonical[index] = position_ids.setdefault(position, index)
    if len(normals) != len(positions):
        issue('normal_count', 'normal count must equal position count')
    for index, normal in enumerate(normals):
        vector = _vector(normal)
        if vector is None or abs(math.hypot(*vector)-1.0) > 1e-6:
            issue('invalid_normal', f'vertex {index} must have a finite unit shading normal', vertices=(index,))

    faces = {}
    edge_faces = {}
    vertex_faces = {}
    seen_faces = {}
    adjacency = {}
    for face_index, triangle in enumerate(triangles):
        if not isinstance(triangle, tuple) or len(triangle) != 3:
            issue('invalid_triangle', f'face {face_index} must be an immutable index triple', faces=(face_index,))
            continue
        if any(isinstance(v, bool) or not isinstance(v, int) or not 0 <= v < len(positions) for v in triangle):
            issue('invalid_index', f'face {face_index} has a noninteger or out-of-range vertex index', faces=(face_index,))
            continue
        if any(v not in decoded for v in triangle):
            issue('invalid_face_position', f'face {face_index} uses an invalid position', faces=(face_index,), vertices=triangle)
            continue
        a, b, c = (decoded[v] for v in triangle)
        u, v = tuple(y-x for x, y in zip(a, b)), tuple(y-x for x, y in zip(a, c))
        scale = max(abs(x) for x in u+v)
        area = 0.0 if scale == 0 or not math.isfinite(scale) else math.hypot(*_cross(tuple(x/scale for x in u), tuple(x/scale for x in v)))
        if not math.isfinite(area) or area == 0:
            issue('degenerate_face', f'face {face_index} is collinear, collapsed or outside representable extent', faces=(face_index,), vertices=triangle)
            continue
        logical = tuple(canonical[i] for i in triangle)
        duplicate_key = tuple(sorted(logical))
        if duplicate_key in seen_faces:
            issue('duplicate_face', f'face {face_index} duplicates face {seen_faces[duplicate_key]}', faces=(seen_faces[duplicate_key], face_index), vertices=triangle)
        else:
            seen_faces[duplicate_key] = face_index
        faces[face_index] = logical
        adjacency[face_index] = set()
        for vertex in logical:
            vertex_faces.setdefault(vertex, []).append(face_index)
        for start, end in zip(logical, logical[1:]+logical[:1]):
            edge_faces.setdefault((min(start, end), max(start, end)), []).append((face_index, start < end))

    open_faces = set()
    nonmanifold_faces = set()
    for edge, incidence in sorted(edge_faces.items()):
        incident = tuple(face for face, _ in incidence)
        for neighbor in incident[1:]:
            adjacency[incident[0]].add(neighbor)
            adjacency[neighbor].add(incident[0])
        if len(incidence) == 1:
            open_faces.update(incident)
            if not thin_walled:
                issue('open_edge', f'edge {edge} has only one incident face', faces=incident, vertices=edge)
        elif len(incidence) != 2:
            nonmanifold_faces.update(incident)
            issue('nonmanifold_edge', f'edge {edge} has {len(incidence)} incident faces', faces=incident, vertices=edge)
        elif incidence[0][1] == incidence[1][1]:
            issue('inconsistent_winding', f'edge {edge} is traversed in the same direction by both faces', faces=incident, vertices=edge)

    for vertex, incident in sorted(vertex_faces.items()):
        fans = _components(adjacency, incident)
        if len(fans) > 1:
            nonmanifold_faces.update(incident)
            issue('nonmanifold_vertex', f'vertex {vertex} has {len(fans)} disconnected face fans', faces=tuple(sorted(incident)), vertices=(vertex,))

    components = _components(adjacency, faces)
    closed = bool(faces) and len(faces) == len(triangles) and not open_faces and not nonmanifold_faces
    volumes = []
    for component_index, component in enumerate(components):
        if thin_walled or open_faces.intersection(component) or nonmanifold_faces.intersection(component):
            volumes.append(None)
            continue
        vertices = {v for face in component for v in faces[face]}
        origin = decoded[min(vertices)]
        offsets = {v: tuple(x-y for x, y in zip(decoded[v], origin)) for v in vertices}
        extent = max(abs(x) for offset in offsets.values() for x in offset)
        volume = None
        if extent > 0 and math.isfinite(extent):
            scaled = {v: tuple(x/extent for x in offset) for v, offset in offsets.items()}
            terms = []
            for face in component:
                a, b, c = (scaled[v] for v in faces[face])
                terms.append(math.fsum(x*y for x, y in zip(a, _cross(b, c)))/6.0)
            normalized_volume = math.fsum(terms)
            volume = normalized_volume*extent*extent*extent
            if normalized_volume < 0:
                issue('inward_component', f'component {component_index} has inward geometric winding; mirrored coordinates require reversed faces', faces=component)
            elif normalized_volume == 0:
                issue('zero_volume', f'component {component_index} encloses zero signed volume', faces=component)
            if not math.isfinite(volume) or (volume == 0 and normalized_volume != 0):
                volume = None
        if volume is None:
            issue('unrepresentable_volume', f'component {component_index} metre-cubed volume is not representable', faces=component)
        volumes.append(volume)
    total = None
    if closed and not thin_walled and all(v is not None for v in volumes):
        try:
            total = math.fsum(volumes)
        except OverflowError:
            total = None
        if total is not None and not math.isfinite(total):
            total = None
        if total is None:
            issue('unrepresentable_volume', 'sum of component metre-cubed volumes is not representable')
    return DielectricBoundaryReport(thin_walled, len(positions), len(position_ids), len(triangles), len(components), closed, tuple(volumes), total, tuple(issues))


def validate_dielectric_boundary(mesh: TriangleMesh, *, thin_walled: bool = False) -> DielectricBoundaryReport:
    """Return a valid report or raise DielectricBoundaryError with diagnostics."""
    report = analyze_dielectric_boundary(mesh, thin_walled=thin_walled)
    if not report.valid:
        raise DielectricBoundaryError(report)
    return report
