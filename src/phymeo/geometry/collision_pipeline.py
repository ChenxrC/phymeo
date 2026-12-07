"""Mixed-family collision queries for bounded shapes and unbounded half-spaces."""

from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import partial
from itertools import combinations
from threading import RLock
from time import perf_counter_ns

import numpy as np

from ..constraints.collision_shapes import (
    CollisionKey,
    CollisionModel,
    CollisionMotion,
    CollisionPolicy,
    CollisionShape,
)
from ..core.capabilities import SolverFailure
from ._capsule_triangle_sweep import capsule_face_query
from ._closed_mesh import ClosedMesh, MeshHullQuery
from ._collision_bvh import CollisionTrees
from ._collision_spatial import SpatialPairs
from ._convex_contact import HullPairQuery
from ._convex_hull import HullShape
from ._convex_support import ConvexSupportTrace, static_convex_support
from ._convex_support_path import affine_convex_contact
from ._curved_solids import CurvedContact, curved_bounds, curved_solid_contact
from ._heightfield import HeightfieldTrace, heightfield_sphere_contact
from ._hull_surface import HullSurfaceQuery
from ._mesh_mesh import MeshMeshQuery, MeshMeshTrace
from ._mesh_round import MeshRoundQuery, MeshRoundTrace
from ._mesh_triangle import MeshTriangleQuery, MeshTriangleTrace
from ._plane_hull import StaticPlaneHull
from ._plate_contact import PlateSurfaceQuery, RoundedPlate
from ._rotating_capsule_face import RotatingCapsuleFaceQuery, rotating_capsule_face_query
from ._rotating_mesh_solid import RotatingMeshSolidQuery
from ._rotating_mesh_sphere import RotatingMeshRoundQuery
from ._rotating_round_sweep import RotatingCapsuleQuery, rotating_round_query
from ._round_sweep import round_query, sweep_result
from ._sheet_pair_bounds import SheetPairBounds
from ._sphere_triangle_sweep import sphere_face_query
from ._tetrahedral_solid import TetrahedralCellQuery, solid_body_pairs, volume_mesh_issue
from ._tetrahedral_surface import TetrahedralSurfaceQuery, exterior_faces, positive_cell
from ._triangle_pair_sweep import triangle_pair_query
from ._two_hinge_spheres import TwoHingeMotion, serial_sphere_contact, two_hinge_bounds
from ._validated_mesh_cache import ValidatedMeshCache
from .collision_witness import (
    CollisionSweep,
    CollisionWitness,
    ConvexHullTrace,
    HullSurfaceTrace,
    MaterialContactPoint,
    MeshContactTrace,
    PlateContactTrace,
    TetrahedralBodyPair,
    TetrahedralFacetResult,
    TetrahedralSolidResult,
)
from .surface_features import closest_point_triangle

_REASONS = ("candidate", "different_world", "same_rigid_body", "mask", "excluded", "aabb")
_F32_MAX = Fraction(float(np.finfo(np.float32).max))
_F32_TINY = Fraction(float(np.finfo(np.float32).tiny))


@dataclass(frozen=True)
class CollisionBounds:
    """Outward box for a bounded shape; both endpoints are None for a half-space."""

    key: CollisionKey
    revision: int
    lower: tuple[float, ...] | None
    upper: tuple[float, ...] | None


@dataclass(frozen=True)
class CollisionPair:
    first: CollisionKey
    second: CollisionKey
    family: str
    candidate: bool
    status: str
    reason: str
    witness: CollisionWitness | None = None
    sweep: CollisionSweep | None = None
    facets: tuple[TetrahedralFacetResult, ...] = ()
    solid: TetrahedralSolidResult | None = None
    convex: ConvexHullTrace | None = None
    mesh: MeshContactTrace | None = None
    plate: PlateContactTrace | None = None
    hull_surface: HullSurfaceTrace | None = None
    heightfield: HeightfieldTrace | None = None
    curved: CurvedContact | None = None
    mesh_mesh: MeshMeshTrace | None = None
    support_map: ConvexSupportTrace | None = None
    mesh_round: MeshRoundTrace | None = None
    mesh_triangle: MeshTriangleTrace | None = None
    # Immutable registrations used to recheck a contact against live material frames.
    witness_shapes: tuple[CollisionShape, ...] = field(default=(), repr=False, compare=False)


@dataclass(frozen=True)
class CollisionDetection:
    status: str
    backend: str
    required_candidates: int
    pairs: tuple[CollisionPair, ...]
    bounds: tuple[CollisionBounds, ...]
    solid_pairs: tuple[TetrahedralBodyPair, ...] = ()


def _outward(value, upper):
    if abs(value) > _F32_MAX:
        raise ValueError("collision bound exceeds finite FP32 storage")
    if 0 < abs(value) < _F32_TINY:
        if upper:
            return np.finfo(np.float32).tiny if value > 0 else 0.0
        return -np.finfo(np.float32).tiny if value < 0 else 0.0
    rounded = np.float32(float(value))
    exact = Fraction(float(rounded))
    if (upper and exact < value) or (not upper and exact > value):
        rounded = np.nextafter(rounded, np.float32(np.inf if upper else -np.inf))
    return rounded


def _envelopes(model, paths, margin):
    """Prepare outward FP32 per-vertex intervals from the original stored coordinates.

    A rotating vertex never extends farther along any axis than its original
    L1 distance to the pivot. This remains true throughout the arc, including
    for a moving pivot and multiple turns. The shape reduction happens on the
    selected backend.
    """
    packed = np.empty((sum(len(s.vertex_ids) for s in model.shapes), 6), np.float32)
    row = 0
    material_paths = {}
    for shape in model.shapes:
        path = paths[shape.key]
        if not isinstance(path, CollisionMotion) or path.start.shape != (len(shape.vertex_ids), 3):
            raise ValueError("motion must supply all registered vertices in material order")
        if path.body_orientation_xyzw is not None and shape.curved is None:
            raise ValueError("a starting body orientation applies only to registered curved solids")
        if shape.heightfield is not None and not np.array_equal(
            path.start, shape.heightfield.world_vertices()
        ):
            raise ValueError("heightfield motion start must match registered world vertices")
        turn = path.turn
        if (turn is not None or isinstance(path, TwoHingeMotion)) and not shape.rigid:
            raise ValueError("rigid turn requires a rigid shape")
        if shape.kind == "plane":
            # Its row is storage padding only. Both broad phases bypass this AABB.
            packed[row] = 0
            row += 1
            continue
        if isinstance(path, TwoHingeMotion):
            halo = Fraction(margin) / 2
            for low, high in two_hinge_bounds(path, shape):
                for k in range(3):
                    packed[row, k] = _outward(low[k] - halo, False)
                    packed[row, k + 3] = _outward(high[k] + halo, True)
                row += 1
            continue
        if shape.curved is not None:
            low, high = curved_bounds(shape.curved, path)
            halo = Fraction(margin) / 2
            for k in range(3):
                packed[row, k] = _outward(low[k] - halo, False)
                packed[row, k + 3] = _outward(high[k] + halo, True)
            row += 1
            continue
        pad = Fraction(shape.radius) + Fraction(margin) / 2
        translation = None
        for i, p in enumerate(path.start):
            start = tuple(map(Fraction, p))
            if turn is None:
                end = start if path.end is None else tuple(map(Fraction, path.end[i]))
                if shape.rigid:
                    delta = tuple(y - x for x, y in zip(start, end, strict=True))
                    if translation is not None and delta != translation:
                        raise ValueError(
                            "rigid motion needs a common translation or an explicit rigid turn"
                        )
                    translation = delta
                else:
                    vertex = (shape.key.world, shape.key.body, shape.vertex_ids[i])
                    if material_paths.setdefault(vertex, (start, end)) != (start, end):
                        raise ValueError("shared material vertex has inconsistent motion")
                low, high = start, end
                extent = pad
            else:
                origin = tuple(map(Fraction, turn.pivot_start))
                target = tuple(map(Fraction, turn.pivot_end))
                if turn.angle == 0:
                    low = start
                    high = tuple(p0 + q - o for p0, o, q in zip(start, origin, target, strict=True))
                    extent = pad
                else:
                    low, high = origin, target
                    extent = pad + sum(abs(x - y) for x, y in zip(start, origin, strict=True))
            for k in range(3):
                packed[row, k] = _outward(min(low[k], high[k]) - extent, False)
                packed[row, k + 3] = _outward(max(low[k], high[k]) + extent, True)
            row += 1
    return packed


def _host_bounds(offsets, envelopes):
    bounds = np.empty((len(offsets) - 1, 6), np.float32)
    for i, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        vertices = envelopes[lo:hi]
        bounds[i, :3] = vertices[:, :3].min(axis=0)
        bounds[i, 3:] = vertices[:, 3:].max(axis=0)
    return bounds


def _host_query(offsets, tags, pairs, envelopes):
    bounds = _host_bounds(offsets, envelopes)
    flags = np.zeros(len(pairs), np.int32)
    for row, (a, b, excluded) in enumerate(pairs):
        if tags[a, 0] != tags[b, 0]:
            flags[row] = 1
        elif tags[a, 2] and tags[a, 1] == tags[b, 1]:
            flags[row] = 2
        elif not (tags[a, 3] & tags[b, 4] and tags[b, 3] & tags[a, 4]):
            flags[row] = 3
        elif excluded:
            flags[row] = 4
        elif tags[a, 5] or tags[b, 5]:
            continue
        elif np.any(bounds[a, :3] > bounds[b, 3:]) or np.any(bounds[b, :3] > bounds[a, 3:]):
            flags[row] = 5
    return bounds, flags


def _address(shape, weights):
    return tuple(
        sorted((node, float(w)) for node, w in zip(shape.vertex_ids, weights, strict=True))
    )


def _static_witness(a, b, x, y):
    if {a.kind, b.kind} != {"sphere", "triangle"}:
        return None
    sphere_first = a.kind == "sphere"
    face = b if sphere_first else a
    if face.radius != 0:
        return None
    pair = closest_point_triangle(x[0], y) if sphere_first else closest_point_triangle(y[0], x)
    if sphere_first:
        p, q = pair.first, pair.second
        wa, wb = _address(a, (1.0,)), _address(b, pair.second_weights)
    else:
        p, q = pair.second, pair.first
        wa, wb = _address(a, pair.second_weights), _address(b, (1.0,))
    delta = q - p
    distance = float(np.hypot.reduce(delta))
    gap = distance - (a.radius + b.radius)
    if distance == 0:
        return CollisionWitness(gap, None, None, None, wa, wb)
    normal = delta / distance
    return CollisionWitness(
        gap,
        tuple(map(float, normal)),
        tuple(map(float, p + a.radius * normal)),
        tuple(map(float, q - b.radius * normal)),
        wa,
        wb,
    )


@dataclass(frozen=True)
class _NarrowFailure:
    status: str
    reason: str
    features = ()


def _pair(a, b, ma, mb, code, analytic, seeds):
    family = "RR" if a.rigid and b.rigid else "RD" if a.rigid != b.rigid else "DD"
    fields = (a.key, b.key, family)
    if isinstance(analytic, _NarrowFailure):
        return CollisionPair(*fields, not code, analytic.status, analytic.reason)
    if code:
        return CollisionPair(
            *fields, False, "separated" if code == 5 else "filtered", _REASONS[code]
        )
    if analytic is not None:
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                if isinstance(analytic, StaticPlaneHull):
                    status, reason, witness, trace = analytic.result()
                    return CollisionPair(*fields, True, status, reason, witness, convex=trace)
                if isinstance(analytic, HullSurfaceQuery):
                    status, reason, witness, sweep, surface = analytic.result(
                        ma.moving or mb.moving, seeds
                    )
                    return CollisionPair(
                        *fields, True, status, reason, witness, sweep, hull_surface=surface
                    )
                if isinstance(analytic, PlateSurfaceQuery):
                    status, reason, witness, sweep, plate = analytic.result(
                        ma.moving or mb.moving, seeds
                    )
                    return CollisionPair(*fields, True, status, reason, witness, sweep, plate=plate)
                if isinstance(analytic, MeshMeshQuery):
                    status, reason, witness, sweep, trace = analytic.result(ma.moving or mb.moving)
                    return CollisionPair(
                        *fields, True, status, reason, witness, sweep, mesh_mesh=trace
                    )
                if isinstance(analytic, MeshRoundQuery):
                    status, reason, witness, sweep, trace = analytic.result(ma.moving or mb.moving)
                    return CollisionPair(
                        *fields, True, status, reason, witness, sweep, mesh_round=trace
                    )
                if isinstance(analytic, MeshTriangleQuery):
                    status, reason, witness, sweep, trace = analytic.result(ma.moving or mb.moving)
                    return CollisionPair(
                        *fields, True, status, reason, witness, sweep, mesh_triangle=trace
                    )
                if isinstance(analytic, MeshHullQuery):
                    status, reason, witness, sweep, mesh = analytic.result(
                        ma.moving or mb.moving, seeds
                    )
                    return CollisionPair(*fields, True, status, reason, witness, sweep, mesh=mesh)
                if isinstance(analytic, HullPairQuery):
                    status, reason, witness, sweep, convex = analytic.result(
                        ma.moving or mb.moving, seeds
                    )
                    return CollisionPair(
                        *fields, True, status, reason, witness, sweep, convex=convex
                    )
                if isinstance(analytic, TetrahedralCellQuery):
                    status, reason, witness, sweep, solid = analytic.result(
                        ma.moving or mb.moving, seeds
                    )
                    return CollisionPair(*fields, True, status, reason, witness, sweep, solid=solid)
                if isinstance(analytic, TetrahedralSurfaceQuery):
                    return CollisionPair(
                        *fields, True, *analytic.result(ma.moving or mb.moving, seeds)
                    )
                if ma.moving or mb.moving:
                    witness, sweep = (
                        analytic.sweep(seeds)
                        if isinstance(analytic, (RotatingCapsuleQuery, RotatingCapsuleFaceQuery))
                        else sweep_result(analytic, seeds)
                    )
                    hit = sweep.first_t is not None
                    if not hit and witness.shared_only:
                        return CollisionPair(
                            *fields, True, "adjacent", "shared_material_only", witness, sweep
                        )
                    return CollisionPair(
                        *fields,
                        True,
                        "hit" if hit else "separated",
                        "first_contact" if hit else "swept_separated",
                        witness,
                        sweep,
                    )
                witness, signed = analytic.sample(Fraction(0))
        except SolverFailure as error:
            return CollisionPair(*fields, True, "unresolved", str(error))
        except (OverflowError, FloatingPointError):
            return CollisionPair(*fields, True, "unresolved", "witness_outside_fp64")
        if witness.shared_only:
            return CollisionPair(*fields, True, "adjacent", "shared_material_only", witness)
        if witness.shared_material_points and witness.intersection_points:
            return CollisionPair(
                *fields, True, "touching", "distinct_material_intersection", witness
            )
        status = "overlap" if signed < 0 else "touching" if signed == 0 else "separated"
        return CollisionPair(
            *fields,
            True,
            status,
            "nonunique_normal" if witness.normal is None else "narrow_phase",
            witness,
        )
    if ma.moving or mb.moving:
        return CollisionPair(*fields, True, "unsupported", "swept_narrow_phase")
    try:
        witness = _static_witness(a, b, ma.start, mb.start)
    except SolverFailure as error:
        return CollisionPair(*fields, True, "unresolved", str(error))
    except ValueError as error:
        if str(error) not in {"degenerate triangle", "zero extent geometry"}:
            raise
        return CollisionPair(*fields, True, "unresolved", str(error))
    if witness is None:
        return CollisionPair(*fields, True, "unsupported", "shape_pair")
    gap = witness.gap_m
    status = "overlap" if gap < 0 else "touching" if gap == 0 else "separated"
    return CollisionPair(
        *fields,
        True,
        status,
        "nonunique_normal" if witness.normal is None else "narrow_phase",
        witness,
    )


def _mesh_candidates(workspace, paths, flags, envelopes, bounds, pending):
    shapes = workspace._model.shapes
    groups = {}
    for slot in np.flatnonzero(flags == 0):
        i, j, _ = workspace._pairs[slot]
        if shapes[j].kind == "mesh":
            i, j = j, i
        if shapes[i].kind != "mesh" or shapes[j].kind != "hull":
            continue
        if any(
            s.radius or (paths[s.key].turn and paths[s.key].turn.angle)
            for s in (shapes[i], shapes[j])
        ):
            continue
        groups.setdefault(i, []).append((int(slot), j))
    selected = {}
    for i, partners in groups.items():
        shape = shapes[i]
        rows = workspace._mesh_rows[i]
        corners = envelopes[rows]
        leaves = np.column_stack((corners[:, :, :3].min(axis=1), corners[:, :, 3:].max(axis=1)))
        key = ("mesh", shape.key, shape.revision)
        hits = workspace._trees.facets(
            pending, key, leaves, bounds[[j for _, j in partners]], workspace._engine
        )
        selected.update((slot, row) for (slot, _), row in zip(partners, hits, strict=True))
    # Round-body samples require a nearest-distance upper bound, which is
    # available only after full closed-mesh validation. Bind a lazy selector
    # here, retaining the same transactional BVH layout publication.
    for slot in np.flatnonzero(flags == 0):
        i, j, _ = workspace._pairs[slot]
        if shapes[j].kind == "mesh":
            i, j = j, i
        shape, other = shapes[i], shapes[j]
        if shape.kind != "mesh" or other.kind not in ("sphere", "capsule") or shape.radius:
            continue

        def selector(mesh, shape=shape):
            from ._mesh_round_candidates import MeshRoundFaceSelector

            def query_boxes(binding, leaves, queries):
                try:
                    return workspace._trees.facets(
                        pending,
                        ("mesh", binding),
                        leaves,
                        queries,
                        workspace._engine,
                    )
                except Exception as error:
                    # Backend faults must escape the narrow-phase unknown
                    # handler and abort publication of the entire query.
                    workspace._close_locked()
                    raise RuntimeError("mesh-round face candidate query failed") from error
                except BaseException:
                    workspace._close_locked()
                    raise

            return MeshRoundFaceSelector(shape, mesh, query_boxes)

        selected[int(slot)] = selector
    return selected


def _proved_sheet_pairs(workspace, paths, flags, margin):
    bounds = workspace._sheet_bounds
    if bounds is None:
        return {}
    rows = {}
    for slot, common in bounds.classify(paths, flags, margin).items():
        i, j, _ = workspace._pairs[slot]
        a, b = workspace._model.shapes[i], workspace._model.shapes[j]
        if not common:
            rows[slot] = CollisionPair(a.key, b.key, "DD", False, "separated", "sheet_projection")
            continue
        ma, mb = paths[a.key], paths[b.key]
        end = ma.start if ma.end is None else ma.end
        points = []
        for node in common:
            position = tuple(map(float, end[a.vertex_ids.index(node)]))
            weights_a = tuple((k, float(k == node)) for k in sorted(a.vertex_ids))
            weights_b = tuple((k, float(k == node)) for k in sorted(b.vertex_ids))
            points.append(MaterialContactPoint(position, weights_a, weights_b))
        points.sort(key=lambda p: (p.first_weights, p.second_weights))
        witness = CollisionWitness(
            0.0,
            None,
            None,
            None,
            (),
            (),
            "host-affine-triangle-pair",
            shared_material_points=tuple(points),
        )
        sweep = CollisionSweep(0.0, 0.0, None, None, None) if ma.moving or mb.moving else None
        rows[slot] = CollisionPair(
            a.key, b.key, "DD", True, "adjacent", "shared_material_only", witness, sweep
        )
    return rows


def _detect_pairs(
    workspace,
    paths,
    flags,
    selected,
    proximity=False,
    resolved=None,
    *,
    pair_start=0,
    pair_slots=None,
    preserve_batches=False,
):
    rows = []
    shapes = workspace._model.shapes
    resolved = {} if resolved is None else resolved
    # Bound temporary exact feature storage independently of the model's pair capacity.
    valid = {}
    mesh_issues = {}
    hulls = {}
    meshes = {}
    plates = {}

    def prepared_hull(shape, path):
        if shape.key not in hulls:
            try:
                hulls[shape.key] = HullShape(shape, path)
            except ValueError as error:
                hulls[shape.key] = _NarrowFailure("invalid_geometry", str(error))
            except SolverFailure as error:
                hulls[shape.key] = _NarrowFailure("unresolved", str(error))
        return hulls[shape.key]

    def prepared_mesh(shape, path):
        if shape.key not in meshes:
            try:
                meshes[shape.key] = workspace._validated_meshes.get(shape, path, ClosedMesh)
            except ValueError as error:
                meshes[shape.key] = _NarrowFailure("invalid_geometry", str(error))
            except SolverFailure as error:
                meshes[shape.key] = _NarrowFailure("unresolved", str(error))
        return meshes[shape.key]

    def valid_body(shape):
        body = shape.key.world, shape.key.body
        if body not in valid:
            valid[body] = all(
                positive_cell(paths[k])
                for k in workspace.exterior_faces
                if (k.world, k.body) == body
            )
        return valid[body]

    def solid_issue(shape):
        body = shape.key.world, shape.key.body
        if body not in mesh_issues:
            if not valid_body(shape):
                mesh_issues[body] = ("invalid_geometry", "tetrahedron_nonpositive_on_path")
            else:
                cells = [
                    s
                    for s in shapes
                    if s.kind == "tetrahedron" and (s.key.world, s.key.body) == body
                ]
                try:
                    mesh_issues[body] = volume_mesh_issue(cells, paths)
                except SolverFailure as error:
                    mesh_issues[body] = ("unresolved", str(error))
        return mesh_issues[body]

    # A thick cloth/cell pair can contribute 4 outer faces x 8 skin triangles.
    batch_size = (
        4 if workspace.exterior_faces or any(s.kind in ("hull", "plate") for s in shapes) else 128
    )
    if pair_slots is None:
        pairs = workspace._pairs[pair_start : pair_start + len(flags)]
    else:
        pair_slots = np.asarray(pair_slots)
        if pair_start or pair_slots.shape != (len(flags),) or pair_slots.dtype.kind not in "iu":
            raise ValueError("compact slots must match the ordered classification vector")
        if len(pair_slots) and (
            pair_slots[0] < 0
            or pair_slots[-1] >= len(workspace._pairs)
            or np.any(pair_slots[1:] <= pair_slots[:-1])
        ):
            raise ValueError("compact slots must be distinct ordered global pair indices")
        pairs = workspace._pairs[pair_slots]
    if preserve_batches and pair_slots is not None:
        # Ordinary detect keeps the old global batches: removing filtered rows
        # must not regroup active features into different device launches.
        edges = np.flatnonzero(np.diff(pair_slots // batch_size)) + 1
        batches = zip((0, *edges), (*edges, len(flags)), strict=True) if len(flags) else ()
    else:
        batches = (
            (offset, min(offset + batch_size, len(flags)))
            for offset in range(0, len(flags), batch_size)
        )
    for offset, limit in batches:
        batch = []
        features = []
        for local, (i, j, _) in enumerate(pairs[offset:limit]):
            a, b = shapes[i], shapes[j]
            ma, mb = paths[a.key], paths[b.key]
            code = int(flags[offset + local])
            slot = (
                pair_start + offset + local
                if pair_slots is None
                else int(pair_slots[offset + local])
            )
            ready = resolved.get(slot)
            if code == 0 and (isinstance(ma, TwoHingeMotion) or isinstance(mb, TwoHingeMotion)):
                status, reason, witness, sweep = serial_sphere_contact(a, b, ma, mb)
                family = "RR" if a.rigid and b.rigid else "RD"
                ready = CollisionPair(a.key, b.key, family, True, status, reason, witness, sweep)
            elif code == 0 and (a.curved is not None or b.curved is not None):
                family = "RR" if a.rigid and b.rigid else "RD"
                status, reason, witness, trace, sweep = curved_solid_contact(a, b, ma, mb)
                support_map = None
                if reason in ("curved_shape_pair", "curved_sweep") and (ma.moving or mb.moving):
                    moving_support = affine_convex_contact(a, b, ma, mb)
                    if moving_support is not None:
                        status, reason, witness, support_map, sweep = moving_support
                elif reason == "curved_shape_pair":
                    fallback = static_convex_support(a, b, ma, mb)
                    if fallback is not None:
                        status, reason, witness, support_map = fallback
                ready = CollisionPair(
                    a.key,
                    b.key,
                    family,
                    True,
                    status,
                    reason,
                    witness,
                    sweep,
                    curved=trace,
                    support_map=support_map,
                )
            elif code == 0 and {a.kind, b.kind} == {"hull", "sphere"}:
                # At positive separation a sphere has one closest material point
                # on a closed convex solid, including on an edge or vertex.
                if ma.moving or mb.moving:
                    answer = affine_convex_contact(
                        a, b, ma, mb, hull_getter=workspace._validated_hulls.get
                    )
                    if answer is None:
                        answer = ("unsupported", "sphere_hull_motion", None, None, None)
                    status, reason, witness, trace, sweep = answer
                else:
                    status, reason, witness, trace = static_convex_support(
                        a, b, ma, mb, hull_getter=workspace._validated_hulls.get
                    )
                    sweep = None
                ready = CollisionPair(
                    a.key, b.key, "RR", True, status, reason, witness, sweep, support_map=trace
                )
            elif code == 0 and (
                (a.kind == "heightfield" and b.kind in ("sphere", "rounded_particle"))
                or (b.kind == "heightfield" and a.kind in ("sphere", "rounded_particle"))
            ):
                terrain, sphere = (i, j) if a.kind == "heightfield" else (j, i)
                selector = (
                    partial(workspace._heightfield_faces, terrain, sphere)
                    if workspace._engine is not None
                    else None
                )
                status, reason, witness, chart, sweep = heightfield_sphere_contact(
                    a, b, ma, mb, face_selector=selector
                )
                family = "RR" if shapes[sphere].rigid else "RD"
                ready = CollisionPair(
                    a.key, b.key, family, True, status, reason, witness, sweep, heightfield=chart
                )
            if ready is not None:
                batch.append((a, b, ma, mb, code, ready, 0, 0))
                continue
            analytic = None
            if {a.kind, b.kind} == {"plane", "hull"} and code in (0, 5):
                plane_first = a.kind == "plane"
                plane, hs, pp, hp = (a, b, ma, mb) if plane_first else (b, a, mb, ma)
                if plane.radius or hs.radius or pp.moving or hp.moving:
                    if not code:
                        analytic = _NarrowFailure("unsupported", "plane_hull_motion_or_rounding")
                else:
                    hull = prepared_hull(hs, hp)
                    if isinstance(hull, _NarrowFailure):
                        analytic = hull
                    elif not code:
                        analytic = StaticPlaneHull(hull, plane, pp, plane_first, proximity)
            elif (
                "plate" in (a.kind, b.kind)
                and {a.kind, b.kind} & {"particle", "triangle"}
                and code in (0, 5)
            ):
                plate_first = a.kind == "plate"
                ps, other, mp, mc = (a, b, ma, mb) if plate_first else (b, a, mb, ma)
                if other.radius or (mp.turn is not None and mp.turn.angle):
                    if not code:
                        analytic = _NarrowFailure("unsupported", "plate_rotation_or_cloth_offset")
                else:
                    if ps.key not in plates:
                        try:
                            plates[ps.key] = RoundedPlate(ps, mp)
                        except ValueError as error:
                            plates[ps.key] = _NarrowFailure("invalid_geometry", str(error))
                    plate = plates[ps.key]
                    if isinstance(plate, _NarrowFailure):
                        analytic = plate
                    elif not code:
                        analytic = PlateSurfaceQuery(plate, other, mc, plate_first)
            elif {a.kind, b.kind} == {"hull", "triangle"} and code in (0, 5):
                hull_first = a.kind == "hull"
                hs, cs, hp, cp = (a, b, ma, mb) if hull_first else (b, a, mb, ma)
                if hs.radius or cs.radius or (hp.turn is not None and hp.turn.angle):
                    if not code:
                        analytic = _NarrowFailure("unsupported", "hull_rotation_or_surface_offset")
                else:
                    hull = prepared_hull(hs, hp)
                    if isinstance(hull, _NarrowFailure):
                        analytic = hull
                    elif not code:
                        analytic = HullSurfaceQuery(
                            hs, hull, cs, cp, hull_first, proximity=proximity
                        )
            elif a.kind == b.kind == "mesh" and code in (0, 5):
                rotating = any(path.turn and path.turn.angle for path in (ma, mb))
                if a.radius or b.radius:
                    if not code:
                        analytic = _NarrowFailure("unsupported", "mesh_rounding_or_rotation")
                elif not rotating or not code:
                    first, second = prepared_mesh(a, ma), prepared_mesh(b, mb)
                    if isinstance(first, _NarrowFailure):
                        analytic = first
                    elif isinstance(second, _NarrowFailure):
                        analytic = second
                    elif not code:
                        analytic = (
                            RotatingMeshSolidQuery(first, second, a, b, ma, mb)
                            if rotating
                            else MeshMeshQuery(first, second)
                        )
            elif code in (0, 5) and (
                (a.kind == "mesh" and b.kind in ("sphere", "capsule"))
                or (b.kind == "mesh" and a.kind in ("sphere", "capsule"))
            ):
                mesh_first = a.kind == "mesh"
                ms, rs, mp, rp = (a, b, ma, mb) if mesh_first else (b, a, mb, ma)
                mesh_rotates = mp.turn is not None and mp.turn.angle != 0
                round_rotates = rp.turn is not None and rp.turn.angle != 0
                capsule_turn = round_rotates and rs.kind == "capsule" and not mesh_rotates
                dual_turn = mesh_rotates and round_rotates
                if ms.radius or (round_rotates and not capsule_turn and not dual_turn):
                    if not code:
                        analytic = _NarrowFailure("unsupported", "mesh_rounding_or_rotation")
                elif dual_turn or not mesh_rotates or not code:
                    mesh = prepared_mesh(ms, mp)
                    if isinstance(mesh, _NarrowFailure):
                        analytic = mesh
                    elif not code:
                        try:
                            if dual_turn:
                                from ._dual_turn_mesh_round import DualTurnMeshRoundQuery

                                analytic = DualTurnMeshRoundQuery(
                                    mesh,
                                    rs,
                                    mp,
                                    rp,
                                    mesh_first,
                                    face_selector=(
                                        selected[slot](mesh) if slot in selected else None
                                    ),
                                )
                            elif capsule_turn:
                                from ._rotating_capsule_mesh import RotatingCapsuleMeshQuery

                                analytic = RotatingCapsuleMeshQuery(
                                    mesh,
                                    rs,
                                    mp,
                                    rp,
                                    mesh_first,
                                    face_selector=(
                                        selected[slot](mesh) if slot in selected else None
                                    ),
                                )
                            else:
                                analytic = (
                                    RotatingMeshRoundQuery(
                                        mesh,
                                        rs,
                                        mp,
                                        rp,
                                        mesh_first,
                                        face_selector=(
                                            selected[slot](mesh) if slot in selected else None
                                        ),
                                    )
                                    if mesh_rotates
                                    else MeshRoundQuery(
                                        mesh,
                                        rs,
                                        rp,
                                        mesh_first,
                                        face_selector=(
                                            selected[slot](mesh) if slot in selected else None
                                        ),
                                    )
                                )
                        except SolverFailure as error:
                            analytic = _NarrowFailure("unresolved", str(error))
            elif {a.kind, b.kind} == {"mesh", "triangle"} and code in (0, 5):
                mesh_first = a.kind == "mesh"
                ms, cs, mp, cp = (a, b, ma, mb) if mesh_first else (b, a, mb, ma)
                if ms.radius or cs.radius or any(p.turn and p.turn.angle for p in (mp, cp)):
                    if not code:
                        analytic = _NarrowFailure("unsupported", "mesh_triangle_offset_or_rotation")
                else:
                    mesh = prepared_mesh(ms, mp)
                    if isinstance(mesh, _NarrowFailure):
                        analytic = mesh
                    elif not code:
                        analytic = MeshTriangleQuery(mesh, cs, cp, mesh_first)
            elif {a.kind, b.kind} == {"mesh", "hull"} and code in (0, 5):
                mesh_first = a.kind == "mesh"
                ms, hs, mp, hp = (a, b, ma, mb) if mesh_first else (b, a, mb, ma)
                if ms.radius or hs.radius or any(p.turn and p.turn.angle for p in (ma, mb)):
                    if not code:
                        analytic = _NarrowFailure("unsupported", "mesh_rounding_or_rotation")
                else:
                    mesh, hull = prepared_mesh(ms, mp), prepared_hull(hs, hp)
                    if isinstance(mesh, _NarrowFailure):
                        analytic = mesh
                    elif isinstance(hull, _NarrowFailure):
                        analytic = hull
                    elif not code:
                        try:
                            analytic = MeshHullQuery(mesh, hull, mesh_first, selected.get(slot))
                            workspace._mesh_work["mesh_facet_pairs_total"] += len(mesh.facets)
                            workspace._mesh_work["mesh_facet_pairs_tested"] += len(analytic.parts)
                        except SolverFailure as error:
                            analytic = _NarrowFailure("unresolved", str(error))
            elif a.kind == b.kind == "hull" and code in (0, 5):
                if (
                    a.radius
                    or b.radius
                    or any(p.turn is not None and p.turn.angle != 0 for p in (ma, mb))
                ):
                    if not code:
                        analytic = _NarrowFailure("unsupported", "convex_rounding_or_rotation")
                else:
                    first, second = prepared_hull(a, ma), prepared_hull(b, mb)
                    if isinstance(first, _NarrowFailure):
                        analytic = first
                    elif isinstance(second, _NarrowFailure):
                        analytic = second
                    elif not code:
                        try:
                            analytic = HullPairQuery(first, second, proximity=proximity)
                        except SolverFailure as error:
                            analytic = _NarrowFailure("unresolved", str(error))
            elif a.kind == b.kind == "tetrahedron" and a.key.body != b.key.body and code in (0, 5):
                issue = solid_issue(a) or solid_issue(b)
                if issue:
                    analytic = _NarrowFailure(*issue)
                elif a.radius or b.radius:
                    analytic = _NarrowFailure("unsupported", "tetrahedral_cell_offset")
                elif not code:
                    analytic = TetrahedralCellQuery(a, b, ma, mb, workspace.exterior_faces)
            elif (
                not code
                and "tetrahedron" in (a.kind, b.kind)
                and {a.kind, b.kind} & {"triangle", "sphere"}
            ):
                tet_first = a.kind == "tetrahedron"
                cell, other, mc, mo = (a, b, ma, mb) if tet_first else (b, a, mb, ma)
                analytic = TetrahedralSurfaceQuery(
                    cell,
                    other,
                    mc,
                    mo,
                    workspace.exterior_faces[cell.key],
                    tet_first,
                    valid_body(cell),
                )
            elif not code:
                analytic = (
                    round_query(a, b, ma, mb)
                    or rotating_round_query(a, b, ma, mb)
                    or sphere_face_query(a, b, ma, mb)
                    or rotating_capsule_face_query(a, b, ma, mb)
                    or capsule_face_query(a, b, ma, mb)
                    or triangle_pair_query(a, b, ma, mb, proximity=proximity)
                )
            unavailable = analytic is None or (
                isinstance(analytic, _NarrowFailure) and analytic.status == "unsupported"
            )
            if (
                not code
                and unavailable
                and any(path.turn and path.turn.angle for path in (ma, mb))
                and not (proximity and "hull" in (a.kind, b.kind))
            ):
                # A bounded point witness may serve callers that requested the usual
                # query. A complete proximity patch retains its separate contract.
                moving = affine_convex_contact(a, b, ma, mb)
                if moving is not None and moving[0] != "unsupported":
                    status, reason, witness, trace, sweep = moving
                    family = "RR" if a.rigid and b.rigid else "RD"
                    result = CollisionPair(
                        a.key,
                        b.key,
                        family,
                        True,
                        status,
                        reason,
                        witness,
                        sweep,
                        support_map=trace,
                    )
                    batch.append((a, b, ma, mb, code, result, 0, 0))
                    continue
            begin = len(features)
            if analytic is not None and (ma.moving or mb.moving):
                features.extend(analytic.features)
            batch.append((a, b, ma, mb, code, analytic, begin, len(features)))
        if workspace._engine is None:
            seeds = [None] * len(features)
        else:
            try:
                seeds = workspace._engine.entry_times(features)
            except BaseException:
                workspace._close_locked()
                raise
        for a, b, ma, mb, code, analytic, start, end in batch:
            if isinstance(analytic, CollisionPair):
                rows.append(analytic)
                continue
            proposals = seeds[start:end]
            if isinstance(analytic, HullPairQuery):
                proposals = None
                if workspace._engine is not None:
                    try:
                        proposals = workspace._engine.hull_intervals(*analytic.device_inputs())
                    except BaseException:
                        workspace._close_locked()
                        raise
            if isinstance(analytic, MeshHullQuery):
                proposals = None
                if workspace._engine is not None:
                    try:
                        proposals = [
                            workspace._engine.hull_intervals(*part.device_inputs())
                            for part in analytic.parts
                        ]
                    except BaseException:
                        workspace._close_locked()
                        raise
            rows.append(_pair(a, b, ma, mb, code, analytic, proposals))
    return tuple(rows)


def _filtered_templates(shapes, pairs):
    """Freeze only model-defined filters, in the unmodified global pair order."""
    codes, rows = [], []
    for i, j, excluded in pairs:
        a, b = shapes[i], shapes[j]
        if a.key.world != b.key.world:
            code = 1
        elif a.rigid and a.key.body == b.key.body:
            code = 2
        elif not (a.group & b.mask and b.group & a.mask):
            code = 3
        elif excluded:
            code = 4
        else:
            code = 0
        codes.append(code)
        rows.append(_pair(a, b, None, None, code, None, None) if code else None)
    # bytes-backed storage prevents a changed classification from rewriting
    # the model's filter codes or a previously published frozen row.
    return np.frombuffer(bytes(codes), dtype=np.uint8), tuple(rows)


def _complete_pairs(workspace, paths, flags, selected, proximity, resolved):
    """Reuse matching immutable filters; every code 0/5 retains the old narrow path."""
    codes = workspace._filtered_codes
    reuse = (codes != 0) & (flags == codes)
    if not np.any(reuse):
        return _detect_pairs(workspace, paths, flags, selected, proximity, resolved)
    slots = np.flatnonzero(~reuse)
    active = _detect_pairs(
        workspace,
        paths,
        flags[slots],
        selected,
        proximity,
        resolved,
        pair_slots=slots,
        preserve_batches=True,
    )
    rows = list(workspace._filtered_rows)
    for slot, row in zip(slots, active, strict=True):
        rows[slot] = row
    return tuple(rows)


@dataclass
class _QueryDraft:
    layouts: dict
    result: CollisionDetection | None
    publications: dict = field(default_factory=dict)


class CollisionWorkspace:
    """One immutable model, one explicit broad-phase backend and one publication."""

    def __init__(
        self,
        model,
        backend="host",
        *,
        cache_root=None,
        broad_phase="all_pairs",
        mesh_midphase="all_facets",
        sheet_bounds=False,
    ):
        self._initialize(model, backend, cache_root, broad_phase, mesh_midphase, sheet_bounds, None)

    @classmethod
    def _from_world_pairs(cls, model, backend, pairs, *, cache_root=None):
        """Use an already partitioned host table for a single all-pairs backend batch."""
        if not (
            isinstance(pairs, np.ndarray)
            and pairs.dtype == np.int32
            and pairs.ndim == 2
            and pairs.shape[1] == 3
            and pairs.flags.c_contiguous
        ):
            raise ValueError("world pairs require a contiguous int32 array with three columns")
        instance = cls.__new__(cls)
        instance._initialize(model, backend, cache_root, "all_pairs", "all_facets", False, pairs)
        return instance

    def _initialize(
        self, model, backend, cache_root, broad_phase, mesh_midphase, sheet_bounds, pairs
    ):
        if not isinstance(model, CollisionModel):
            raise TypeError("collision workspace requires a CollisionModel")
        if backend not in ("host", "interpret", "cuda"):
            raise ValueError("collision backend must be host, interpret or cuda")
        if broad_phase not in ("all_pairs", "sap", "bvh"):
            raise ValueError("broad phase must be all_pairs, sap or bvh")
        if mesh_midphase not in ("all_facets", "bvh"):
            raise ValueError("mesh midphase must be all_facets or bvh")
        shapes = model.shapes
        if not isinstance(sheet_bounds, bool):
            raise TypeError("sheet_bounds must be a boolean")
        self._sheet_bounds = SheetPairBounds(shapes) if sheet_bounds else None
        self._exterior_faces = exterior_faces(shapes)
        self._offsets = np.array(
            [0, *np.cumsum([len(s.vertex_ids) for s in shapes], dtype=np.int32)], dtype=np.int32
        )
        self._tags = np.array(
            [
                (s.key.world, s.key.body, int(s.rigid), s.group, s.mask, int(s.kind == "plane"))
                for s in shapes
            ],
            dtype=np.int32,
        ).reshape(-1, 6)
        self._world_partitioned = pairs is not None
        if pairs is None:
            excluded = set(model.excluded)
            pairs = np.array(
                [
                    (i, j, int((shapes[i].key, shapes[j].key) in excluded))
                    for i, j in combinations(range(len(shapes)), 2)
                ],
                dtype=np.int32,
            ).reshape(-1, 3)
        else:
            i, j, excluded = pairs.T
            if (
                np.any(i < 0)
                or np.any(j >= len(shapes))
                or np.any(i >= j)
                or np.any((excluded < 0) | (excluded > 1))
                or np.any(self._tags[i, 0] != self._tags[j, 0])
            ):
                raise ValueError("world pairs contain an invalid index, world or exclusion")
            pairs.flags.writeable = False
        self._pairs = pairs
        self._filtered_codes, self._filtered_rows = _filtered_templates(shapes, pairs)
        self._broad_phase = broad_phase
        self._spatial = (
            SpatialPairs(self._tags, self._pairs, broad_phase)
            if broad_phase != "all_pairs"
            else None
        )
        self._trees = CollisionTrees()
        self._mesh_midphase = mesh_midphase
        self._validated_meshes = ValidatedMeshCache()
        from ._validated_hull_cache import ValidatedHullCache

        self._validated_hulls = ValidatedHullCache(shapes)
        self._mesh_work = dict(mesh_facet_pairs_total=0, mesh_facet_pairs_tested=0)
        self._mesh_rows = {}
        if mesh_midphase == "bvh":
            for index, shape in enumerate(shapes):
                if shape.kind == "mesh":
                    by_id = {k: self._offsets[index] + j for j, k in enumerate(shape.vertex_ids)}
                    self._mesh_rows[index] = np.asarray(
                        [[by_id[k] for k in face] for face in shape.triangles], dtype=np.int32
                    )
        self._times = dict(envelope_ns=0, broad_ns=0, midphase_ns=0, narrow_ns=0)
        self._model, self._backend = model, backend
        self._lock = RLock()
        self._draft = None
        self._closed = False
        self._last = None
        self._boundary_dispatcher = None
        self._boundary_close_errors = ()
        self._engine = None
        if backend != "host":
            from ..backends.tyx_collision import TyxCollisionBatch

            self._engine = TyxCollisionBatch(
                backend, self._offsets, self._tags, self._pairs, cache_root, spatial=self._spatial
            )

    @property
    def exterior_faces(self):
        """Outward vertex ID triples grouped by owning tetrahedron, after internal cancellation."""
        return self._exterior_faces

    @property
    def last_result(self):
        with self._lock:
            return self._last

    def boundary_distances(self, motion, *, margin=0.0, limits=None):
        """Current sphere/capsule-to-surface boundary proximity on TYX.

        Candidates cover the declared boundary band. This does not classify
        solid interiors, compute swept contacts, or publish force sites.
        """
        with self._lock:
            if self._closed:
                raise RuntimeError("collision workspace is closed")
            if self._backend not in ("interpret", "cuda"):
                raise ValueError("boundary distance dispatch requires interpret or cuda")
            if self._boundary_dispatcher is None:
                from ._triangle_distance_dispatch import BoundaryDistanceDispatcher

                self._boundary_dispatcher = BoundaryDistanceDispatcher(self)
            return self._boundary_dispatcher.query(motion, margin=margin, limits=limits)

    @property
    def last_boundary_distances(self):
        """Last committed boundary aggregate, separate from ordinary detection."""
        with self._lock:
            return None if self._boundary_dispatcher is None else self._boundary_dispatcher.last

    def require_boundary_distances(self, packet, motion, *, margin=0.0):
        """Reject old, foreign or unpublished boundary results for these inputs."""
        with self._lock:
            if self._closed:
                raise RuntimeError("collision workspace is closed")
            if self._boundary_dispatcher is None:
                raise ValueError("no boundary distance query has been published")
            return self._boundary_dispatcher.require_current(packet, motion, margin=margin)

    @contextmanager
    def transaction(self):
        """Publish a group of geometry queries and associated physical frames on success.

        Nested groups join the enclosing commit. Failed work still contributes to
        diagnostics and a backend fault still closes the workspace.
        """
        with self._lock:
            if self._closed:
                raise RuntimeError("collision workspace is closed")
            parent = self._draft
            draft = (
                _QueryDraft(self._trees.layouts, self._last)
                if parent is None
                else _QueryDraft(parent.layouts, parent.result, parent.publications.copy())
            )
            self._draft = draft
            try:
                yield self
                if self._closed:
                    raise RuntimeError("collision workspace closed during transaction")
                if parent is None:
                    self._trees.layouts, self._last = draft.layouts, draft.result
                    for publish, frame in draft.publications.items():
                        publish(frame)
                else:
                    parent.layouts, parent.result = draft.layouts, draft.result
                    parent.publications.update(draft.publications)
            finally:
                self._draft = parent

    def _stage_publication(self, publish, frame):
        self._draft.publications[publish] = frame

    def stats(self):
        with self._lock:
            base = (
                {"backend": "host", "completed_launches": 0}
                if self._engine is None
                else self._engine.stats()
            )
            return {
                **base,
                **self._times,
                **self._trees.counts,
                **self._mesh_work,
                **self._validated_meshes.stats(),
                **self._validated_hulls.stats(),
                **(
                    {
                        "sheet_pairs_adjacent": self._sheet_bounds.adjacent,
                        "sheet_pairs_far": self._sheet_bounds.far,
                        "sheet_pairs_fallback": self._sheet_bounds.fallback,
                    }
                    if self._sheet_bounds is not None
                    else {}
                ),
                "mesh_midphase": self._mesh_midphase,
                "broad_phase": self._broad_phase,
                "sap_window_pairs": self._spatial.window_pairs if self._spatial else 0,
                "sap_box_tests": self._spatial.box_tests if self._spatial else 0,
            }

    def _classify_world_envelopes(self, envelopes, *, pending=None):
        """Classify precisely this workspace's pair table without publishing results."""
        try:
            if self._engine is None and self._spatial is not None:
                space = self._spatial
                bounds = _host_bounds(self._offsets, envelopes)
                if space.mode == "bvh":
                    flags = space.tree_flags(bounds, self._trees, pending)
                else:
                    flags = space.decode_sap(space.host_sap(bounds, space.order(bounds)))
            elif self._engine is None:
                bounds, flags = _host_query(self._offsets, self._tags, self._pairs, envelopes)
            elif self._broad_phase == "bvh":
                bounds, flags = self._engine.query(envelopes, trees=self._trees, pending=pending)
            else:
                bounds, flags = self._engine.query(envelopes)
            if (
                bounds.shape != (len(self._model.shapes), 6)
                or flags.shape != (len(self._pairs),)
                or not np.isfinite(bounds).all()
                or np.any(bounds[:, :3] > bounds[:, 3:])
                or np.any(flags < 0)
                or np.any(flags >= len(_REASONS))
            ):
                raise SolverFailure("invalid collision broad-phase output")
            return bounds, flags
        except BaseException:
            self._close_locked()
            raise

    def _heightfield_faces(self, terrain, sphere):
        heights = self._model.shapes[terrain].heightfield.heights_yx
        try:
            faces = self._engine.heightfield_face_candidates(
                terrain, sphere, len(heights), len(heights[0])
            )
            if not isinstance(faces, tuple):
                raise RuntimeError("invalid heightfield candidate selection")
            return faces
        except BaseException:
            self._close_locked()
            raise

    def _close_locked(self):
        if self._closed and self._boundary_close_errors:
            raise BaseExceptionGroup(
                "boundary workspace cleanup remains unresolved", list(self._boundary_close_errors)
            )
        if not self._closed:
            self._closed = True
            self._validated_meshes.clear()
            self._validated_hulls.clear()
            if self._boundary_dispatcher is not None:
                # These are independent owners. Attempt each once even when a
                # sibling reports an opaque release failure; never retry it.
                errors = []
                for owner in (self._boundary_dispatcher, self._engine):
                    if owner is None:
                        continue
                    try:
                        owner.close()
                    except BaseException as error:
                        errors.append(error)
                self._boundary_close_errors = tuple(errors)
                if errors:
                    raise BaseExceptionGroup("boundary workspace cleanup failed", errors)
                return
            if self._engine is not None:
                self._engine.close()

    def close(self):
        with self._lock:
            self._close_locked()

    def __enter__(self):
        if self._closed:
            raise RuntimeError("collision workspace is closed")
        return self

    def __exit__(self, *args):
        self.close()


def _bind_witness_shapes(model, rows):
    """Retain the immutable registrations needed to revalidate material witnesses.

    Full and compact publications must carry the same binding. A sparse buffer
    may omit separated pairs, but cannot strip the physical shape provenance of
    a retained touching/hit row.
    """
    # Store references to immutable rigid registrations. Heightfields require
    # a separate binding for their grid frame before an impulse can use them.
    shapes = {s.key: s for s in model.shapes if s.rigid and s.kind != "heightfield"}
    return tuple(
        replace(row, witness_shapes=(shapes[row.first], shapes[row.second]))
        if row.status in ("touching", "hit") and row.first in shapes and row.second in shapes
        else row
        for row in rows
    )


def _detection_result(model, paths, backend, count, rows, bounds):
    """Build public diagnostics using the caller's model and corresponding bounds slice."""
    boxes = tuple(
        CollisionBounds(s.key, s.revision, None, None)
        if s.kind == "plane"
        else CollisionBounds(
            s.key, s.revision, tuple(map(float, row[:3])), tuple(map(float, row[3:]))
        )
        for s, row in zip(model.shapes, bounds, strict=True)
    )
    bound_rows = _bind_witness_shapes(model, rows)
    return CollisionDetection(
        "ok",
        backend,
        count,
        bound_rows,
        boxes,
        solid_body_pairs(model, paths, rows)
        if any(s.kind == "tetrahedron" for s in model.shapes)
        else (),
    )


def _material_face_broad_pairs(model, paths, workspace, margin):
    """Query allowed finite-face AABB pairs without replacing the published collision result."""
    if not isinstance(workspace, CollisionWorkspace) or workspace._model is not model:
        raise ValueError("collision workspace belongs to a different model")
    with workspace._lock:
        if workspace._closed:
            raise RuntimeError("collision workspace is closed")
        if set(paths) != {shape.key for shape in model.shapes}:
            raise ValueError("motion keys must exactly cover the collision model")
        start = perf_counter_ns()
        envelopes = _envelopes(model, paths, margin)
        broad_start = perf_counter_ns()
        workspace._times["envelope_ns"] += broad_start - start
        draft = workspace._draft
        layouts = workspace._trees.layouts if draft is None else draft.layouts
        _, flags = workspace._classify_world_envelopes(envelopes, pending=layouts.copy())
        workspace._times["broad_ns"] += perf_counter_ns() - broad_start
        return tuple(
            (int(i), int(j))
            for (i, j, _), flag in zip(workspace._pairs, flags, strict=True)
            if flag == 0
        )


def detect(model, motion, policy, workspace):
    """Query every registered pair. Never publish a partial or over-capacity result.

    The selected backend supplies the broad phase and, for supported swept
    features, entry proposals. Stored-coordinate feature tests bound the first event.
    """
    if not isinstance(workspace, CollisionWorkspace) or workspace._model is not model:
        raise ValueError("workspace is bound to a different collision model")
    if workspace._world_partitioned:
        raise ValueError("world-partitioned workspaces require a per-world detect query")
    if not isinstance(policy, CollisionPolicy):
        raise TypeError("query requires a CollisionPolicy")
    with workspace._lock:
        if workspace._closed:
            raise RuntimeError("collision workspace is closed")
        if not isinstance(motion, Mapping):
            raise TypeError("motion must be a mapping keyed by CollisionKey")
        paths = dict(motion)
        if set(paths) != {s.key for s in model.shapes}:
            raise ValueError("motion keys must exactly cover the collision model")
        stamp = perf_counter_ns()
        envelopes = _envelopes(model, paths, policy.margin)
        broad_start = perf_counter_ns()
        workspace._times["envelope_ns"] += broad_start - stamp
        draft = workspace._draft
        pending = (workspace._trees.layouts if draft is None else draft.layouts).copy()
        bounds, flags = workspace._classify_world_envelopes(envelopes, pending=pending)
        narrow_start = perf_counter_ns()
        workspace._times["broad_ns"] += narrow_start - broad_start
        resolved = _proved_sheet_pairs(workspace, paths, flags, policy.margin)
        count = int(np.count_nonzero(flags == 0)) - sum(not p.candidate for p in resolved.values())
        if count > policy.candidate_capacity:
            return CollisionDetection("capacity_exceeded", workspace._backend, count, (), ())
        selected = {}
        if workspace._mesh_midphase == "bvh":
            try:
                selected = _mesh_candidates(workspace, paths, flags, envelopes, bounds, pending)
            except BaseException:
                workspace._close_locked()
                raise
            after_mid = perf_counter_ns()
            workspace._times["midphase_ns"] += after_mid - narrow_start
            narrow_start = after_mid
        rows = _complete_pairs(
            workspace, paths, flags, selected, policy.proximity_patches, resolved
        )
        result = _detection_result(model, paths, workspace._backend, count, rows, bounds)
        workspace._times["narrow_ns"] += perf_counter_ns() - narrow_start
        if draft is None:
            workspace._trees.layouts, workspace._last = pending, result
        else:
            draft.layouts, draft.result = pending, result
        return result
