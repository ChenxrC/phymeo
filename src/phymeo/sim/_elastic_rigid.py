"""Collision surfaces and articulated response of a compiled PhyCore model."""

from dataclasses import dataclass
from itertools import combinations, product

import numpy as np


@dataclass(frozen=True)
class RigidMeshContact:
    world: int
    shape: str
    body: str | None
    point: tuple
    normal: tuple  # toward rigid
    nodes: tuple
    weights: tuple  # positive, on soft surface
    normal_impulse: float
    tangent_impulse: tuple  # on rigid, world axes
    generalized_impulse: tuple  # public velocity order in this world


def _box(size):
    # Bit order x,y,z. Keep face diagonals out of the physical edge list.
    x = np.array(list(product((-1., 1.), repeat=3))) * size
    edges = [(i, j) for i, j in combinations(range(8), 2) if (i ^ j) in (1, 2, 4)]
    faces = []
    for a, b in combinations((1, 2, 4), 2):
        for c in (0, 7-a-b):
            faces.extend(((c, c+a, c+a+b), (c, c+a+b, c+b)))
    return x, edges, faces


def _convex_surface(model, geom):
    """Use the compiled collision hull, excluding face diagonals and interior vertices."""
    mesh = int(model.geom_dataid.host_view()[0, geom])
    if mesh < 0:
        raise ValueError("coupling mesh has no compiled geometry")
    start = int(model.mesh_polyadr.host_view()[mesh])
    count = int(model.mesh_polynum.host_view()[mesh])
    if start < 0 or count < 4:
        raise ValueError("coupling requires a closed convex mesh")
    offsets = model.mesh_polyvertadr.host_view()
    sizes = model.mesh_polyvertnum.host_view()
    nodes = model.mesh_polyvert.host_view()
    base = int(model.mesh_vertadr.host_view()[mesh])
    vertices = model.mesh_vert.host_view()
    edges, faces, ids = set(), [], {}
    for face in range(start, start+count):
        first, size = int(offsets[face]), int(sizes[face])
        ring = [ids.setdefault(int(i), len(ids)) for i in nodes[first:first+size]]
        if len(set(ring)) != size or size < 3:
            raise ValueError("invalid polygon in compiled collision hull")
        for i, j in zip(ring, ring[1:]+ring[:1], strict=True):
            edges.add((min(i, j), max(i, j)))
        faces.extend((ring[0], ring[i], ring[i+1]) for i in range(1, size-1))
    return vertices[base+np.asarray(list(ids))].astype(float), sorted(edges), faces


class RigidInterface:
    """Use the compiler's geometry, joint order, COM motion axes and CRB inertia."""

    def __init__(self, model, meshes, clearance, friction, names):
        from .._multibody._src.types import GeomType

        self.to_mesh = None
        self.layout = model._multibody_layout
        # A scene may put a static plane before the first articulated asset.
        instances = {name.split("::", 1)[0] for name, _ in model.multibody_template.body_bindings}
        source = next((r.handle.name for r in model.instances if r.handle.name in instances), None)
        if source is None:
            raise ValueError("coupling requires a compiled multibody asset")
        self.query = model.kinematics(source)
        m = self.query._model
        self.shapes = {}
        self.groups = []
        self.count = sum(len(x.rest) for x in meshes)
        faces = np.concatenate([x.surface for x in meshes])
        vertices = np.unique(faces)
        edges = sorted({tuple(sorted(e)) for f in faces for e in combinations(f, 2)})
        base = self.count
        selected = None if names is None else set(names)
        parent = m.body_parentid.host_view()
        dof = m.dof_bodyid.host_view()[self.layout.v_index]
        for shape in model.multibody_template.contact_shapes:
            if selected is not None and shape.name not in selected:
                continue
            g = shape.native_index
            if selected is None and not (m.geom_contype.host_view()[g] or m.geom_conaffinity.host_view()[g]):
                continue
            kind = GeomType(m.geom_type.host_view()[g])
            size = m.geom_size.host_view()[0, g]
            gap = clearance
            if kind == GeomType.BOX:
                points, lines, triangles = _box(size)
            elif kind == GeomType.MESH:
                points, lines, triangles = _convex_surface(m, g)
            elif kind == GeomType.CAPSULE:
                points = np.array([[0., 0., -size[1]], [0., 0., size[1]]])
                lines, triangles = [(0, 1)], []
                gap += size[0]
            elif kind == GeomType.SPHERE:
                points, lines, triangles = np.zeros((1, 3)), [], []
                gap += size[0]
            else:
                raise ValueError(f"select sphere, capsule, box or convex mesh coupling shapes; got {shape.name}: {kind}")
            body = int(m.geom_bodyid.host_view()[g])
            root = int(m.body_rootid.host_view()[body])
            ancestors = []
            while body:
                ancestors.append(body)
                body = int(parent[body])
            self.shapes[g] = shape, points, root, np.isin(dof, ancestors), float(gap-clearance)
            self.groups.append(("rigid_vertex", np.arange(base, base+len(points)), faces,
                                gap, friction, g, None))
            if triangles:
                self.groups.append(("soft_vertex", vertices, base+np.asarray(triangles),
                                    gap, friction, g, None))
            if lines:
                self.groups.append(("edge_edge", base+np.asarray(lines), edges, gap, friction, g, None))
            base += len(points)
        if not self.shapes or (selected is not None and selected != {s[0].name for s in self.shapes.values()}):
            raise ValueError("expected known, nonempty coupling shape names")

    def jacobian(self, geom, point):
        _, _, root, active, _ = self.shapes[geom]
        # Spatial columns are defined about the root subtree COM, not the link origin.
        r = point - self.com[root]
        jac = self.axes[:, 3:] + np.cross(self.axes[:, :3], r)
        jac[~active] = 0.
        return jac.T

    def predict(self, state, dt, load):
        self.mass, self.v = self.query._predict_motion(state, load, dt)
        bank = self.query._bank
        self.axes = bank.cdof.host_view()[0, self.layout.v_index].astype(float)
        self.com = bank.subtree_com.host_view()[0].astype(float)
        points, predicted = [], []
        for g, (_, local, root, active, _) in self.shapes.items():
            rotation = bank.geom_xmat.host_view()[0, g]
            center = bank.geom_xpos.host_view()[0, g]
            # All vertices of the hull share one spatial velocity. Form it
            # once about the same subtree COM used by the contact Jacobian.
            twist = self.axes[active].T @ self.v[active]
            xyz = local @ rotation.T + center
            speed = twist[3:] + np.cross(twist[:3], xyz - self.com[root])
            points.append(xyz)
            predicted.append(xyz + dt * speed)
        self.points = np.concatenate(points)
        end = np.concatenate(predicted)
        if self.to_mesh is not None:
            return self.points @ self.to_mesh.T, end @ self.to_mesh.T
        return self.points, end

    def solve(self, hits, state, inv, dt, iterations, world, project):
        """Partitioned velocity solve. One shared generalized velocity for all links."""
        from ..core.capabilities import SolverFailure

        # Only factor the contact response when there is a contact. Prediction
        # otherwise solves a single RHS instead of materializing an inverse.
        columns = self.layout.v_index
        mass_inv = np.linalg.solve(self.mass, np.eye(len(self.mass))[:, columns])[columns]
        constraints = []
        for sep, kind, indices, row, g in hits:
            ids = np.asarray(indices)
            soft = ids < self.count
            normal = row[4:7].astype(float)
            normal /= np.linalg.norm(normal)
            if kind == "soft_vertex":
                normal *= -1
            weights = np.abs(row[:4].astype(float))
            shape, _, _, _, radius = self.shapes[g]
            axis = normal if self.to_mesh is None else self.to_mesh.T @ normal
            point = weights[~soft] @ self.points[ids[~soft]-self.count] - axis * radius
            jac = self.jacobian(g, point)
            if self.to_mesh is not None:
                jac = self.to_mesh @ jac
                point = self.to_mesh @ point
            nodes, w = ids[soft], weights[soft]
            mobility = jac @ mass_inv @ jac.T + np.eye(3) * ((w*w) @ inv[nodes])
            # Bias only corrects penetration already present at the beginning of the interval.
            relative = jac @ self.v - w @ state.velocity[nodes]
            target = max(0., normal @ relative - sep / dt)
            constraints.append((shape, point, nodes, w, normal, jac, mobility, target,
                                float(row[8]), np.zeros(3)))
        v = state.velocity.astype(float)
        total = np.zeros_like(self.v)
        # Settle the normal load distribution first. Otherwise the first box
        # corner generates transient spin and spurious static friction on the
        # other three, a very slow mode in near-redundant contact patches.
        warmup = min(16, iterations // 4) if len(constraints) > 1 and any(c[8] for c in constraints) else 0
        remaining = project(constraints, mass_inv, inv, self.v, v, total, iterations, warmup)
        # A singular projected Jacobian may require the rank-revealing host
        # solve. Charge it only the unused part of the joint refinement budget.
        if remaining:
            from ._elastic_friction import friction_patch

            change = friction_patch(constraints, mass_inv, inv, self.v, v, remaining)
            if change is not None:
                for d, (_, _, nodes, w, _, jac, _, _, _, impulse) in zip(change, constraints, strict=True):
                    impulse += d
                    generalized = jac.T @ d
                    total += generalized
                    self.v += mass_inv @ generalized
                    v[nodes] -= (inv[nodes] * w)[:, None] * d
        records = self._checked_contacts(constraints, v, world)
        state.position += dt * (v - state.velocity)
        state.velocity[:] = v
        if not all(np.isfinite(x).all() for x in (state.position, state.velocity, total)):
            raise SolverFailure("non-finite rigid mesh result")
        return total / dt, tuple(records)

    def _checked_contacts(self, constraints, v, world):
        from ..core.capabilities import SolverFailure

        records = []
        for shape, point, nodes, w, n, jac, mobility, target, mu, impulse in constraints:
            relative = jac @ self.v - w @ v[nodes]
            speed = n @ relative - target
            normal = float(n @ impulse)
            if normal < -1.e-10 or np.linalg.norm(impulse - normal*n) > mu * max(0., normal) + 1.e-9:
                raise SolverFailure(f"invalid friction cone at {shape.name}")
            if speed < -2.e-5 or (normal > 1.e-8 and speed > 2.e-5):
                raise SolverFailure(f"rigid mesh response did not converge at {shape.name}: {speed} m/s")
            if mu and normal > 1.e-8:
                tangent = impulse - n * normal
                scale = np.trace(mobility)
                trial = tangent - (relative - n * (relative @ n)) / scale
                projected = trial * min(1., mu * normal / max(1.e-30, np.linalg.norm(trial)))
                if scale * np.linalg.norm(projected-tangent) > 2.e-5:
                    raise SolverFailure(f"rigid mesh friction did not converge at {shape.name}: {scale*np.linalg.norm(projected-tangent)} m/s")
            records.append(RigidMeshContact(world, shape.name, shape.source_body_name, tuple(point),
                                            tuple(n), tuple(map(int, nodes)), tuple(w), normal,
                                            tuple(impulse - n*normal), tuple(jac.T @ impulse)))
        return records
