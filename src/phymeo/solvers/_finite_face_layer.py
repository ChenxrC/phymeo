"""Finite convex-facet compliant foundations on triangular cloth material.

This is an explicitly selected pressure-distribution model, not a replacement
for the nearest-support point/edge law. A pair's existing stiffness [N/m]
divided by its frozen reference triangle area defines pressure stiffness
[Pa/m]. This density is integrated over the current projected facet coverage,
with local gap, damping and friction at each point. Partial coverage is never
rescaled to a whole-pair spring, nor is current stretch normalized away. A
triangle viewed edge-on has zero projected area. Facet edges have zero area;
no rounded edge coating is invented. Use the nearest-support model for that.

Clipping and geometry run on HOST. The existing batched normal/friction law
still selects HOST or TyxNormalLayer, and the existing geometry transaction,
hard-core witness and swept material-clearance checks remain authoritative.
"""

from math import fsum, sqrt

import numpy as np

from ..constraints.collision_shapes import CollisionMotion
from ..core.capabilities import SolverFailure
from ..dynamics.rotation import quaternion_matrix
from ..geometry._convex_hull import HullShape
from ..geometry._tetrahedral_surface import _clip
from ..geometry.collision_witness import ConvexContactPoint
from .collision_loads import CollisionLoadSystem, _LoadPatch


# Positive tensor Gauss integration in a triangle's Duffy chart. Degree four
# polynomials are exact (including affine compression * affine damping * a
# nodal shape function). Positive weights preserve nonnegative normal forces.
_GAUSS = tuple(
    zip(
        ((1 - sqrt(3 / 5)) / 2, 0.5, (1 + sqrt(3 / 5)) / 2),
        (5 / 18, 4 / 9, 5 / 18),
        strict=True,
    )
)


def _material_quadrature(polygon):
    """Yield barycentric sites and fractions of the *unclipped* material face.

    A boundary-anchored fan avoids changing an interior quadrature anchor when
    clipping adds a vanishing edge. No minimum-area cutoff or renormalization
    is used: loads tend continuously to zero as the footprint leaves a face.
    """
    if len(polygon) < 3:
        return
    a = polygon[0]
    for b, c in zip(polygon[1:-1], polygon[2:], strict=True):
        u, v = b[1:] - a[1:], c[1:] - a[1:]
        determinant = abs(float(u[0] * v[1] - u[1] * v[0]))
        if not determinant:
            continue
        for r, wr in _GAUSS:
            for s, ws in _GAUSS:
                yield (1 - r) * a + r * ((1 - s) * b + s * c), (
                    2 * determinant * r * wr * ws
                )


class _Facet:
    def __init__(self, hull, face):
        self.ids = face.ids
        self.vertices = np.array([hull.points[i] for i in face.ids], dtype=float)
        n = np.asarray(face.normal, dtype=float)
        self.normal = n / np.linalg.norm(n)
        edges = np.roll(self.vertices, -1, axis=0) - self.vertices
        self.inward = np.cross(self.normal, edges)

    def weights(self, point):
        """Rigid material coordinates; these never choose the loaded cloth node."""
        a = self.vertices[0]
        for i in range(1, len(self.ids) - 1):
            edge = self.vertices[[i, i + 1]] - a
            gram = edge @ edge.T
            if np.linalg.det(gram) <= 0:
                continue
            uv = np.linalg.solve(gram, edge @ (point - a))
            weights = np.array([1 - uv.sum(), *uv])
            # Only roundoff in an already clipped material point is tolerated.
            if weights.min() >= -64 * np.finfo(float).eps:
                weights = np.maximum(weights, 0)
                weights /= weights.sum()
                return tuple(
                    (self.ids[j], float(w))
                    for j, w in zip((0, i, i + 1), weights, strict=True)
                    if w
                )
        raise SolverFailure("finite face pressure material chart unresolved")


class FiniteFaceLoadSystem(CollisionLoadSystem):
    """Keep the existing load sampler and override only selected integration domains."""

    def __init__(self, *args, pressure_pairs, **kwargs):
        super().__init__(*args, **kwargs)
        self.pressure_pairs = dict(pressure_pairs)
        self.facets = {}
        for _, key in self.pressure_pairs:
            if key not in self.facets:
                shape, binding = self._shapes[key], self.bindings[key]
                hull = HullShape(shape, CollisionMotion(np.array(binding.vertices)))
                self.facets[key] = tuple(_Facet(hull, face) for face in hull.faces)

    def _load_patches(self, pair, law, state):
        address = pair.first, pair.second
        if address not in self.pressure_pairs:
            yield from super()._load_patches(pair, law, state)
            return
        radius, reference_area = self.pressure_pairs[address]
        if pair.witness.gap_m <= radius:
            raise SolverFailure("finite face pressure intersects cloth material thickness")
        cloth_binding, rigid_binding = self.bindings[pair.first], self.bindings[pair.second]
        nodes = state.particles.position[list(cloth_binding.rows)]
        area_vector = np.cross(nodes[1] - nodes[0], nodes[2] - nodes[0]) / 2
        if not np.linalg.norm(area_vector):
            raise SolverFailure("finite face pressure needs a nondegenerate material triangle")
        owner = rigid_binding.row
        rotation = quaternion_matrix(state.rigid.orientation[[owner]])[0]
        origin = state.rigid.position[owner]
        local = (nodes - origin) @ rotation
        node_ids = self._shapes[pair.first].vertex_ids
        for face in self.facets[pair.second]:
            outward = rotation @ face.normal
            measure = abs(float(area_vector @ outward)) / reference_area
            if not measure:
                continue
            heights = (local - face.vertices[0]) @ face.normal
            if heights.max() <= 0 or heights.min() >= law.width_m:
                continue
            polygon = list(np.eye(3))
            # Reuse closed barycentric half-space clipping. Normal-gap clipping
            # also integrates triangles that only partly enter the layer.
            planes = [heights, law.width_m - heights]
            planes.extend(
                (local - vertex) @ inward
                for vertex, inward in zip(face.vertices, face.inward, strict=True)
            )
            for plane in planes:
                polygon = _clip(polygon, plane)
                if not polygon:
                    break
            points, fractions, gaps = [], [], []
            for weights, fraction in _material_quadrature(polygon):
                gap = float(weights @ heights)
                local_point = weights @ local - gap * face.normal
                cloth_point = weights @ nodes
                points.append(
                    ConvexContactPoint(
                        tuple(cloth_point),
                        tuple(cloth_point - gap * outward),
                        tuple((i, float(w)) for i, w in zip(node_ids, weights, strict=True) if w),
                        face.weights(local_point),
                    )
                )
                fractions.append(float(fraction * measure))
                gaps.append(gap)
            if points:
                potential = (
                    law.stiffness_n_per_m
                    * fsum(
                        fraction * (law.width_m - gap) ** 2
                        for fraction, gap in zip(fractions, gaps, strict=True)
                    )
                    / 2
                )
                yield _LoadPatch(
                    tuple(-outward),
                    tuple(points),
                    tuple(fractions),
                    tuple(gaps),
                    potential,
                    common_point=True,
                )
