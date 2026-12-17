"""Particle data frozen at scene finalization, in the scene's world axes."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from ..constraints.distance import DistanceConstraints
from ..core.model import ParticleModel
from ..core.validation import finite_real

MPM_MATERIAL_DEFAULTS = {
    "young_modulus": 1.0e15, "poisson_ratio": 0.3, "damping": 0.0,
    "hardening": 0.0, "friction": 0.5, "yield_pressure": 1.0e15,
    "tensile_yield_ratio": 0.0, "yield_stress": 0.0, "hardening_rate": 1.0,
    "softening_rate": 1.0, "dilatancy": 0.0, "viscosity": 0.0,
}


def mpm_material_parameters(material):
    """Freeze only material parameters. Initial state and solver options have other owners."""
    if material is None:
        return ()
    if not isinstance(material, Mapping):
        raise TypeError("mpm_material must be a mapping")
    if not material.keys() <= MPM_MATERIAL_DEFAULTS.keys():
        raise ValueError("unknown MPM material parameter")
    result = []
    for name, raw in sorted(material.items()):
        value = finite_real(raw, name)
        with np.errstate(over="ignore", under="ignore"):
            number = np.float32(value)
        if not np.isfinite(number) or (number == 0 and value != 0):
            raise ValueError(f"MPM parameter {name} is outside FP32 range")
        result.append((name, float(number)))
    return tuple(result)


@dataclass(frozen=True, eq=False, slots=True)
class ParticleHandle:
    """Builder-issued particle address, in state and force array order."""

    index: int
    world: int


@dataclass(frozen=True)
class ParticleLayout:
    model: ParticleModel
    position: np.ndarray
    velocity: np.ndarray
    constraints: DistanceConstraints
    world_indices: tuple
    world_gravity: tuple
    ground_heights: tuple
    radii: np.ndarray
    contact_materials: tuple

    @classmethod
    def compile(cls, particles, edges, gravity, world_gravity, ground_heights, materials, mpm_parameters=(), meshes=(), spheres=()):
        positions, velocities, weights, radii = zip(*particles.values())
        indices = {key: [] for key in world_gravity}
        for handle in particles:
            indices[handle.world].append(handle.index)
        # Reject overflow and positive parameters that would become zero
        # (a fixed particle, zero rest length, or a hard constraint).
        def fp32(values):
            source = np.asarray(values, dtype=np.float64)
            with np.errstate(over="ignore", under="ignore"):
                result = source.astype(np.float32)
            if not np.all(np.isfinite(result)) or np.any((source != 0) & (result == 0)):
                raise ValueError("particle declaration is outside FP32 range")
            return result

        constraints = DistanceConstraints(
            np.asarray([(a, b) for a, b, _, _ in edges], dtype=np.int64).reshape(-1, 2),
            fp32([rest for _, _, rest, _ in edges]),
            fp32([compliance for _, _, _, compliance in edges]),
        )
        if meshes and mpm_parameters:
            raise ValueError("mesh and MPM material declarations cannot be combined")
        layout_type, extensions = cls, {}
        if meshes:
            layout_type = ElasticParticleLayout
            extensions = dict(meshes=tuple(meshes), rigid_spheres=tuple(spheres))
        elif mpm_parameters:
            layout_type = MPMParticleLayout
            extensions = dict(mpm_parameters=tuple(mpm_parameters))
        return layout_type(
            ParticleModel(fp32(weights), fp32(gravity)), fp32(positions), fp32(velocities),
            constraints, tuple(tuple(ids) for ids in indices.values()),
            tuple(tuple(fp32(g)) for g in world_gravity.values()),
            tuple(ground_heights.get(key) for key in world_gravity),
            fp32(radii), tuple(tuple(fp32(materials.get(key, (0, 0)))) for key in world_gravity),
            **extensions,
        )


@dataclass(frozen=True)
class ElasticParticleLayout(ParticleLayout):
    meshes: tuple
    rigid_spheres: tuple

    def sphere_index(self, name, *, world=None):
        """Global position, velocity and force row for a frictionless rigid sphere."""
        rows = [s.index for s in self.rigid_spheres if s.name == name and (world is None or s.world == world)]
        if len(rows) != 1:
            raise KeyError(f"unknown or ambiguous rigid sphere {name!r}")
        return rows[0]


@dataclass(frozen=True)
class MPMParticleLayout(ParticleLayout):
    """Explicit per-particle constitutive data participates in the scene fingerprint."""

    mpm_parameters: tuple
