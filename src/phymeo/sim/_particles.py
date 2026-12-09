"""Particle data frozen at scene finalization, in the scene's world axes."""

from dataclasses import dataclass

import numpy as np

from ..constraints.distance import DistanceConstraints
from ..core.model import ParticleModel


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
    def compile(cls, particles, edges, gravity, world_gravity, ground_heights, materials):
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
        return cls(
            ParticleModel(fp32(weights), fp32(gravity)), fp32(positions), fp32(velocities),
            constraints, tuple(tuple(ids) for ids in indices.values()),
            tuple(tuple(fp32(g)) for g in world_gravity.values()),
            tuple(ground_heights.get(key) for key in world_gravity),
            fp32(radii), tuple(tuple(fp32(materials.get(key, (0, 0)))) for key in world_gravity),
        )
