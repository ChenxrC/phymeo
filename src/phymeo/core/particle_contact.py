"""Owned end-of-step contact data for the public particle solver."""

from dataclasses import dataclass

from .result import StepResult
from .state import ParticleState


@dataclass(frozen=True)
class ParticleContact:
    world: int
    particle_a: int
    particle_b: int | None  # None denotes the world's fixed floor.
    normal: tuple[float, float, float]  # World axes, from B toward A.
    separation: float  # Signed endpoint gap in metres.
    normal_impulse: float  # N s, magnitude on A.
    tangent_impulse: tuple[float, float, float]  # N s, world vector on A.


@dataclass(frozen=True)
class ParticleStepResult(StepResult[ParticleState]):
    contacts: tuple[ParticleContact, ...] = ()
    mesh_contacts: tuple["MeshContact", ...] = ()


@dataclass(frozen=True)
class MeshContact:
    """Contact impulse on two surface features, in model particle order.

    Endpoint i receives weights[i] * (normal_impulse * normal + tangent_impulse) in N s. For a
    sphere the first row is its COM and has weight one.
    """

    world: int
    kind: str
    nodes: tuple[int, ...]
    weights: tuple[float, ...]
    normal: tuple[float, float, float]
    separation: float
    normal_impulse: float
    tangent_impulse: tuple[float, float, float] = (0., 0., 0.)
