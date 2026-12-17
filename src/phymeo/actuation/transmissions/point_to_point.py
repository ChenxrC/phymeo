"""Massless straight segments between registered sites."""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from ...core.validation import finite_real
from ..models.descriptor import TranslationalPort
from ..state import LineSample

if TYPE_CHECKING:
    from ...sim import Site


class SiteTransmission:
    """A scalar linear port, independent of a joint drive channel."""

    __slots__ = ()
    sign = 1
    port_type = TranslationalPort
    joint_kind = None

    def _check(self):
        from ...sim._sites import Site

        if len(self.sites) < 2 or any(type(s) is not Site for s in self.sites):
            raise TypeError("a path requires at least two registered sites")
        if len({s.world for s in self.sites}) != 1:
            raise ValueError("a path cannot cross worlds")
        if any(a is b for a, b in zip(self.sites, self.sites[1:])):
            raise ValueError("a segment cannot repeat the same site")
        zero = finite_real(self.zero_length, "zero length")
        if zero < 0:
            raise ValueError("zero_length must be nonnegative")
        object.__setattr__(self, "zero_length", zero)

    def bind(self, joint=None):
        if joint is not None:
            raise ValueError("site transmission already specifies its endpoints; omit joint")
        return self

    def validate(self, bindings):
        if any(s not in bindings for s in self.sites):
            raise ValueError("site not registered with this model")
        owners = {bindings[s].owner for s in self.sites}
        if len(owners) < 2:
            raise ValueError("path needs relative motion between distinct physical owners")

    def sample(self, frame, name):
        points = tuple(frame.point(s) for s in self.sites)
        offsets = np.diff([p.position for p in points], axis=0)
        lengths = np.linalg.norm(offsets, axis=1)
        for i, length in enumerate(lengths):
            if not np.isfinite(length) or length <= 1e-8:
                a, b = self.sites[i:i + 2]
                raise ValueError(
                    f"{name} in world {a.world}: degenerate segment {a.name} to {b.name}, length={length} m"
                )
        directions = offsets / lengths[:, None]
        # Each guide receives both adjacent segment forces. The same gradient
        # projects velocity and scatters force, preserving instantaneous power.
        gradient = np.zeros((len(points), 3))
        gradient[:-1] -= directions
        gradient[1:] += directions
        gradient *= self.sign
        length = finite_real(lengths.sum(), "path length")
        velocity = finite_real(sum(g @ p.velocity for p, g in zip(points, gradient, strict=True)), "path speed")
        return _Motion(self.sign * (length - self.zero_length), velocity, points, gradient,
                       length, directions, self.sign < 0)


@dataclass(frozen=True, slots=True)
class PointToPoint(SiteTransmission):
    """Positive axial effort pushes the two sites apart. Position is length minus zero_length."""

    start: "Site"
    end: "Site"
    zero_length: float = 0.0

    def __post_init__(self):
        self._check()

    @property
    def sites(self):
        return self.start, self.end


@dataclass(frozen=True, slots=True)
class Tendon(SiteTransmission):
    """Frictionless polyline. Positive displacement shortens it; positive tension pulls."""

    sites: tuple["Site", ...]
    zero_length: float = 0.0
    sign = -1

    def __post_init__(self):
        object.__setattr__(self, "sites", tuple(self.sites))
        self._check()


@dataclass(slots=True)
class _Motion:
    position: float
    velocity: float
    points: tuple
    gradient: np.ndarray
    length: float
    directions: np.ndarray
    tension_only: bool

    def project(self, sample, loads):
        effort = max(0.0, sample.effort) if self.tension_only else sample.effort
        forces = self.gradient * effort
        if not np.isfinite(forces).all():
            raise ValueError("non-finite site force")
        for point, force in zip(self.points, forces, strict=True):
            point.scatter(loads, force)
        line = LineSample(
            self.length,
            tuple(tuple(p.position) for p in self.points),
            tuple(map(tuple, self.directions)),
            tuple(map(tuple, forces)),
        )
        return replace(sample, effort=effort, line=line)
