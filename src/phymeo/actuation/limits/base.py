"""Stateless actuator-side effort limits, applied in declaration order."""

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Limit(ABC):
    @abstractmethod
    def apply(self, effort: float, position: float, velocity: float) -> float:
        """Limit the signed physical effort before transmission."""
