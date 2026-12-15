"""Compatibility exports for the implicit actuator controller."""

from ..actuation.controllers.bounded_pd import BoundedPDResult, solve_bounded_pd

__all__ = ["BoundedPDResult", "solve_bounded_pd"]
