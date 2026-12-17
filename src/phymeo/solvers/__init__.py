"""Solvers share data contracts while keeping their numerical methods explicit."""

__all__ = [
    "SOLVER_REGISTRY", "SolverArticulation", "SolverHostWorlds", "SolverImplicitMPM",
    "SolverCoupled", "SolverExternal",
    "SolverMuJoCo", "SolverOptions", "SolverPhyCore", "SolverXPBD", "SolverVBD", "create_solver",
]


def __getattr__(name):
    """Expose scene bindings without replacing this legacy solver package."""
    if name in __all__:
        from importlib import import_module

        value = getattr(import_module("..sim.solvers", __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
