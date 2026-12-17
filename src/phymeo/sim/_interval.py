"""Communication boundaries for model-bound synchronous solvers."""

import math

from ..core.validation import finite_real


def duration(dt, default):
    if dt is None:
        if default is None:
            raise ValueError("set a mechanical timestep or pass dt to step()")
        dt = default
    dt = finite_real(dt, "dt")
    if dt <= 0:
        raise ValueError("positive dt required")
    return dt


def interval_steps(solver, dt):
    """Check each participant's grid before any solver can advance."""
    h = getattr(solver, "timestep", None)
    if h is None:
        return 1
    h = duration(h, None)
    if dt == h:
        return 1
    caps = getattr(solver, "capabilities", None)
    variable = getattr(caps, "variable_dt", False)
    ratio = dt / h
    if not math.isfinite(ratio):
        raise ValueError("communication dt exceeds the solver clock range")
    count = round(ratio)
    if count < 1 or not math.isclose(ratio, count, abs_tol=1e-12, rel_tol=1e-14):
        if not variable:
            raise ValueError("communication dt must be a multiple of the solver timestep")
        count = max(1, math.ceil(ratio))
    if count > 1 and not getattr(caps, "substepping", False):
        raise ValueError("solver does not support substepping over this interval")
    return count


def advance_interval(solver, state_in, state_out, control, *, dt, **options):
    """Let the bound solver own its substeps and issue exactly one receipt."""
    step = solver.step
    if dt != getattr(solver, "timestep", dt):
        step = getattr(solver, "step_interval", step)
    return step(state_in, state_out, control, dt=dt, **options)
