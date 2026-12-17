"""Coordinate a joint-frame actuation attempt, including independent drive buffers.

The pending _ActuationStep owns the candidate samples and projected loads.
Only the synchronous frame publisher may consume it as part of a physical step.
"""

from dataclasses import replace

from ..actuation.system import _ActuationStep
from ..core.validation import finite_real
from ._buffers import State, StateSnapshot, _locked_states
from ._model import _integer, _vector


def stage_held_actuation(control, source):
    """Expose a projection of accepted samples before any new drive calculation."""
    with control._lock:
        if control._prepared is not None:
            raise ValueError("pending actuator loads")
        trial = _ActuationStep(control._model.actuation, source, control.freeze(), all_worlds=True)
        control._prepared = None, trial
        return trial


def clear_actuation(control):
    """Cancel this actuator attempt without changing commands or accepted history."""
    with control._lock:
        if control._prepared is not None:
            out, _ = control._prepared
            if out is not None:
                out._trial = None
            control._prepared = None


def _checked_motion(control, motion):
    if isinstance(motion, StateSnapshot):
        if motion.model_id != control.model_id or motion.world_keys != control._model.world_keys:
            raise ValueError("expected a full mechanical snapshot from the same model")
        if motion._origin is None or motion.actuation is None:
            raise ValueError("use state.snapshot() to predict motion from an accepted frame")
        # Freeze this call's prediction. The caller may edit the same snapshot
        # again before the next substep, including for a site transmission.
        motion = replace(
            motion,
            joint_q=_vector(motion.joint_q, control._model.nq, "joint_q"),
            joint_qd=_vector(motion.joint_qd, control._model.nv, "joint_qd"),
        )
    elif not isinstance(motion, State) or motion._model is not control._model:
        raise ValueError("expected a mechanical state from the same model")
    return motion


def step_independent(control, members, motion, state_in, state_out, dt, worlds, *, motion_at=None):
    for buffer in (state_in, state_out):
        buffer._check(members, control._model)
    motion = _checked_motion(control, motion)
    if motion_at is not None and not callable(motion_at):
        raise TypeError("motion_at must return a motion snapshot for a step fraction")
    step_actuators(
        control,
        members,
        motion,
        None,
        dt,
        worlds,
        buffers=(state_in, state_out),
        motion_at=motion_at,
    )


def _check_source(trial, source):
    if isinstance(trial.source, StateSnapshot) or isinstance(source, StateSnapshot):
        base, current = trial.frame, getattr(source, "_frame", source)
        if base is current:
            return
        # A first rejected solve can stamp an initially pristine input
        # without advancing it. The original prediction remains replayable.
        initial = not base.stamps and all(
            s.generation == s.epoch == s.tick == 0 for s in current.stamps
        )
        if not (
            (tuple(base.stamps) == tuple(current.stamps) or initial)
            and base.time == current.time
            and base.actuation == current.actuation
        ):
            raise ValueError("actuator.step requires a prediction of the same input frame")
    else:
        trial.check(source)


def step_actuators(control, members, a, out, dt, worlds, *, buffers=None, motion_at=None):
    if buffers is None:
        if not isinstance(a, State) or not isinstance(out, State):
            raise TypeError("expected input and output State")
        if a is out or a._model is not control._model or out._model is not control._model:
            raise ValueError("actuator.step requires distinct buffers from the same model")
    dt = finite_real(dt, "dt")
    if dt <= 0:
        raise ValueError("positive actuation dt required")
    if worlds is not None:
        worlds = {_integer(key, "world key") for key in worlds}
        for key in worlds:
            control._model.world_slot(key)
    states = tuple(s for s in (a, out) if isinstance(s, State))
    with _locked_states(*states), control._lock:
        if any(s._lease for s in states) or (isinstance(a, State) and a._trial is not None):
            raise RuntimeError("actuator.step requires available buffers and an accepted input")
        plan = control._model.actuation
        packet = control.freeze()
        source = a
        if isinstance(a, StateSnapshot):
            q, qd = a._origin
            source = replace(a, joint_q=q, joint_qd=qd)
        if control._prepared is None:
            target, trial = out, _ActuationStep(plan, source, packet)
        else:
            target, trial = control._prepared
            if target is not None and out is not None and target is not out:
                raise ValueError("actuator.step requires the same output buffer")
            _check_source(trial, source)
            if target is None:
                target = out
        if out is not None and out._trial is not None and out._trial is not trial:
            raise RuntimeError("another control is preparing this output")
        previous = None
        if buffers is not None:
            read, write = buffers
            indices = tuple(plan.index(member) for member in members)
            initial = read._samples
            if initial is None:
                initial = tuple(plan.initial[i] for i in indices)
            previous = dict(zip(indices, initial, strict=True))

        def checked_sample(fraction):
            sample = _checked_motion(control, motion_at(fraction))
            _check_source(trial, sample)
            return sample

        if trial.add(
            members,
            worlds,
            packet,
            dt,
            previous=previous,
            mechanical_state=a,
            motion_at=checked_sample if motion_at is not None else None,
        ):
            control._prepared = (target, trial)
            if target is not None:
                target._trial = trial
            if buffers is not None:
                if read._samples is None:
                    read._model, read._samples = control._model, initial
                write._samples = tuple(
                    trial.samples[i]
                    if worlds is None or plan.actuators[i].world in worlds
                    else previous[i]
                    for i in indices
                )
                write._model = control._model


def consume_actuation(control, a, out, *, worlds=None, consume=True):
    """Capture edited loads. A read-only mechanical trial leaves them pending."""
    if a._trial is not None:
        raise RuntimeError("cannot advance a pending actuator frame as input")
    if control._prepared is None:
        if out._trial is not None:
            raise ValueError("use the same control as actuator.step")
        if not control._model.actuators:
            return control.freeze(), a.actuation
        return _ActuationStep(control._model.actuation, a, control.freeze()).packet(worlds)
    target, trial = control._prepared
    if target is None and out._trial is not None:
        raise ValueError("use the same control as actuator.step")
    if target is not None and (target is not out or out._trial is not trial):
        raise ValueError("solver.step requires the same output buffer as actuator.step")
    _check_source(trial, a)
    if control.freeze() is not trial.held:
        raise ValueError("control changed after actuator.step; call control.clear_actuation()")
    packet, candidate = trial.packet(worlds)
    if consume:
        control.clear_actuation()
    return packet, candidate
