"""Prepared scalar PD from live native state and persistent target commands."""

from numbers import Real

import numpy as np
import tyx as tx


@tx.kernel(gradient="unsupported")
def apply_pd(
    q: tx.ndarray(tx.f32, 2),
    v: tx.ndarray(tx.f32, 2),
    target: tx.ndarray(tx.f32, 2),
    target_velocity: tx.ndarray(tx.f32, 2),
    indices: tx.ndarray(tx.i32, 2),
    parameters: tx.ndarray(tx.f32, 2),
    ctrl: tx.ndarray(tx.f32, 2),
    flags: tx.Array[tx.i32],
):
    for i in tx.range(q.shape[0] * indices.shape[0]):
        world = i // indices.shape[0]
        row = i % indices.shape[0]
        command = indices[row, 2]
        error_q = target[world, command] - q[world, indices[row, 0]]
        speed = target_velocity[world, command]
        speed_limit = parameters[row, 3]
        if speed_limit >= 0.0 and tx.isfinite(speed):
            speed = tx.max(-speed_limit, tx.min(speed_limit, speed))
        error_v = speed - v[world, indices[row, 1]]
        value = parameters[row, 0] * error_q + parameters[row, 1] * error_v
        if tx.isfinite(value):
            limit = parameters[row, 2]
            if limit > 0.0:
                value = tx.max(-limit, tx.min(limit, value))
            ctrl[world, indices[row, 3]] = value
        else:
            tx.atomic_or(flags[0], 2097152)


class PreparedSubstepPD:
    """Retain the same q, velocity, targets and actuator arrays as native stepping."""

    def __init__(self, compilation, banks, controls, config, device, flags, mode):
        if not isinstance(config, dict) or not config:
            raise ValueError("substep_pd requires a nonempty mapping of scoped scalar joint names")
        if controls is None:
            raise ValueError("substep_pd requires managed scalar controls")
        positions = {name: i for i, name in enumerate(compilation.joint_names)}
        sources = {name: i for i, name in enumerate(controls.names)}
        actuators = dict(zip(controls.drive_names, controls.native_actuators, strict=True))
        managed_indices = getattr(compilation, "managed_indices", None)
        if managed_indices is None:
            _, q_start, v_start = compilation.scalar_offsets
        indices, parameters = [], []
        for name, spec in config.items():
            if name not in positions or name not in sources or name not in actuators:
                raise ValueError(f"{name}: substep_pd requires an independent scalar joint")
            joint = positions[name]
            drive = compilation.joints[joint]
            if drive.kp or drive.kd:
                raise ValueError(f"{name}: substep_pd requires zero native stiffness and damping")
            if not isinstance(spec, dict) or set(spec) != {"kp", "kd", "effort_limit"}:
                raise ValueError(f"{name}: substep_pd requires kp, kd and effort_limit")
            values = [spec[key] for key in ("kp", "kd", "effort_limit")]
            if any(isinstance(value, bool) or not isinstance(value, Real)
                   or not 0 <= value <= float(np.finfo(np.float32).max) for value in values):
                raise ValueError(f"{name}: substep_pd parameters must be nonnegative finite float32")
            if managed_indices is None:
                q, dof = q_start + joint, v_start + joint
            else:
                _, q, dof = managed_indices[joint]
            indices.append((q, dof, sources[name], actuators[name]))
            parameters.append([*values, drive.velocity_limit if drive.velocity_limit is not None else -1.])
        self.names = frozenset(config)
        self.mode, self.flags = mode, flags
        self.indices = tx.Array(np.asarray(indices, np.int32), device=device)
        self.parameters = tx.Array(np.asarray(parameters, np.float32), device=device)
        self.inputs = tuple(
            (bank.qpos, bank.qvel, target["target_position"], target["target_velocity"])
            for bank, target in zip(banks, controls.banks, strict=True)
        )
        self.outputs = tuple(bank.ctrl for bank in banks)
        self.scratch = None

    def prepare(self, stream):
        self.scratch = tx.empty_like(self.outputs[0])
        self._launch(0, self.scratch, stream)
        if stream is not None:
            stream.synchronize()
        self.scratch = None

    def _launch(self, index, destination, stream):
        apply_pd(
            *self.inputs[index], self.indices, self.parameters, destination, self.flags,
            mode=self.mode, stream=stream,
        )

    def apply(self, index, stream):
        self._launch(index, self.outputs[index], stream)
