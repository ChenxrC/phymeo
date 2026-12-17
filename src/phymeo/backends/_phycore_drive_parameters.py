"""Cold shared-model scalar drive edits, preserving native array/Graph owners."""

from dataclasses import replace
from numbers import Real

import numpy as np

from .._joint_constraints import tree_constraints
from ..actuation.backends.mjcf import JOINT_TRANSMISSIONS
from ..builders.scalar_phycore import ScalarCompilation
from ..builders.stage_joint_phycore import (
    StageJointCompilation,
    _reference_actuator_acceleration,
    tree_reference,
)

_MODES = frozenset({'none', 'position', 'velocity', 'position_velocity', 'effort'})
_LIMITS = frozenset({'lower_limit', 'upper_limit'})


def parameters(runtime):
    control = runtime._controls_binding
    if control is None:
        return {}
    current = runtime._autonomous_drive_parameters
    if current is not None:
        return {name: values.copy() for name, values in current.items()}
    compilation = runtime._compilation
    return {
        name: dict(kp=row.kp, kd=row.kd, effort_limit=row.effort_limit,
                   armature=row.armature, frictionloss=row.frictionloss, passive_damping=row.damping, mode=None,
                   lower_limit=row.lower_limit, upper_limit=row.upper_limit)
        for name, row in zip(compilation.joint_names, compilation.joints, strict=True)
    }


def _active_gains(row):
    mode = row['mode']
    if mode in {'none', 'effort'}:
        return 0., 0.
    if mode == 'velocity':
        return 0., row['kd']
    return row['kp'], row['kd']


def joint_properties(compilation, current, name, joint, dof):
    """Resolve passive parameters from the same compiled binding on CPU and CUDA."""
    if isinstance(compilation, ScalarCompilation):
        joint_offset, _, dof_offset = compilation.scalar_offsets
        index = joint - joint_offset
        names = compilation.joint_names
        if not 0 <= index < len(names) or name != names[index] or dof != index + dof_offset:
            raise ValueError("unknown autonomous scalar joint binding")
        kind = compilation.model.joint_types[index]
    else:
        index = next((i for i, (bound_joint, _, bound_dof) in
                      enumerate(getattr(compilation, "managed_indices", ()))
                      if bound_joint == joint and bound_dof == dof and compilation.joint_names[i] == name), None)
        if index is None:
            raise ValueError("unknown autonomous scalar joint binding")
        _, native_kind, _, _, limits, *_ = compilation.native_joints[joint]
        kind = "prismatic" if native_kind == "slide" else "continuous" if limits is None else "revolute"
    row = compilation.joints[index]
    armature = row.armature if current is None else current[name]['armature']
    friction = row.frictionloss if current is None else current[name]['frictionloss']
    damping = row.damping if current is None else current[name]['passive_damping']
    return kind, friction, armature, damping


def supports_armature_edits(compilation):
    # Tendon armature in a joint tree can also contribute off-diagonal terms.
    return isinstance(compilation, ScalarCompilation) or (
        isinstance(compilation, StageJointCompilation) and bool(compilation.managed_indices)
        and not compilation.tendons
    )


def _tree_passive_values(compilation, effective, key):
    slot = 5 if key == "armature" else 6
    values = []
    for row in compilation.native_joints:
        width = 6 if row[1] == "free" else 3 if row[1] == "ball" else 1
        values.extend(row[slot] or (0.,) * width)
    for name, (_, _, dof) in zip(compilation.joint_names, compilation.managed_indices, strict=True):
        values[dof] = effective[name][key]
    return values


def _tree_armature_edits(runtime, compilation, effective):
    model = runtime._model
    native = list(compilation.native_joints)
    arms = _tree_passive_values(compilation, effective, "armature")
    for joint, _, dof in compilation.managed_indices:
        row = native[joint]
        native[joint] = (*row[:5], (arms[dof],), *row[6:])
    candidate = replace(compilation, native_joints=tuple(native))
    inverse, (dof_weights, body_weights), trace, *_ = tree_reference(candidate)
    acceleration = [float(np.linalg.norm(inverse[:, dof])) for _, _, dof in candidate.managed_indices]
    acceleration.extend(_reference_actuator_acceleration(candidate, inverse))
    mean = np.float32(trace / model.nv)
    if not np.isfinite(mean * np.float32(model.nv)) or mean <= 0.:
        raise ValueError("armature update requires a finite FP32 solver inertia scale")
    # Coupled inertia can change references on unedited axes too. Keep the
    # entire joint table in the same rollback journal as the inverse weights.
    refs = []
    dof = 0
    for row, spec in zip(native, tree_constraints(native), strict=True):
        refs.append(spec.reference(dof_weights[dof]))
        dof += {"free": 6, "ball": 3}.get(row[1], 1)
    return _model_journal(runtime, (
        (model.jnt_solref, 0, refs),
        (model.dof_armature, 0, arms), (model.dof_invweight0, 0, dof_weights),
        (model.body_invweight0, 2, body_weights), (model.stat.meaninertia, 0, [mean]),
        (model.actuator_acc0, 0, acceleration),
    ))


def _armature_edits(runtime, effective, *, compilation=None):
    """Prepare a model-only journal for scalar and derived inertia slices."""
    model = runtime._model
    compilation = runtime._compilation if compilation is None else compilation
    if isinstance(compilation, StageJointCompilation):
        return _tree_armature_edits(runtime, compilation, effective)
    armatures = [effective[name]["armature"] for name in compilation.joint_names]
    tendon_edits = ()
    tendon_acc = {}
    if compilation.tendons:
        mean, body_weights, dof_weights, actuator_acc, tendons = compilation.model.reference(
            armatures, tendons=compilation.tendons, sites=compilation.sites,
            joint_names=compilation.joint_names,
            geometries=compilation.geom_rows,
        )
        tendon_edits = ((model.tendon_invweight0, 0, [row[4] for row in tendons]),)
        tendon_acc = {entry.name: row[18] for entry, row in zip(compilation.tendons, tendons, strict=True)}
    else:
        mean, body_weights, dof_weights, actuator_acc = compilation.reference_inertia(armatures)
    if compilation.imported_actuators:
        # Mirror the compile-time transmission layout and update the entire reference
        # acceleration array with one journal entry. A muscle can scale force from
        # this array even though it is separate from the managed joint drive.
        joint_acc = dict(zip(compilation.joint_names, actuator_acc, strict=True))
        actuator_acc = (
            *actuator_acc,
            *(abs(row.gear) * tendon_acc[row.tendon] for row in compilation.tendon_actuators),
            *(abs(row.gear[0]) * joint_acc[row.target]
              if row.transmission in JOINT_TRANSMISSIONS else 0.
              for row in compilation.spatial_actuators),
        )
    # Independent free objects retain their existing inverse weights. Include only
    # their unchanged diagonal inertia in the aggregate solver scale.
    trace = mean * len(dof_weights) + sum(
        3 * mass + sum(inertia) for _, mass, inertia in compilation.free_objects
    )
    with np.errstate(over="ignore", under="ignore"):
        mean = np.float32(trace / model.nv)
        scale = mean * np.float32(model.nv)
    # Native scales residuals with the rounded mean multiplied by the DOF count.
    if not np.isfinite(scale) or scale <= 0.:
        raise ValueError("armature update requires a finite FP32 solver inertia scale")

    joint_start, _, dof_start = compilation.scalar_offsets
    refs = [spec.reference(dof_weights[dof_start + i]) for i, spec in enumerate(compilation.constraints)]
    first_body = 1 if compilation.extended or compilation.has_free_root else 2
    return _model_journal(runtime, (
        (model.jnt_solref, 2 * joint_start, refs),
        (model.dof_armature, dof_start, armatures),
        (model.body_invweight0, 2 * first_body, body_weights),
        (model.dof_invweight0, 0, dof_weights),
        (model.actuator_acc0, 0, actuator_acc),
        (model.stat.meaninertia, 0, [mean]),
        *tendon_edits,
    ))


def _model_journal(runtime, edits):
    journal = []
    for array, start, values in edits:
        with np.errstate(over="ignore", under="ignore"):
            proposed = np.asarray(values, dtype=np.float32).reshape(-1)
        if not np.isfinite(proposed).all():
            raise ValueError("scalar model parameters must be representable in FP32")
        target = array.view(runtime._tx.f32).flatten()[start:start + proposed.size]
        journal.append((target, target.numpy(stream=runtime._stream), proposed))
    return journal


def _command_edits(runtime, commands, update_reset_baseline):
    """Plan all column updates before touching the inactive bank or reset storage."""
    if not commands:
        return (), ()
    control = runtime._controls_binding
    compilation = runtime._compilation
    positions = {name: i for i, name in enumerate(control.names)}
    addresses = getattr(compilation, "managed_indices", ())
    if isinstance(compilation, ScalarCompilation):
        start = compilation.scalar_offsets[2]
        effort_indices = {name: start + i for i, name in enumerate(compilation.joint_names)}
    else:
        effort_indices = dict(zip(compilation.joint_names, (row[2] for row in addresses), strict=True))
    groups = {}
    for name, changes in commands.items():
        for field, value in changes.items():
            columns = effort_indices if field == "qfrc_applied" else positions
            if field not in {"qfrc_applied", "target_position", "target_velocity"} or name not in columns:
                raise ValueError(f"{name!r} has no independently writable {field!r}")
            if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                    or not np.isfinite(value) or abs(value) > np.finfo(np.float32).max):
                raise ValueError(f"{name}.{field} requires finite FP32")
            groups.setdefault(field, {})[columns[name]] = value
    active = runtime.active_bank
    pending, reset = [], []
    for field, columns in groups.items():
        if field == "qfrc_applied":
            banks = tuple(bank.qfrc_applied for bank in runtime._banks)
            initial = runtime._reset.initial_fields[field]
        else:
            banks = tuple(bank[field] for bank in control.banks)
            initial = control.initial_flat[field]
        values = banks[active].numpy(stream=runtime._stream)
        for column, value in columns.items():
            values[:, column] = value
        pending.append((banks[1 - active], values))
        if update_reset_baseline:
            original = initial.numpy(stream=runtime._stream)
            proposed = original.copy().reshape(values.shape)
            for column, value in columns.items():
                proposed[:, column] = value
            reset.append((initial, original, proposed.ravel()))
    return pending, reset


def _limit_edits(runtime, effective, updates):
    names = [name for name, patch in updates.items() if _LIMITS & patch.keys()]
    if not names:
        return []
    compilation = runtime._compilation
    if isinstance(compilation, ScalarCompilation):
        start = compilation.scalar_offsets[0]
        addresses = range(start, start + len(compilation.joints))
    else:
        addresses = (row[0] for row in compilation.managed_indices)
    bindings = dict(zip(compilation.joint_names, zip(addresses, compilation.joints, strict=True), strict=True))
    array = runtime._model.jnt_range.view(runtime._tx.f32).flatten()
    original = array.numpy(stream=runtime._stream)
    proposed = original.copy().reshape(-1, runtime._model.njnt, 2)
    bound = np.finfo(np.float32).max
    for name in names:
        joint, authored = bindings[name]
        if authored.lower_limit is None or authored.upper_limit is None:
            raise NotImplementedError(f"{name}: runtime limits require a compiled scalar limit row")
        low, high = effective[name]['lower_limit'], effective[name]['upper_limit']
        if low is not None and high is not None:
            if low > high:
                raise ValueError(f"{name}: lower_limit exceeds upper_limit")
            if low < high and np.float32(low) == np.float32(high):
                raise ValueError(f"{name}: distinct scalar limits collapse in FP32")
        proposed[:, joint] = (low if low is not None else -bound, high if high is not None else bound)
    return [(array, original, proposed.ravel())]


def _damping_edit(runtime, effective):
    compilation = runtime._compilation
    array = runtime._model.dof_damping
    original = array.numpy(stream=runtime._stream)
    proposed = original.copy()
    if isinstance(compilation, ScalarCompilation):
        start = compilation.scalar_offsets[2]
        dofs = slice(start, start + len(compilation.joint_names))
    else:
        dofs = [row[2] for row in compilation.managed_indices]
    proposed[:, dofs] = [effective[name]['passive_damping'] for name in compilation.joint_names]
    return array, original, proposed


def update(runtime, updates, *, commands=None, update_reset_baseline=False):
    """Edit shared parameters and candidate commands in a single transaction."""
    runtime._require_idle()
    if runtime._stream is not None and runtime._stream.is_capturing:
        raise RuntimeError('drive parameter edits are unavailable during capture')
    current = parameters(runtime)
    if not isinstance(updates, dict) or not (updates or commands):
        raise ValueError('drive updates require a nonempty mapping')
    allowed = {'kp', 'kd', 'effort_limit', 'mode', 'passive_damping'} | _LIMITS
    if runtime.supports_scalar_armature_updates:
        allowed.update(('armature', 'frictionloss'))
    for name, values in updates.items():
        if name not in current:
            raise ValueError(f'unknown prepared scalar drive: {name}')
        if not isinstance(values, dict) or not values or set(values) - allowed:
            raise ValueError(f"unsupported drive parameter patch, expected fields {sorted(allowed)}")
        for field, value in values.items():
            if field == 'mode':
                if not isinstance(value, str) or value not in _MODES:
                    raise ValueError(f'{name}.mode is not a supported scalar drive mode')
                continue
            if field in _LIMITS:
                if value is not None and (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                        or not np.isfinite(value) or abs(value) > np.finfo(np.float32).max):
                    raise ValueError(f'{name}.{field} requires finite FP32 or None')
                continue
            if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                    or not np.isfinite(value) or not 0 <= value <= float(np.finfo(np.float32).max)):
                raise ValueError(f'{name}.{field} requires nonnegative finite FP32')
    effective = {name: {**values, **updates.get(name, {})} for name, values in current.items()}
    # The scalar drive slot remains addressable for joint state and external
    # loads. Re-enabling its PD term would bypass the motor's force range.
    if updates:
        for motor in getattr(runtime._compilation, "spatial_actuators", ()):
            if not motor.authored_motor or motor.target not in updates:
                continue
            drive = effective[motor.target]
            if drive["mode"] in {"position", "velocity", "position_velocity"} or any(_active_gains(drive)):
                raise ValueError(f"{motor.target}: cannot enable a servo alongside a direct motor")
    pending_commands, reset_commands = _command_edits(runtime, commands, update_reset_baseline)
    feedback = getattr(runtime, "_substep_pd", None)
    if feedback is not None and any(any(_active_gains(effective[name]))
                                    for name in feedback.names & updates.keys()):
        raise ValueError("substep_pd requires zero native stiffness and damping")
    if effective == current and not pending_commands:
        return effective
    model, control = runtime._model, runtime._controls_binding
    changed = {field for name, patch in updates.items() for field in patch
               if effective[name][field] != current[name][field]}
    journal = _armature_edits(runtime, effective) if 'armature' in changed else []
    if 'passive_damping' in changed:
        journal.append(_damping_edit(runtime, effective))
    if _LIMITS & changed:
        journal.extend(_limit_edits(runtime, effective, updates))
    if 'frictionloss' in changed:
        compilation = runtime._compilation
        if isinstance(compilation, StageJointCompilation):
            dof_start = 0
            friction = _tree_passive_values(compilation, effective, "frictionloss")
        else:
            _, _, dof_start = compilation.scalar_offsets
            friction = [effective[name]['frictionloss'] for name in compilation.joint_names]
        journal.extend(_model_journal(runtime, ((model.dof_frictionloss, dof_start, friction),)))
    gains_changed = any(_active_gains(current[name]) != _active_gains(effective[name])
                        for name in updates)
    if not (journal or pending_commands or gains_changed or 'effort_limit' in changed):
        # Mode or inactive gains changed, but the native execution inputs did not.
        runtime._autonomous_drive_parameters = effective
        return parameters(runtime)
    fields = []
    if gains_changed:
        fields.append('actuator_biasprm')
    if 'effort_limit' in changed:
        fields.extend(('actuator_forcelimited', 'actuator_forcerange'))
    # One cold transaction snapshots only the model arrays it will edit.
    originals = {name: getattr(model, name).numpy(stream=runtime._stream) for name in fields}
    for name in ('actuator_biasprm', 'actuator_forcerange'):
        if name in originals:
            originals[name] = originals[name][0]
    proposed = {name: array.copy() for name, array in originals.items()}
    coefficients = []
    old_coefficients = []
    for name, actuator in zip(control.drive_names, control.native_actuators):
        row = effective[name]
        kp, kd = _active_gains(row)
        if gains_changed:
            proposed['actuator_biasprm'][actuator, 1:3] = [-kp, -kd]
            coefficients.extend((kp, kd))
            old_coefficients.extend(_active_gains(current[name]))
        if 'effort_limit' in changed and 'effort_limit' in updates.get(name, {}):
            proposed['actuator_forcelimited'][actuator] = bool(row['effort_limit'])
            proposed['actuator_forcerange'][actuator] = [-row['effort_limit'], row['effort_limit']]
    tx = runtime._tx

    def upload(values, gains, *, rollback=False):
        for name, array in values.items():
            boolean = name == 'actuator_forcelimited'
            data = np.asarray(array, dtype=np.bool_ if boolean else np.float32).reshape(-1)
            target = getattr(model, name).view(tx.bool1 if boolean else tx.f32).flatten()
            target.assign(data, stream=runtime._stream)
            runtime._drive_parameter_upload_bytes += data.nbytes
        if gains_changed:
            data = np.asarray(gains, np.float32)
            control.coefficients.assign(data, stream=runtime._stream)
            runtime._drive_parameter_upload_bytes += data.nbytes
        for target, original, proposed in (*journal, *reset_commands):
            data = original if rollback else proposed
            target.assign(data, stream=runtime._stream)
            runtime._drive_parameter_upload_bytes += data.nbytes
            if target is model.dof_damping and getattr(runtime, "_tyx_execution", None) is not None:
                runtime._tyx_execution.configure_damping(data)

    try:
        upload(proposed, coefficients)
        # A finite gain can overflow when multiplied by a finite target. Check
        # current AND reset commands before invoking the native forward. Only a
        # compact flag crosses the explicit cold completion boundary.
        if gains_changed or reset_commands:
            runtime._validate_drive_commands(control)
        # Publish refreshed observations only after successful completion. The
        # fixed Graph retains the same model/coefficient pointers throughout.
        with runtime._synchronous_execution() as ticket:
            for target, data in pending_commands:
                target.assign(data, stream=runtime._stream)
            runtime.enqueue_update(ticket, refresh_state=True, compose_controls=True)
    except Exception as primary:
        try:
            if runtime._stream is not None:
                runtime._complete()
            upload(originals, old_coefficients, rollback=True)
            runtime._clear_drive_validation()
            if runtime._stream is not None:
                runtime._complete()
            runtime._drive_parameter_rollbacks += 1
        except Exception as rollback:
            runtime._closing = True  # Keep all owners; only explicit close retry is safe.
            raise RuntimeError('drive parameter update and rollback failed; close required') from rollback
        raise primary
    runtime._autonomous_drive_parameters = {name: row.copy() for name, row in effective.items()}
    if gains_changed or reset_commands:
        control.recompose_reset = True
        if control.capture_recompose is not None:
            control.capture_recompose.fill_(1, stream=runtime._stream)
    runtime._drive_parameter_updates += 1
    return effective
