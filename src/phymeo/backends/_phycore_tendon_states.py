"""Publish solve-time tendon length and signed limit force with the state bank."""

import numpy as np
import tyx as tx

TENDON_OBSERVATIONS = ("ten_length", "ten_velocity", "ten_forces",
                       "actuator_force", "actuator_length", "actuator_velocity")
_FORCE_FIELDS = ("limit_force", "spring_force", "damping_force", "friction_force", "equality_force")


@tx.kernel(gradient="unsupported")
def _sample_forces(
    counts: tx.Array[tx.i32], types: tx.Array[tx.i32], ids: tx.Array[tx.i32],
    forces: tx.Array[tx.f32], lengths: tx.Array[tx.f32], bounds: tx.Array[tx.f32],
    velocity: tx.Array[tx.f32], stiffness: tx.Array[tx.f32], damping: tx.Array[tx.f32],
    stiffnesspoly: tx.Array[tx.f32], dampingpoly: tx.Array[tx.f32],
    springlength: tx.Array[tx.f32], reference: tx.Array[tx.f32],
    eq_types: tx.Array[tx.i32], eq_first: tx.Array[tx.i32], eq_second: tx.Array[tx.i32],
    eq_data: tx.Array[tx.f32], output: tx.Array[tx.f32], ntendon: tx.i32,
    capacity: tx.i32, limit_type: tx.i32, friction_type: tx.i32,
    equality_type: tx.i32, tendon_equality: tx.i32, spring_on: tx.bool1, damping_on: tx.bool1,
):
    for world in tx.range(counts.shape[0]):
        for tendon in range(ntendon):
            target = world * ntendon + tendon
            length = lengths[target]
            displacement = 0.
            if length < springlength[2 * tendon]:
                displacement = length - springlength[2 * tendon]
            if length > springlength[2 * tendon + 1]:
                displacement = length - springlength[2 * tendon + 1]
            output[5 * target] = 0.
            offset = 2 * tendon
            rate = velocity[target]
            speed = abs(rate)
            spring = stiffness[tendon] + stiffnesspoly[offset] * displacement
            spring += stiffnesspoly[offset + 1] * displacement * displacement
            damper = damping[tendon] + dampingpoly[offset] * speed
            damper += dampingpoly[offset + 1] * speed * speed
            output[5 * target + 1] = -spring * displacement if spring_on else 0.
            output[5 * target + 2] = -damper * rate if damping_on else 0.
            output[5 * target + 3] = 0.
            output[5 * target + 4] = 0.
        end = counts[world]
        if end > capacity:
            end = capacity
        for row in range(end):
            index = world * capacity + row
            kind = types[index]
            object_id = ids[index]
            if kind == limit_type or kind == friction_type:
                tendon = object_id
                if 0 <= tendon and tendon < ntendon:
                    target = world * ntendon + tendon
                    force = forces[index]
                    if kind == limit_type:
                        length = lengths[target]
                        if length - bounds[2 * tendon] >= bounds[2 * tendon + 1] - length:
                            force = -force
                        output[5 * target] = force
                    else:
                        output[5 * target + 3] = force
            if kind == equality_type and 0 <= object_id and object_id < eq_types.shape[0]:
                if eq_types[object_id] == tendon_equality:
                    first = eq_first[object_id]
                    second = eq_second[object_id]
                    output[5 * (world * ntendon + first) + 4] += forces[index]
                    if second >= 0:
                        delta = lengths[world * ntendon + second] - reference[second]
                        address = 11 * object_id
                        slope = eq_data[address + 1] + delta * (2. * eq_data[address + 2] + delta * (
                            3. * eq_data[address + 3] + delta * 4. * eq_data[address + 4]
                        ))
                        output[5 * (world * ntendon + second) + 4] -= slope * forces[index]


def prepare_tendon_force(model, bank, stream, *, cpu_mode="cpu_llvm"):
    if model.ntendon:
        bank.ten_forces = tx.zeros((*bank.ten_length.shape, len(_FORCE_FIELDS)), tx.f32,
                                   device=bank.ten_length.device)
        sample_tendon_force(model, bank, stream, cpu_mode=cpu_mode)


def sample_tendon_force(model, bank, stream, *, cpu_mode="cpu_llvm"):
    if model.ntendon:
        from mujoco_tyx._src.types import ConstraintType, DisableBit, EqType

        _sample_forces(
            bank.nefc, bank.efc.type.flatten(), bank.efc.id.flatten(), bank.efc.force.flatten(),
            bank.ten_length.flatten(), model.tendon_range.view(tx.f32).flatten(),
            bank.ten_velocity.flatten(), model.tendon_stiffness.flatten(),
            model.tendon_damping.flatten(),
            model.tendon_stiffnesspoly.view(tx.f32).flatten(), model.tendon_dampingpoly.view(tx.f32).flatten(),
            model.tendon_lengthspring.view(tx.f32).flatten(),
            model.tendon_length0.flatten(), model.eq_type, model.eq_obj1id, model.eq_obj2id,
            model.eq_data.view(tx.f32).flatten(), bank.ten_forces.flatten(), model.ntendon,
            bank.njmax, int(ConstraintType.LIMIT_TENDON), int(ConstraintType.FRICTION_TENDON),
            int(ConstraintType.EQUALITY), int(EqType.TENDON),
            not (model.opt.disableflags & DisableBit.SPRING), not (model.opt.disableflags & DisableBit.DAMPER),
            mode=cpu_mode if stream is None else "cuda", stream=stream,
        )


def tendon_states(compilation, bank, stream):
    tendons = getattr(compilation, "tendons", ())
    if not tendons:
        return {"tendons": [], "actuators": [], **{name: [[] for _ in range(bank.nworld)]
                for name in ("length", "velocity", "transmission_force", "control",
                             "actuator_force", "actuator_length", "actuator_velocity",
                             "actuator_activation",
                             *_FORCE_FIELDS)}}

    def view(array):
        return array.host_view() if stream is None else array.numpy(stream=stream)

    forces = view(bank.ten_forces)
    actuators = compilation.tendon_actuators
    start = compilation.imported_actuator_offset
    actuator_states = {
        name: view(getattr(bank, field))[:, start:start + len(actuators)]
        if actuators else np.empty((bank.nworld, 0))
        for name, field in (
            ("actuator_force", "actuator_force"), ("actuator_length", "actuator_length"),
            ("actuator_velocity", "actuator_velocity"), ("control", "ctrl"),
        )
    }
    transmitted = np.zeros_like(forces[..., 0])
    tendon_ids = {row.name: i for i, row in enumerate(tendons)}
    for column, actuator in enumerate(actuators):
        transmitted[:, tendon_ids[actuator.tendon]] += actuator_states["actuator_force"][:, column] * actuator.gear
    actuator_layout = []
    activation_count = 0
    for row in actuators:
        descriptor = dict(name=row.name, tendon=row.tendon, gear=row.gear)
        if row.general is not None and row.general.dynamics != "none":
            descriptor["dynamics"] = row.general.dynamics
            width = row.general.activation_count
            if row.general.activation_fields is not None:
                descriptor.update(activation_fields=list(row.general.activation_fields),
                                  activation_count=width)
            if width:
                descriptor["activation_column"] = activation_count
                activation_count += width
        actuator_layout.append(descriptor)
    activation = view(bank.act)[:, :activation_count] if activation_count else np.empty((bank.nworld, 0))
    return {
        "actuators": actuator_layout,
        "actuator_activation": activation.tolist(),
        **{name: rows.tolist() for name, rows in actuator_states.items()},
        "transmission_force": transmitted.tolist(),
        "tendons": [
            dict(name=row.name, type=row.kind,
                 length_unit="m" if row.kind == "spatial" else "weighted_joint_coordinate",
                 velocity_unit="m/s" if row.kind == "spatial" else "weighted_joint_coordinate/s",
                 force_unit="N" if row.kind == "spatial" else "dual_of_weighted_joint_coordinate",
                 limit_force_unit="N" if row.kind == "spatial" else "dual_of_weighted_joint_coordinate")
            for row in tendons
        ],
        "length": view(bank.ten_length).tolist(),
        "velocity": view(bank.ten_velocity).tolist(),
        **{name: forces[..., i].tolist() for i, name in enumerate(_FORCE_FIELDS)},
    }
