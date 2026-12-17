"""Public joint coordinates and independent drives projected from an authored multibody scene."""

from collections import Counter
from dataclasses import dataclass

import numpy as np

from ..builders.native_assembly import JointEffortLayout


@dataclass(frozen=True)
class JointMotor:
    name: str
    ctrl: int
    dof: int
    gear: float
    effort_limit: float


def compiled_joint_motors(template):
    """Project bounded, direct motors onto unambiguous scalar effort channels."""
    compilation = template.compilation
    actuators = getattr(compilation, "imported_actuators", ())
    if not actuators:
        return {}
    scalar = {row[0]: row[3] for row, width in zip(template.joint_bindings, template.joint_dimensions, strict=True)
              if width == (1, 1)}
    managed = {row[0] for row in template.scalar_controls}
    joint_rows = [(i, a) for i, a in enumerate(actuators)
                  if getattr(a, "transmission", None) in {"joint", "jointinparent"}]
    counts = Counter(a.target for _, a in joint_rows)
    motors = {}
    for i, a in joint_rows:
        # An explicit URDF motor replaces the implicit PD on the existing drive channel.
        if (a.target not in scalar or counts[a.target] != 1
                or (not a.authored_motor and (a.target in managed or a.name in managed))
                or a.general is not None or a.gain != 1. or a.position_feedback or a.velocity_feedback):
            continue
        ranges = [bounds for bounds in (a.control_range, a.force_range) if bounds is not None]
        gear = a.gear[0]
        if not ranges or not gear:
            continue
        lo, hi = max(r[0] for r in ranges), min(r[1] for r in ranges)
        if lo > 0. or hi < 0.:
            continue
        cap = abs(gear) * max(-lo, hi)
        motors[a.target] = JointMotor(a.name, compilation.imported_actuator_offset + i,
                                      scalar[a.target], gear, cap)
    return motors


@dataclass(frozen=True)
class MultibodyAsset:
    joint_names: tuple
    dimensions: tuple
    initial_q: tuple
    initial_qd: tuple
    drive_names: tuple
    drive_q: tuple
    drive_v: tuple
    limits: tuple
    followers: tuple
    targets: tuple
    motor_joints: tuple = ()
    floating_base: bool = False

    @property
    def drive_bounds(self):
        limits = {name: values for name, *values in self.limits}
        targets = dict(self.motor_joints)
        return {name: limits[targets.get(name, name)] for name in self.drive_names}

    @property
    def slices(self):
        return JointEffortLayout(tuple(
            (name, 0, 0, *width) for name, width in zip(self.joint_names, self.dimensions, strict=True)
        )).public_slices


def model_coordinates(template):
    """Include an imported floating base in simulation state; ABI joint rows stay authored-only."""
    roots = {name + "::free" for name, _, _ in template.asset_sources}
    return JointEffortLayout(tuple(
        (name, q, v, nq, nv)
        for (name, _, q, v, _), (nq, nv) in zip(template.joint_bindings, template.joint_dimensions, strict=True)
        if (nq, nv) != (7, 6) or name in roots or name in template.explicit_free_joints
    ))


def describe_assets(template):
    """Describe each asset in public Q (XYZW), V and independent command order."""
    q, v = template.compilation.initial_coordinates()
    sources = [name for name, _, _ in template.asset_sources]
    groups = {name: [] for name in sources}
    for row in model_coordinates(template).joints:
        prefix, sep, _ = row[0].partition("::")
        group = prefix if sep else ""
        groups.setdefault(group, []).append(row)
    motors = compiled_joint_motors(template)
    controls = {row[0]: index for index, row in enumerate(template.scalar_controls)}
    targets = {name: (index, ratio, bias) for name, index, ratio, bias in template.target_bindings}
    axes = dict(template.joint_axis_controls)
    limits = {name: (lo, hi, speed) for name, lo, hi, speed in template.joint_limits}
    managed = dict(zip(getattr(template.compilation, "joint_names", ()),
                       getattr(template.compilation, "joints", ()), strict=True))
    relations = template.joint_followers
    for group, rows in groups.items():
        layout = JointEffortLayout(tuple(rows))
        names, widths, drives, bounds, mappings, motor_joints = [], [], [], [], [], []
        prefix = group + "::" if group else ""
        slices = layout.public_slices
        for name, _, _, nq, nv in rows:
            names.append(name.removeprefix(prefix))
            widths.append((nq, nv))
            qs, vs = slices[name]
            for axis, channel in enumerate(axes.get(name, (name,))):
                row = managed.get(channel)
                bound = limits.get(channel, (None, None, None) if row is None else
                                   (row.lower_limit, row.upper_limit, row.velocity_limit))
                local = channel.removeprefix(prefix)
                cap = None if row is None else row.effort_limit
                motor = motors.get(channel)
                if motor is not None:
                    motor_name = motor.name.removeprefix(prefix)
                    cap = motor.effort_limit
                    if channel not in controls:
                        drives.append((len(controls) + motor.ctrl, motor_name, qs.start, vs.start))
                        motor_joints.append((motor_name, local))
                bounds.append((local, *bound, cap))
                if channel in controls:
                    drives.append((controls[channel], local, qs.start + axis, vs.start + axis))
                if channel in targets:
                    index, ratio, bias = targets[channel]
                    leader = template.scalar_controls[index][0].removeprefix(prefix)
                    mappings.append((local, leader, ratio, bias))
        drives.sort()
        targets_by_motor = dict(motor_joints)
        yield group, MultibodyAsset(
            tuple(names), tuple(widths), tuple(float(q[i]) for i in layout.position_indices),
            tuple(float(v[i]) for i in layout.dof_indices), tuple(d[1] for d in drives),
            tuple(d[2] for d in drives), tuple(d[3] for d in drives), tuple(bounds),
            tuple((a.removeprefix(prefix), b.removeprefix(prefix), r, o)
                  for a, b, r, o in relations if b in slices), tuple(mappings),
            tuple((name, targets_by_motor[name]) for _, name, _, _ in drives if name in targets_by_motor),
        )


def editor_coordinates(template, instance, joint_types, nq_total):
    """Describe named coordinates in a native FK bank, including uneditable fixed frames."""
    prefix = instance + "::"
    joints = {}
    q_order = np.arange(nq_total)
    limits = {n: (lo, hi) for n, lo, hi, _ in template.joint_limits}
    planar = {
        name.removeprefix(prefix) for name, axes in getattr(template, "joint_axis_controls", ())
        if name.startswith(prefix) and len(axes) == 3
    }
    frames = {f.source_name: f for f in template.frame_metadata.joints if f.instance == instance}
    for (scoped, jid, q, v, _), (nq, nv) in template.public_joint_bindings:
        if not scoped.startswith(prefix):
            continue
        short = scoped.removeprefix(prefix)
        frame = frames.get(short)
        native_kind = int(joint_types[jid])
        kind = ("free", "ball", "prismatic", "revolute")[native_kind]
        if (nq, nv) == (7, 6):
            kind = "free"
        elif frame and frame.kind == "d6":
            kind = "d6"
        axes = (
            []
            if frame is None or frame.axis_joint_local is None
            else [list(frame.axis_joint_local)]
        )
        linear = 3 if kind == "free" else int(kind == "prismatic")
        if frame:
            linear = frame.motion_dimensions[0]
        if frame and getattr(frame, "dof_axes", None):
            axes = [list(axis) for axis in frame.dof_axes]
        angular = nv - linear
        units = ["m"] * linear + (
            ["unitless"] * 4 if kind in ("ball", "free") else ["rad"] * angular
        )
        lo, hi = limits.get(scoped, (None, None))
        joints[short] = dict(
            q_slice=(q, q + nq),
            dof_slice=(v, v + nv),
            joint_type=kind,
            editable=True,
            position_dim=nq,
            velocity_dim=nv,
            position_component_units=units,
            velocity_component_units=["m/s"] * linear + ["rad/s"] * angular,
            position_unit=units[0] if nq == 1 else "joint_coordinates",
            velocity_unit=("m/s" if linear else "rad/s") if nv == 1 else "joint_dofs",
            quaternion_order="xyzw" if kind in ("ball", "free") else None,
            dof_axes=axes,
            dof_axis_frame="joint_child",
            linear_dof_count=linear,
            angular_dof_count=angular,
            lower=[-np.inf if lo is None else lo],
            upper=[np.inf if hi is None else hi],
        )
    for short, frame in frames.items():
        if frame.kind == "fixed" and short not in joints:
            joints[short] = dict(
                q_slice=(0, 0),
                dof_slice=(0, 0),
                joint_type="fixed",
                editable=False,
                position_dim=0,
                velocity_dim=0,
                position_unit="joint_coordinates",
                velocity_unit="joint_dofs",
                position_component_units=[],
                velocity_component_units=[],
                quaternion_order=None,
                linear_dof_count=0,
                angular_dof_count=0,
                dof_axes=[],
                dof_axis_frame="joint_child",
                lower=[],
                upper=[],
            )
    mimics = {follower.removeprefix(prefix): (leader.removeprefix(prefix), offset, ratio)
                   for leader, follower, ratio, offset in template.joint_followers if follower.startswith(prefix)}
    layout = template.joint_effort_layout()
    native_addresses = [i for _, q, _, width, _ in layout.joints for i in range(q, q + width)]
    q_order[native_addresses] = layout.position_indices
    return joints, mimics, planar, q_order


def apply_initial_followers(template, instance, q, qd, authored):
    """Apply the compiler's composed root-drive map in native scalar coordinates."""
    prefix = instance + "::"
    coordinates = template.joint_effort_layout().scalar_coordinates
    targets = {name: (column, gain, offset) for name, column, gain, offset in template.target_bindings}
    for _, name, _, _ in template.joint_followers:
        if not name.startswith(prefix):
            continue
        column, gain, offset = targets[name]
        leader = template.scalar_controls[column][0]
        fq, fv = coordinates[name]
        lq, lv = coordinates[leader]
        short = name.removeprefix(prefix)
        for field, array, index, expected in (
            ("position", q, fq, gain * q[lq] + offset),
            ("velocity", qd, fv, gain * qd[lv]),
        ):
            if field in authored.get(short, {}) and not np.isclose(array[index], expected, atol=1e-7, rtol=1e-7):
                raise ValueError(f"Initial state '{short}.{field}' conflicts with mimic leader '{leader.removeprefix(prefix)}'.")
            array[index] = expected

class MultibodyKinematics:
    """A private CPU workspace for editing poses of one compiled prototype."""

    def __init__(self, model, instance):
        from .._multibody import cpu_execution_scope, primitive

        template = model.multibody_template
        prefix = instance + "::"
        self._public_model = model
        self._bodies = [(name.removeprefix(prefix), index) for name, index in template.body_bindings
                        if name.startswith(prefix)]
        if not self._bodies:
            raise KeyError(instance)
        with cpu_execution_scope():
            self._model = template.compilation.upload_model(primitive)
            self._bank = template.compilation.create_initial_bank(primitive, self._model, nworld=1, nconmax=1, njmax=1)
            q = self._bank.qpos.host_view()[0].copy()
            self.qd = self._bank.qvel.host_view()[0].astype(np.float64)
            self.joints, self.mimics, self.legacy_planar_joints, self._order = model.editor_coordinates(
                instance, self._model.jnt_type.host_view(), q.size)
            self.q = q[self._order].astype(np.float64)

    def drive_inverse_mass(self, public_q, native_dofs):
        """Joint-space response to unit torques at the current, accepted configuration."""
        matrix = self._native_mass(public_q)
        selectors = np.eye(self._model.nv)[:, native_dofs]
        return np.linalg.solve(matrix, selectors)[native_dofs]

    def _native_mass(self, public_q):
        """Refresh kinematics and return the mass matrix in native DOF order."""
        from .._multibody import cpu_execution_scope

        with cpu_execution_scope():
            self._bank.qpos.host_view()[0, self._public_model._multibody_layout.q_index] = public_q
            self._update_mass()
            return self._read_mass()

    def _update_mass(self):
        from .._multibody.motion import update_mass

        update_mass(self._model, self._bank)

    def _read_mass(self):
        model = self._model
        raw = self._bank.qM.host_view()[0]
        if model.is_sparse:
            rows = model.qM_fullm_i.host_view()
            cols = model.qM_fullm_j.host_view()
            matrix = np.zeros((model.nv, model.nv))
            matrix[rows, cols] = matrix[cols, rows] = raw[0]
            return matrix
        return raw[:model.nv, :model.nv].astype(float)

    def _update_motion(self):
        from .._multibody.motion import update_motion

        update_motion(self._model, self._bank)

    def _close_motion(self):
        if getattr(self, "_motion_plan", None) is not None:
            self._motion_plan.close()
            self._motion_plan = None

    def _predict_motion(self, state, load, dt):
        """Bind the fixed FK and inverse dynamics schedule, never its input values."""
        import tyx as tx

        from .._multibody import cpu_execution_scope

        layout = self._public_model._multibody_layout
        columns = layout.v_index
        bank = self._bank
        with cpu_execution_scope():
            bank.qpos.host_view()[0, layout.q_index] = state.joint_q
            bank.qvel.host_view()[0, columns] = state.joint_qd
            if not hasattr(self, "_motion_plan"):
                self._motion_plan = None
                if not self._model.ntendon:
                    plan = tx.CpuLaunchBatch(mode="cpu_llvm", dispatch="prepared_list")
                    try:
                        with plan.capture():
                            self._update_motion()
                        self._motion_plan = plan.finalize()
                    except tx.CpuLaunchBatchError:
                        plan.close()
                    except BaseException:
                        plan.close()
                        raise
            if self._motion_plan is None:
                self._update_motion()
            else:
                self._motion_plan.replay()
            matrix = self._read_mass()
            force = -bank.qfrc_bias.host_view()[0].astype(float)
            force[columns] += load
            velocity = state.joint_qd + dt * np.linalg.solve(matrix, force)[columns]
        return matrix, velocity

    def published_transforms(self, state, world):
        """Evaluate accepted public coordinates, including XYZW/free-joint reordering."""
        model = self._public_model
        slot = model.world_slot(world)
        start, stop = model.world_q_starts[slot:slot + 2]
        q = self.q.copy()
        indices = np.argsort(self._order)[model._multibody_layout.q_index]
        q[indices] = state.joint_q[start:stop]
        return self.body_transforms(q)

    def body_transforms(self, q):
        from .._multibody import cpu_execution_scope
        from .._multibody._src.smooth import kinematics

        q = np.asarray(q, dtype=np.float64)
        if q.shape != self.q.shape or not np.isfinite(q).all():
            raise ValueError("expected one finite vector of model position coordinates")
        with cpu_execution_scope():
            self._bank.qpos.host_view()[0, self._order] = q
            kinematics(self._model, self._bank)
            positions = self._bank.xpos.host_view().reshape(-1, 3)
            rotations = self._bank.xmat.host_view().reshape(-1, 3, 3)
            result = {}
            for name, index in self._bodies:
                matrix = np.eye(4)
                matrix[:3, :3] = rotations[index]
                matrix[:3, 3] = positions[index]
                result[name] = matrix
            return result
