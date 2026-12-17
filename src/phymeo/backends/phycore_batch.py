"""Bound multibody execution, public DOF mappings and accepted-state queries."""

from dataclasses import dataclass
from numbers import Integral
from types import MappingProxyType

import numpy as np

from .batch import BatchExecution


@dataclass(frozen=True)
class ActuatorBinding:
    name: str
    index: int
    transmission: str
    target: str
    reference_site: str | None
    motor_force_range: tuple | None = None


@dataclass(frozen=True)
class DriveLayout:
    """Columns follow public DOFs. An absent write address never aliases control zero."""

    read_indices: tuple
    write_indices: tuple
    gains: tuple
    offsets: tuple
    source_columns: tuple
    controlled: tuple
    derived: tuple
    unavailable: tuple
    followers: tuple
    actuators: tuple
    scalar_joints: frozenset
    joints: tuple

    # Public tolerance for full and selected FP32 writes on host and device.
    affine_eps_multiplier = 4
    affine_scale_floor = 1
    affine_rtol = float(affine_eps_multiplier * np.finfo(np.float32).eps)

    @classmethod
    def from_template(cls, template):
        names = template.target_names_by_dof
        controls = {row[0]: i for i, row in enumerate(template.scalar_controls)}
        targets = {row[0]: row[1:] for row in template.target_bindings}
        roots = {controls[name]: i for i, name in enumerate(names) if name in controls}
        rows = tuple(targets.get(name, (0, 0., np.nan)) for name in names)
        compilation = template.compilation
        actuators = tuple(
            ActuatorBinding(row.name, compilation.imported_actuator_offset + i,
                            row.transmission, row.target, row.reference_site,
                            row.force_range if row.authored_motor else None)
            if hasattr(row, "transmission") else
            ActuatorBinding(row.name, compilation.imported_actuator_offset + i, "tendon", row.tendon, None)
            for i, row in enumerate(getattr(compilation, "imported_actuators", ()))
        )
        return cls(
            tuple(row[0] for row in rows), tuple(controls.get(name, -1) for name in names),
            tuple(row[1] for row in rows), tuple(row[2] for row in rows),
            tuple(roots[targets[name][0]] if name in targets else -1 for name in names),
            tuple(i for i, name in enumerate(names) if name in controls),
            tuple(i for i, name in enumerate(names) if name in targets and name not in controls),
            tuple(i for i, name in enumerate(names) if name not in targets),
            tuple((template.scalar_controls[root][0], follower)
                  for follower, _, root, *_ in template.follower_drives),
            actuators, frozenset(row[0] for row, width in template.public_joint_bindings if width == (1, 1)),
            tuple((row[0], width) for row, (_, width) in template.public_joint_bindings),
        )

    def resolve(self, joint, component=0):
        """Return the qualified name and public DOF column. Never guess an ambiguous suffix."""
        matches = []
        start = 0
        for name, width in self.joints:
            if name == joint or ("::" not in joint and name.rsplit("::", 1)[-1] == joint):
                matches.append((name, start, width))
            start += width
        if len(matches) != 1 or type(component) is not int or not 0 <= component < matches[0][2]:
            raise ValueError("PHYMEO action requires a unique joint and a valid DOF component.")
        name, start, _ = matches[0]
        return name, start + component

    def parameter_columns(self, managed):
        """Shared scalar parameter columns. Passive multi-axis DOFs are read-only zero fill."""
        mixed = any(name not in managed for name, _ in self.joints)
        if mixed and (self.actuators or any(width == 1 and name not in managed for name, width in self.joints)):
            return None
        names = tuple(name if name in managed else None for name, width in self.joints for _ in range(width))
        return names, mixed

    @staticmethod
    def drive_mode(parameters):
        return parameters.get("mode") or ("position" if parameters["kp"] else "velocity" if parameters["kd"] else "none")

    def _check_columns(self, columns):
        if any(isinstance(i, bool) or not isinstance(i, Integral) or not 0 <= i < len(self.read_indices)
               for i in columns):
            raise ValueError("Target DOF column out of range.")

    def projection(self, columns=None, *, velocity=False):
        """Native addresses, affine gains and offsets. Unmanaged targets read as NaN."""
        offsets = (tuple(0. if root >= 0 else np.nan for root in self.source_columns)
                   if velocity else self.offsets)
        fields = (self.read_indices, self.gains, offsets)
        if columns is None:
            return fields
        columns = tuple(columns)
        self._check_columns(columns)
        return tuple(tuple(field[i] for i in columns) for field in fields)

    def write_constraints(self, locations, *, velocity=False):
        """Map public columns to packed slots, checking derived commands and overflow."""
        self._check_columns(locations)
        if any(isinstance(slot, bool) or not isinstance(slot, Integral) or slot < 0 for slot in locations.values()):
            raise ValueError("Invalid packed slot.")
        constraints = []
        for i, root in enumerate(self.source_columns):
            if root < 0:
                if i in locations:
                    raise ValueError("Selected PHYMEO target DOF has no managed command.")
                continue
            if root not in locations:
                if i in locations:
                    raise ValueError("Selected mimic follower requires its root target in the same view.")
                continue
            constraints.append((locations[root], locations.get(i, -1), self.gains[i],
                                0. if velocity else self.offsets[i]))
        return tuple(constraints)

    def parameter_updates(self, updates, *, propagate_mimic_gains=False):
        """Only mode and servo gains propagate. Explicit follower edits win per field."""
        if type(propagate_mimic_gains) is not bool:
            raise ValueError("propagate_mimic_gains must be bool.")
        result = {name: dict(patch) for name, patch in updates.items()}
        if propagate_mimic_gains:
            for leader, follower in self.followers:
                inherited = {k: v for k, v in updates.get(leader, {}).items() if k in ("kp", "kd", "mode")}
                if inherited:
                    result[follower] = {**inherited, **result.get(follower, {})}
        return result


@dataclass(frozen=True)
class BatchEdit:
    """One prepared candidate. All submissions validate its generation before enqueue."""

    _batch: object
    _ticket: object
    _token: object

    @property
    def bank(self):
        bank = self._batch.writable_bank
        if (self._batch.pending_execution is not self._ticket or bank is None
                or self._batch._edit_token is not self._token):
            raise RuntimeError("stale batch edit")
        return bank

    def _submit(self, enqueue, *args, **options):
        with self._batch._lock:
            self.bank  # Check the ticket and edit token before using a recycled bank.
            self._batch._edit_token = None
            enqueue(self._ticket, *args, **options)

    def enqueue(self, *, refresh_state=False, compose_controls=False, selected_worlds=None, defer_refresh=False):
        self._submit(self._batch.enqueue_update, refresh_state=refresh_state, compose_controls=compose_controls,
                     selected_worlds=selected_worlds, defer_refresh=defer_refresh)

    def enqueue_free_bodies(self, values, **options):
        self._submit(self._batch.enqueue_free_body_update, values, **options)

    def enqueue_reset(self, *, selected_worlds, defer_refresh=False):
        self._submit(self._batch.enqueue_reset, selected_worlds=selected_worlds, defer_refresh=defer_refresh)


class PhyCoreBatchExecution(BatchExecution):
    """Multibody-only extensions to the common publication lifecycle."""

    def read_field(self, field):
        with self._scope():
            storage = self.storage_binding()
            if field not in storage.fields:
                raise ValueError(f"unknown multibody field {field!r}")
            return storage.borrow(field, self.active_bank).numpy(stream=storage.stream).copy()

    def begin_edit(self, *, continue_commands=False):
        """Stage field writes. Only command edits can extend an existing candidate."""
        with self._lock:
            ticket = self.pending_execution
            if ticket is None or not continue_commands:
                ticket = self.begin_execution()
            else:
                if not hasattr(self, "prepare_command_update"):
                    raise RuntimeError("this backend cannot extend a pending command edit")
                self.prepare_command_update(ticket)
            self._edit_token = object()
            return BatchEdit(self, ticket, self._edit_token)

    def ordered_read_bank(self):
        """Materialize deferred CUDA edits for stream-ordered reads without publication."""
        with self._lock:
            if self.has_pending and hasattr(self, "flush_updates"):
                self.flush_updates(self.pending_execution)
            return self.observation_bank

    def _bind_layout(self, template):
        """Called once by SolverPhyCore, before exposing the batch."""
        self.joint_layout = template.joint_effort_layout()
        self.drive_layout = DriveLayout.from_template(template)
        self.scalar_drives = MappingProxyType(template.scalar_drive_catalog())

    def inverse_coordinates(self):
        """Public DOF columns and acceleration/force basis for each moving joint."""
        slices = self.joint_layout.public_slices
        for name, _, _, nq, nv in self.joint_layout.joints:
            if not nv:
                continue
            columns = slices[name][1]
            kind, basis = {
                (7, 6): ("free", "world_com_twist"),
                (4, 3): ("ball", "native_ball_tangent"),
            }.get((nq, nv), ("scalar", "native_joint_axis"))
            yield name, range(columns.start, columns.stop), kind, basis

    def prepare_inverse_dynamics(self, columns=None, *, kernels=None):
        """Prepare a reusable unconstrained RNE query in public DOF order (-1 pads a column)."""
        from ._phycore_inverse import InverseDynamicsQuery

        with self._scope():
            return InverseDynamicsQuery(self, columns, kernels)

    def read_scalar_joint(self, name, world=0):
        """Sample the accepted bank, including the affine command and measured reaction."""
        with self._scope():
            if isinstance(world, bool) or not isinstance(world, (int, np.integer)) or not 0 <= world < self.nworld:
                raise ValueError("world index out of range")
            return self._scalar_sample(name, int(world))

    def _scalar_sample(self, name, env_index):
        from ..builders.native_assembly import bounded_velocity_target

        storage = self.storage_binding()
        joint, q, dof, actuator, (command, ratio, offset), limits = self.scalar_drives[name]
        joint_type, friction, armature, passive_damping = self.scalar_joint_properties(
            name, joint, dof
        )
        parameters = (
            self.scalar_drive_parameters()[name] if actuator is not None
            else dict(kp=0.0, kd=0.0, effort_limit=None)
        )
        sample = np.empty(1, np.float32)
        bank = self.active_bank

        def value(field, index):
            row = storage.borrow(field, bank)[env_index]
            row[index : index + 1].copy_to_host(sample, stream=storage.stream)
            return sample[0]

        kp, kd = parameters["kp"], parameters["kd"]
        mode = self.drive_layout.drive_mode(parameters)
        target = value("target_position", command) * np.float32(ratio) + np.float32(offset)
        velocity = value("target_velocity", command) * np.float32(ratio)
        effort = value(self.joint_layout.applied_field, dof)
        constraint_force = float(value(self.joint_layout.constraint_field, dof))
        lower, upper, velocity_limit = limits
        return dict(
            joint_type=joint_type, position=float(value("qpos", q)), velocity=float(value("qvel", dof)),
            constraint_force=constraint_force, mode=mode, target=float(target), target_velocity=float(velocity),
            effective_target_velocity=bounded_velocity_target(float(velocity), velocity_limit),
            effort=float(effort), kp=kp, kd=kd, effort_limit=parameters["effort_limit"],
            friction=friction, armature=armature, passive_damping=passive_damping,
            lower=parameters.get("lower_limit", lower), upper=parameters.get("upper_limit", upper),
            velocity_limit=velocity_limit,
        )
