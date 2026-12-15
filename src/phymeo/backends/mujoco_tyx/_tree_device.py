"""Resident T1 scratch/state banks; same original atomic publication boundary."""

from operator import index

import numpy as np

from . import _actuator_device
from ._device import TyxDevice
from ._entry_storage import bind_fixed_tree_entry


def _row_reader(device, rows):
    """Read complete contiguous world rows; never expose a borrowed device view."""
    if rows is None:
        return device._get
    rows = tuple(index(row) for row in rows)
    if any(row < 0 or row >= device.nworld for row in rows):
        raise IndexError("world row outside fixed-tree device")
    if len(rows) == device.nworld and all(i == row for i, row in enumerate(rows)):
        return device._get
    # Group contiguous rows once for all receipt fields, preserving selection order.
    spans = []
    for row in rows:
        if spans and spans[-1][1] == row:
            spans[-1] = (spans[-1][0], row + 1)
        else:
            spans.append((row, row + 1))

    def read(buffer):
        out = np.empty((len(rows), *buffer.shape[1:]), dtype=buffer.dtype)
        offset = 0
        for first, end in spans:
            count = end - first
            dest = out[offset : offset + count]
            if device.mode == "interpret":
                dest[:] = buffer[first:end]
            else:
                # Every allocation in this route has a contiguous leading world axis.
                # The caller holds the runtime lock until the synchronous copy finishes.
                view = device.tx.CudaArray.from_external(
                    int(buffer.device_ptr) + first * (buffer.nbytes // device.nworld),
                    dest.shape,
                    buffer.host_dtype,
                    owner=buffer,
                    device=buffer.device_ordinal,
                )
                try:
                    copy_into = getattr(view, "copy_to_host", None)
                    if copy_into is None:
                        # The original TYX pin returns an owned NumPy row span.
                        dest[:] = device._get(view)
                    else:
                        copy_into(dest)
                        device.counts["downloaded_bytes"] += dest.nbytes
                finally:
                    view.free()
            offset += count
        return out

    return read


class TyxTreeDevice(TyxDevice):
    def __init__(
        self,
        plan,
        mode,
        cache_root,
        q,
        v,
        time,
        nbody,
        h,
        capacities,
        *,
        activation=None,
        resource_budget=None,
        entry_body_ids=None,
    ):
        import tyx as tx

        from . import _tree_kernels as kernels

        if plan.dof_ids is None:
            raise ValueError("fixed-tree native DOF mapping is required")
        self.activation_enabled = _actuator_device.validate(plan, activation, len(q))
        self.transmission_enabled = plan.joint_transmission is not None
        self.tx, self.mode, self.plan = tx, mode, plan
        self.nbody, self.nworld, self.h = nbody, len(q), float(h)
        self.active = 0
        self._status_contains_ticks = False
        self.capacities = tuple(map(int, capacities))
        self.counts = dict(
            completed_kernels=0,
            synchronizations=0,
            device_allocations=0,
            static_uploaded_bytes=0,
            uploaded_bytes=0,
            downloaded_bytes=0,
        )
        self.geometry = (kernels.geometry, kernels.geometry_other)
        self.mechanics = (kernels.mechanics, kernels.mechanics_other)
        self.solve = (kernels.solve, kernels.solve_other)
        self.native_integrators = kernels.native_integrators
        self._prepare_allocations(plan, self.nworld, nbody, capacities, resource_budget)
        try:
            self._open_runtime(cache_root)
            with self.runtime_scope():
                for name in (
                    "parents",
                    "ranges",
                    "body_data",
                    "joints",
                    "dofs",
                    "joint_data",
                    "ancestors",
                    "gravity",
                    "vectors",
                    "act_ids",
                    "act_values",
                ):
                    setattr(self, name, self._allocate(name))
                self.q = (self._allocate("q.0", q), self._allocate("q.1", q))
                self.v = (self._allocate("v.0", v), self._allocate("v.1", v))
                self.time = (self._allocate("time.0", time), self._allocate("time.1", time))
                _actuator_device.allocate(self, activation)
                for name in ("controls", "applied_input", "body_force"):
                    setattr(self, name, self._allocate(name))
                for alias, target in self.allocation_manifest.aliases:
                    setattr(self, alias, getattr(self, target))
                if self.transmission_enabled:
                    for name in (
                        "transmission_offsets",
                        "transmission_dofs",
                        "transmission_moment",
                        "transmission_fields",
                    ):
                        setattr(self, name, self._allocate(name))
                for name in (
                    "motion",
                    "rotation",
                    "axes",
                    "anchors",
                    "work",
                    "work_rotation",
                    "inertia",
                    "jacobian",
                    "mass",
                    "factor",
                    "bias",
                    "passive",
                    "applied",
                    "actuator",
                    "constraint",
                    "rhs",
                    "forward",
                    "acceleration",
                    "integration_acc",
                    "rows",
                    "status",
                ):
                    setattr(self, name, self._allocate(name))
                self._allocate_entry(entry_body_ids)
                bind_fixed_tree_entry(self)
                if not getattr(plan, "normal_contact", False) and not getattr(
                    plan, "constraint_contact", False
                ):
                    self._complete_allocations()
        except BaseException as primary:
            self._close_after_construction_failure(primary)
            raise

    def advance(self, controls, applied, body_force):
        self._advance(controls, applied, body_force, replay=False)

    def replay_accepted(self, controls, applied, body_force):
        """Regenerate lost last-step scratch without writing an accepted array."""
        if not self.solve_stages_entry:
            raise RuntimeError("resident replay requires a smooth fixed tree")
        self._advance(controls, applied, body_force, replay=True)

    def _advance(self, controls, applied, body_force, *, replay):
        old, new = self.active, 1 - self.active
        self._status_contains_ticks = False
        # The accepted entry stores the exact inputs to its own step. Replay
        # writes only scratch and the inactive physical bank, even if it fails.
        q = self.entry_q[old] if replay else self.q[old]
        v = self.entry_v[old] if replay else self.v[old]
        clock = self.entry_clock[old] if replay else self.time[old]
        entry_args = self.fixed_tree_entry_args[old]
        if replay:
            entry_args = (-1, *entry_args[1:])
        with self.runtime_scope():
            self._put(self.controls, controls)
            self._put(self.applied_input, applied)
            self._put(self.body_force, body_force)
            self.launch_kernel(
                self.geometry[old],
                self.nworld,
                self.nbody,
                self.plan.nv,
                self.parents,
                self.ranges,
                self.body_data,
                self.joints,
                self.joint_data,
                self.vectors,
                q,
                v,
                self.motion,
                self.rotation,
                self.axes,
                self.anchors,
                self.work,
                self.work_rotation,
                self.status,
            )
            self.counts["completed_kernels"] += 1
            self.launch_kernel(
                self.mechanics[old],
                self.nworld,
                self.nbody,
                self.plan.nv,
                0 if self.activation_enabled else self.plan.nu,
                self.body_data,
                self.dofs,
                self.ancestors,
                self.vectors,
                self.gravity,
                self.act_ids,
                self.act_values,
                int(self.transmission_enabled),
                self.transmission_offsets,
                self.transmission_dofs,
                self.transmission_moment,
                self.transmission_fields,
                self.controls,
                self.applied_input,
                self.body_force,
                q,
                v,
                self.motion,
                self.rotation,
                self.axes,
                self.anchors,
                self.inertia,
                self.jacobian,
                self.mass,
                self.bias,
                self.passive,
                self.applied,
                self.actuator,
                self.work,
                self.status,
            )
            self.counts["completed_kernels"] += 1
            _actuator_device.advance(self, old, new, replay=replay)
            self.launch_kernel(
                self.native_integrators[old],
                self.nworld,
                self.plan.nv,
                self.plan.nq,
                len(self.plan.joint_ids),
                self.h,
                self.joints,
                self.vectors,
                self.mass,
                self.bias,
                self.passive,
                self.applied,
                q,
                v,
                clock,
                self.q[new],
                self.v[new],
                self.time[new],
                self.factor,
                self.rhs,
                self.forward,
                self.acceleration,
                self.integration_acc,
                self.constraint,
                self.rows,
                self.status,
                *entry_args,
                0,  # Ordinary tree step uses the native damped integration velocity.
            )
            self.counts["completed_kernels"] += 1
            self.runtime.sync()
            self.counts["synchronizations"] += 1

    @property
    def supports_resident_step(self):
        return self.solve_stages_entry

    def validate_resident_candidate(self, accepted_ticks=None):
        """Validate on device, downloading only one status word per world."""
        if not self.solve_stages_entry:
            raise RuntimeError("resident validation requires a smooth fixed tree")
        from ._tree_validation import validate_candidate

        old, new = self.active, 1 - self.active
        na = self.plan.activation.na if self.activation_enabled else 0
        act = self.act if self.activation_enabled else self.q
        with self.runtime_scope():
            self.launch_kernel(
                validate_candidate,
                self.nworld,
                self.plan.nq,
                self.plan.nv,
                na,
                self.plan.nu,
                self.nbody,
                int(self.transmission_enabled),
                self.h,
                self.q[old],
                self.v[old],
                act[old],
                self.time[old],
                self.q[new],
                self.v[new],
                act[new],
                self.time[new],
                self.entry_meta[old],
                self.entry_meta[new],
                self.entry_q[new],
                self.entry_v[new],
                self.entry_act[new],
                self.entry_clock[new],
                self.acceleration,
                self.integration_acc,
                self.actuator,
                self.constraint,
                self.bias,
                self.passive,
                self.applied,
                self.mass,
                self.motion,
                self.rotation,
                self.jacobian,
                self.rows,
                getattr(self, "activation_derivative", self.acceleration),
                getattr(self, "integration_derivative", self.acceleration),
                getattr(self, "actuator_fields", self.body_force),
                self.transmission_fields,
                self.status,
            )
            self.counts["completed_kernels"] += 1
            self.runtime.sync()
            self.counts["synchronizations"] += 1
            codes = self._get(self.status)
        if np.any(codes <= 0):
            reasons = {
                1: "contact_or_constraint_capacity",
                2: "nonfinite_candidate",
                3: "joint_limit_domain",
                4: "nonpositive_mass_matrix",
            }
            solver_errors = tuple(
                reasons.get(-100 - int(code), "invalid_status") for code in codes if code <= -100
            )
            if solver_errors:
                raise RuntimeError(f"MuJoCo TYX candidate rejected: {solver_errors}")
            ties = codes <= -10
            if ties.any():
                with self.runtime_scope():
                    start = self._get(self.time[old]).astype(np.float64)
                    end = self._get(self.time[new]).astype(np.float64)
                    increasing = end[:, 0] - end[:, 1] > start[:, 0] - start[:, 1]
                    resolved = np.where(increasing[ties], codes[ties] + 10, -2)
                    meta = self._get(self.entry_meta[new])
                    codes[ties] = np.where(resolved == 0, meta[ties, 2], resolved)
        if accepted_ticks is not None:
            expected = np.fromiter(accepted_ticks, dtype=np.int64, count=self.nworld) + 1
            codes[(codes > 0) & (codes != expected)] = -4
        if np.any(codes <= 0):
            code = next(int(code) for code in codes if code <= 0)
            raise RuntimeError(
                {
                    -1: "TYX input state does not match its accepted world",
                    -2: "TYX clock did not perform one compensated device timestep",
                    -3: "MuJoCo TYX candidate contains nonfinite publication data",
                    -4: "TYX accepted entry metadata mismatch",
                    -5: "joint activation same-attempt field differs",
                }[code]
            )
        self._status_contains_ticks = True

    def download(self):
        # T3/T4 dispatch here through their fixed-tree base implementation.
        return TyxTreeDevice._download(self, accepted=False)

    def download_accepted(self, rows=None):
        """Read accepted outputs and entry inputs after preserving/restoring scratch."""
        if not self.solve_stages_entry:
            raise RuntimeError("resident receipt requires a smooth fixed tree")
        return self._download(accepted=True, rows=rows)

    def _download(self, *, accepted, rows=None):
        old = self.active
        target = old if accepted else 1 - old
        with self.runtime_scope():
            get = _row_reader(self, rows)
            motion = get(self.motion)
            result = {
                name: get(buffer)
                for name, buffer in (
                    ("q", self.q[target]),
                    ("v", self.v[target]),
                    ("time", self.time[target]),
                    ("qacc", self.acceleration),
                    ("integration_acc", self.integration_acc),
                    ("actuator", self.actuator),
                    ("constraint", self.constraint),
                    ("rows", self.rows),
                    ("status", self.status),
                    ("body_rotation", self.rotation),
                    ("jacobian_com", self.jacobian),
                    ("mass_matrix", self.mass),
                    ("bias", self.bias),
                    ("passive", self.passive),
                    ("applied", self.applied),
                    ("input_q", self.entry_q[old] if accepted else self.q[old]),
                    ("input_v", self.entry_v[old] if accepted else self.v[old]),
                    ("input_time", self.entry_clock[old] if accepted else self.time[old]),
                )
            }
            if self._status_contains_ticks:
                # Compact validation already checked every producer status. The
                # eager result schema exposes zero for each accepted world.
                result["status"].fill(0)
            if accepted:
                result["input_time"] = result["input_time"][:, :2]
                result["entry_meta"] = get(self.entry_meta[old])
            _actuator_device.download(self, result, old, target, accepted=accepted, read=get)
            if self.transmission_enabled:
                result["joint_transmission_fields"] = get(self.transmission_fields)
            result["body_position"] = motion[:, :, 0, :]
            result["body_com"] = motion[:, :, 5, :]
            result["smooth_acceleration"] = result["qacc"]
            return result
