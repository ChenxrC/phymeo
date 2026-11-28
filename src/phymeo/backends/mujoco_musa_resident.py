"""Exclusive device-resident training on the admitted MuJoCo TYX MUSA solvers."""

import numpy as np

from ..training.resident_stepper import PhysicsStepFailure


class _BankView:
    """A generation-bound borrow. Tensor transfers copy; no solver pointer escapes."""

    def __init__(self, session, buffer, *, writable=False):
        self._session = session
        self._buffer = buffer
        self._generation = session._generation
        self._writable = writable
        self.shape, self.dtype = buffer.shape, buffer.dtype

    def _live(self):
        self._session._check()
        if self._generation != self._session._generation:
            raise RuntimeError("MUSA resident view expired; request the current buffers")
        return self._buffer

    def copy_to_torch(self, out, *, stream=None):
        with self._session._owner._lock:
            return self._live().copy_to_torch(out, stream=stream)

    def to_torch(self, *, stream=None):
        with self._session._owner._lock:
            return self._live().to_torch(stream=stream)

    def to_numpy(self):
        """Explicit host observation for auditing. Counted separately from solver status."""
        with self._session._owner._lock:
            value = self._live().to_numpy()
            self._session._explicit_readback += value.nbytes
            return value

    def copy_from_torch(self, tensor, *, stream=None):
        with self._session._owner._lock:
            buffer = self._live()
            if not self._writable:
                raise TypeError("only the resident ctrl buffer is writable")
            return buffer.copy_from_torch(tensor, stream=stream)


class MusaResidentSession:
    """One model, fixed ordered world rows, native FP32 coordinates and motors.

    ``buffers()`` gives qpos [world,max(8,nq)], qvel [world,max(8,nv)], ctrl
    [world,nu], and time [world,2]. Time is the compensated pair sum-error.
    Only the native nq/nv columns are state. After a successful step, tree
    solvers also expose ``entry_bias`` [world,max(8,nv)] at the *input* pose.
    Each step/reset invalidates all previous views. Callers may retain owned
    Torch copies and may hold a motor control for multiple steps. Optional
    qfrc_applied is caller-owned generalized force at the step input in native
    DOF order (N for slides and N m for hinges). It is consumed for one attempt.
    Omission selects zero. Cartesian external body loads remain zero.

    The solver synchronizes before each all-world commit. The automatic D2H
    is one int32 status per world. Reset copies the saved session-entry pose,
    velocity, compensated clock and zero motor command wholly on device.
    """

    def __init__(self, owner):
        self._owner = owner
        self._device = owner._device
        self.world_keys = owner.world_keys
        self.nq, self.nv, self.nu = map(int, (owner._model.nq, owner._model.nv, owner._model.nu))
        self.timestep = owner.timestep
        self._generation = self._steps = self._resets = self._failures = 0
        self._status_readback = self._explicit_readback = 0
        self._ticks = 0
        self._bias_valid = False
        self._mask_work = None
        self._mask_history = None
        self._has_isolated = False
        self._masked_steps = self._inactive_rows = self._accepted_rows = 0
        self._isolated_status5_rows = self._isolated_status7_rows = 0
        self._force_source = self._force_invalid = None
        self._force_dirty = False
        self._force_submissions = 0

    def _check(self):
        if getattr(self._owner, "_musa_resident_owner", None) is not self:
            raise RuntimeError("MUSA resident session is no longer active")

    def _start(self):
        with self._owner._lock:
            self._check()
            device = self._device
            from .mujoco_tyx._control_kernels import check_resident_ctrl

            self._check_ctrl = check_resident_ctrl
            self._applied = device.applied_input if hasattr(device, "applied_input") else device.applied
            for target in (device.controls, self._applied, device.body_force):
                target.copy_from(np.zeros(target.shape, target.dtype))
            # These four training-workspace allocations belong to the same
            # MusaRuntime and are released by it with the solver. The solver's
            # physical array manifest excludes external task workspaces.
            self._initial = []
            for source in (device.q[device.active], device.v[device.active],
                           device.time[device.active], device.controls):
                backup = device.runtime.empty(source.shape, source.dtype)
                backup.copy_from_device(source)
                self._initial.append(backup)

    def buffers(self):
        with self._owner._lock:
            self._check()
            d = self._device
            views = dict(qpos=_BankView(self, d.q[d.active]), qvel=_BankView(self, d.v[d.active]),
                         time=_BankView(self, d.time[d.active]), ctrl=_BankView(self, d.controls, writable=True))
            if self._bias_valid and hasattr(d, "bias"):
                views["entry_bias"] = _BankView(self, d.bias)
            return views

    def contact_buffers(self):
        """Read the most recently accepted mixed-constraint solve at its input pose.

        The leading count masks inactive contact rows. The map selects the
        compiled slot supplying the geom IDs and frame. Wrenches act on geom2
        in that frame. Device views expire on the next step or reset.
        """
        with self._owner._lock:
            self._check()
            if not self._bias_valid:
                raise RuntimeError("resident contact observations require an accepted step")
            d = self._device
            if not hasattr(d, "contact_wrench") or getattr(d.plan, "area_friction_laws", ()):
                raise NotImplementedError("resident contact observations require native mixed constraint rows")
            if not hasattr(self, "_contact_slots"):
                ids = np.asarray(d.plan.slot_ids[:d.plan.nslot], dtype=np.int32)
                self._contact_slots = np.frombuffer(ids.tobytes(), dtype=np.int32).reshape(ids.shape)
            return dict(counts=_BankView(self, d.constraint_counts), contact_map=_BankView(self, d.contact_map),
                        contact_wrench=_BankView(self, d.contact_wrench), normal_rows=_BankView(self, d.normal_rows),
                        slot_ids=self._contact_slots)

    def _stage_qfrc(self, tensor, mask=None):
        """Populate the exact solver input; avoid any load work for a zero-only session."""
        if tensor is None and not self._force_dirty:
            return
        from .mujoco_tyx._control_kernels import stage_resident_qfrc

        d = self._device
        if tensor is not None:
            import torch

            if (not isinstance(tensor, torch.Tensor) or tensor.shape != (d.nworld, self.nv)
                    or tensor.dtype != torch.float32 or tensor.device.type != "musa"
                    or tensor.device.index != d.controls.device_index or not tensor.is_contiguous()):
                raise ValueError("qfrc_applied requires contiguous float32 [world,nv] on the resident MUSA device")
            if self._force_source is None:
                self._force_source = d.runtime.empty((d.nworld, self.nv), np.float32)
            if self._force_invalid is None:
                self._force_invalid = d.runtime.empty((d.nworld,), np.int32)
            self._force_source.copy_from_torch(tensor)
            self._force_submissions += 1
            self._force_dirty = True
        d.launch_kernel(stage_resident_qfrc, d.nworld, self.nv, self._applied.shape[1],
                        int(tensor is not None), int(mask is not None),
                        d.status if mask is None else mask, self._force_source, self._applied, self._force_invalid)
        d.counts["completed_kernels"] += 1
        self._force_dirty = tensor is not None

    def _check_qfrc(self):
        if self._force_dirty:
            from .mujoco_tyx._control_kernels import reject_invalid_qfrc

            d = self._device
            d.launch_kernel(reject_invalid_qfrc, d.nworld, self._force_invalid, d.status)
            d.counts["completed_kernels"] += 1

    def step(self, *, qfrc_applied=None):
        """Publish one all-world step with optional float32 MUSA [world,nv] generalized forces."""
        with self._owner._lock:
            self._check()
            if self._has_isolated:
                raise RuntimeError("continue the masked episode or reset before an all-world step")
            if self._ticks >= np.iinfo(np.int32).max:
                raise OverflowError("resident logical tick exceeds i32")
            self._generation += 1
            self._bias_valid = False
            d = self._device
            try:
                # Pass the actual resident control/input banks. Their identity
                # suppresses staging only on MUSA, across admitted solver types.
                self._stage_qfrc(qfrc_applied)
                d.advance(d.controls, self._applied, d.body_force)
                d.launch_kernel(self._check_ctrl, d.nworld, self.nu, d.controls, d.status)
                self._check_qfrc()
                status = d._get(d.status)
                d.counts["completed_kernels"] += 1
                self._status_readback += status.nbytes
                if np.any(status):
                    rejected = {key: int(code) for key, code in zip(self.world_keys, status) if code}
                    raise ValueError(f"per-world TYX solver status: {rejected}")
            except Exception as error:
                self._failures += 1
                raise PhysicsStepFailure(
                    f"MUSA resident candidate rejected before publication: {error}",
                    accepted_worlds=dict.fromkeys(self.world_keys, False),
                ) from error
            d.publish()
            self._steps += 1
            self._accepted_rows += d.nworld
            self._ticks += 1
            self._bias_valid = True
            return self.buffers()

    def step_masked(self, active, *, qfrc_applied=None):
        """Publish only accepted, active worlds of a native mixed-constraint MUSA model.

        The boolean Torch mask is in world_keys order on this MUSA device.
        Returns (fresh views, owned CPU int32 codes): 0 advanced, 5 mixed
        numerical rejection, 7 mixed KKT iteration budget exhausted, -1
        paused or previously isolated. An optional float32 MUSA [world,nv]
        qfrc_applied is applied only to active, unretired rows in this attempt.
        Invalid active forces abort the batch. Both 5 and 7 retire the world until
        reset. Use codes == 0 for valid transitions, entry_bias
        and contacts. Others retain q/v/time and expose zero load/bias and
        zero motor commands. The underlying kernel still computes candidate
        dynamics for all rows. Unrecognized codes or device errors abort the
        complete attempt before publication. A full session reset clears isolation.
        """
        import torch

        from .mujoco_tyx import _resident_mask_kernels as gates

        with self._owner._lock:
            self._check()
            d = self._device
            if (not hasattr(d, "constraint_solve") or not hasattr(d, "contact_wrench")
                    or hasattr(d.plan, "area_pair_names")):
                raise NotImplementedError("masked publication requires native mixed constraint rows")
            if (not isinstance(active, torch.Tensor) or active.shape != (d.nworld,)
                    or active.dtype != torch.bool or active.device.type != "musa"
                    or active.device.index != d.controls.device_index):
                raise ValueError("expected a boolean [world] Torch mask on the resident MUSA device")
            if self._ticks >= np.iinfo(np.int32).max:
                raise OverflowError("resident logical tick exceeds i32")
            if self._mask_work is None:
                self._mask_saved_ctrl = d.runtime.empty(d.controls.shape, np.float32)
                self._mask_work = tuple(d.runtime.empty((d.nworld,), np.int32) for _ in range(3))
            mask, *history = self._mask_work
            prior = 0 if self._mask_history is None else self._mask_history
            has_history = int(self._mask_history is not None)
            old, new = d.active, 1-d.active
            self._generation += 1
            self._bias_valid = False
            prepared = False
            try:
                mask.copy_from_torch(active.to(torch.int32).contiguous())
                d.launch_kernel(gates.prepare, d.nworld, self.nu, has_history, mask, history[prior], d.controls,
                                self._mask_saved_ctrl)
                prepared = True
                self._stage_qfrc(qfrc_applied, mask)
                d.advance(d.controls, self._applied, d.body_force)
                self._check_qfrc()
                d.launch_kernel(
                    gates.finish, d.nworld, self.nu, d.q[old].shape[1], d.v[old].shape[1],
                    d.contact_map.shape[1], d.normal_rows.shape[1], has_history, mask, history[prior],
                    history[1-prior], d.status, d.controls, d.q[old], d.v[old], d.time[old],
                    d.q[new], d.v[new], d.time[new], d.bias, d.constraint_counts, d.contact_map,
                    d.contact_wrench, d.normal_rows,
                )
                codes = d._get(d.status)
                d.counts["completed_kernels"] += 2
                self._status_readback += codes.nbytes
                fatal = (codes != 0) & (codes != 5) & (codes != 7) & (codes != -1)
                if np.any(fatal):
                    rejected = {k:int(c) for k,c in zip(self.world_keys, codes, strict=True) if c not in (-1, 0, 5, 7)}
                    raise ValueError(f"unhandled per-world TYX solver status: {rejected}")
            except Exception as error:
                self._failures += 1
                if prepared:
                    try:
                        d.controls.copy_from_device(self._mask_saved_ctrl)
                    except Exception as restore_error:
                        raise PhysicsStepFailure(
                            f"MUSA masked step aborted: {error}; held control restore failed: {restore_error}",
                            accepted_worlds=dict.fromkeys(self.world_keys, False),
                        ) from restore_error
                raise PhysicsStepFailure(
                    f"MUSA masked candidate rejected before publication: {error}",
                    accepted_worlds=dict.fromkeys(self.world_keys, False),
                ) from error
            d.publish()
            self._mask_history = 1-prior
            rejected = int(np.count_nonzero(codes == 5))
            exhausted = int(np.count_nonzero(codes == 7))
            self._has_isolated = self._has_isolated or bool(rejected + exhausted)
            self._isolated_status5_rows += rejected
            self._isolated_status7_rows += exhausted
            self._inactive_rows += int(np.count_nonzero(codes == -1))
            self._accepted_rows += int(np.count_nonzero(codes == 0))
            self._masked_steps += 1
            self._steps += 1
            self._ticks += 1
            self._bias_valid = True
            return self.buffers(), codes.copy()

    def reset(self):
        """Restore all rows to their session-entry states, keeping the compiled owner."""
        with self._owner._lock:
            self._check()
            self._generation += 1
            self._bias_valid = False
            d = self._device
            self._stage_qfrc(None)
            target = 1 - d.active
            destinations = (d.q[target], d.v[target], d.time[target], d.controls)
            for destination, source in zip(destinations, self._initial, strict=True):
                destination.copy_from_device(source)
            d.publish()
            self._ticks = 0
            self._mask_history = None
            self._has_isolated = False
            self._resets += 1
            return self.buffers()

    def report(self):
        """Cumulative hardware transport counters and session-specific readback accounting."""
        with self._owner._lock:
            self._check()
            report = self._device.runtime.report()
            report.update(world_keys=list(self.world_keys), active_bank=self._device.active,
                          resident_steps=self._steps, accepted_world_steps=self._accepted_rows,
                          masked_steps=self._masked_steps,
                          isolated_world_steps=self._isolated_status5_rows + self._isolated_status7_rows,
                          isolated_status5_world_steps=self._isolated_status5_rows,
                          isolated_status7_world_steps=self._isolated_status7_rows,
                          inactive_world_steps=self._inactive_rows,
                          masked_workspace_bytes=(0 if self._mask_work is None else
                                                  sum(x.nbytes for x in self._mask_work)+self._mask_saved_ctrl.nbytes),
                          failed_batches=self._failures, resident_resets=self._resets,
                          episode_steps=self._ticks, status_downloaded_bytes=self._status_readback,
                          qfrc_applied_source="caller-native-dof-order-one-attempt-zero-if-omitted",
                          qfrc_applied_submissions=self._force_submissions,
                          qfrc_applied_workspace_bytes=sum(x.nbytes for x in (self._force_source, self._force_invalid)
                                                           if x is not None),
                          explicit_readback_bytes=self._explicit_readback,
                          reset_storage_bytes=sum(buffer.nbytes for buffer in self._initial))
            return report
