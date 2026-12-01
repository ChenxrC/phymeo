"""Shared Phymeo state and GPU transactions for TYX-backed MuJoCo solvers."""

import copy
import threading
from dataclasses import fields
from uuid import uuid4

import numpy as np

from ..core.articulation import (
    ArticulationInputs,
    ArticulationModel,
    ArticulationState,
    validate_articulation,
)
from ..core.capabilities import ProblemSignature, SolverCapabilities
from ..core.result import StepReport, StepResult

_HOST_LOCK = threading.RLock()
_STATE_FIELDS = tuple(f.name for f in fields(ArticulationState) if f.name != "model_key")
_INPUT_FIELDS = tuple(f.name for f in fields(ArticulationInputs) if f.name != "model_key")


class _MuJoCoGpuSolver:
    """Shared GPU state, stream and transaction handling for MuJoCo providers."""

    def __init__(
        self, mj_model, mj_data=None, *, nworld=1, cuda_graph=False, device="cuda:0",
        nconmax=None, njmax=None,
    ):
        import mujoco
        import tyx as tx

        if not isinstance(mj_model, mujoco.MjModel):
            raise TypeError("mj_model must be mujoco.MjModel")
        if not isinstance(cuda_graph, bool):
            raise ValueError("cuda_graph must be bool")
        if mj_model.nplugin or mj_model.nuserdata:
            raise ValueError("plugins and userdata need an explicit state contract")
        if mj_data is not None and not isinstance(mj_data, mujoco.MjData):
            raise TypeError("mj_data must be mujoco.MjData")
        if mj_data is not None and mj_data.model is not mj_model:
            raise ValueError("mj_data must belong to the supplied mj_model")
        for name in ("control", "passive", "sensor", "contactfilter", "act_dyn", "act_gain", "act_bias"):
            getter = getattr(mujoco, f"get_mjcb_{name}", None)
            if getter is not None and getter() is not None:
                raise ValueError("MuJoCo callbacks require an explicit transaction contract")
        selected = tx.get_device(device)
        if not selected.is_cuda:
            raise ValueError(f"{self._backend} requires a CUDA device")
        mjw, prepare = self._load_engine()
        host_model = copy.copy(mj_model)
        quaternion_starts = []
        for kind, adr in zip(host_model.jnt_type, host_model.jnt_qposadr, strict=True):
            if kind == mujoco.mjtJoint.mjJNT_FREE:
                quaternion_starts.append(int(adr) + 3)
            elif kind == mujoco.mjtJoint.mjJNT_BALL:
                quaternion_starts.append(int(adr))
        self.model = ArticulationModel(
            key=uuid4().hex, nworld=nworld, nq=host_model.nq, nv=host_model.nv,
            na=host_model.na, nu=host_model.nu, nbody=host_model.nbody,
            neq=host_model.neq, nmocap=host_model.nmocap, timestep=host_model.opt.timestep,
            quaternion_starts=tuple(quaternion_starts),
        )
        self._tx, self._mjw = tx, mjw
        self._device = selected
        self._graph = None
        self._device_execution = None
        self._device_observations = {}
        self._closed = False
        self._stream = tx.cuda_stream(device=selected.ordinal)
        try:
            with _HOST_LOCK, tx.use_device(selected), tx.use_stream(self._stream):
                self._device_model = mjw.put_model(host_model)
                seed = mujoco.MjData(host_model) if mj_data is None else mj_data
                self._data = mjw.put_data(
                    host_model, seed, nworld=nworld, nconmax=nconmax, njmax=njmax
                )
                # With constraints explicitly disabled, a zero-row workspace is
                # valid. Any reported row would still violate that contract.
                disabled = host_model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_CONSTRAINT
                self._constraint_rejection_count = (
                    1 if disabled and self._data.njmax == 0 else self._data.njmax
                )
                contact_disabled = host_model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_CONTACT
                self._contact_rejection_count = (
                    1 if contact_disabled and self._data.naconmax == 0 else self._data.naconmax
                )
                if not isinstance(self._data.qpos, tx.Array):
                    raise RuntimeError(f"{self._backend} requires a solver with TYX arrays")
                if any(getattr(self._device_model.callback, k, None) is not None
                       for k in ("control", "sensor", "contactfilter", "passive")):
                    raise ValueError("callbacks require an explicit transaction contract")
                self._initial = self._read_state()
                self._defaults = self._read_inputs()
                validate_articulation(self.model, self._initial, self._defaults, self.model.timestep)
                # Prepare and JIT/warm up outside capture. Warmup must never consume
                # a caller-visible time step or leave hidden warm-start history.
                if prepare is not None:
                    prepare(self._device_model, self._data)
                mjw.step(self._device_model, self._data)
                self._stream.synchronize()
                self._write(self._initial, _STATE_FIELDS)
                self._write(self._defaults, _INPUT_FIELDS)
                if cuda_graph:
                    graph = tx.Graph(stream=self._stream, mode="cuda_stream")
                    try:
                        with graph:
                            mjw.step(self._device_model, self._data)
                    except BaseException:
                        graph.destroy()
                        raise
                    self._graph = graph
                    if graph.backend != "cuda":
                        raise RuntimeError("native CUDA Graph was not produced")
                self._stream.synchronize()
        except BaseException:
            self.close()
            raise

    @property
    def capabilities(self):
        return SolverCapabilities(
            backend=self._backend, dtypes=frozenset({"float32"}),
            features=frozenset({"articulations", "contacts", "actuation", "batched_worlds"}),
            state_kind="articulations",
        )

    def problem_signature(self):
        # This experimental adapter only permits fallback on the exact prepared model.
        return ProblemSignature(semantics=f"{self._signature}:{self.model.key}")

    @property
    def graph_backend(self):
        if self._device_execution is not None:
            return self._device_execution.graph.backend
        return None if self._graph is None else self._graph.backend

    def initial_state(self):
        return self._initial.copy()

    def default_inputs(self):
        return self._defaults.copy()

    def device_state(self):
        """Live GPU state; asynchronous stepping through the ordinary Stepper.

        Creates/captures the resident transaction once. Call readback() explicitly
        for a host snapshot, or checkpoint() for an independent device snapshot.
        """
        if self._closed:
            raise RuntimeError(f"{self._backend} solver is closed")
        if self._device_execution is None:
            from .mujoco_tyx_device import MuJoCoTyxDeviceExecution

            with _HOST_LOCK, self._tx.use_device(self._device), self._tx.use_stream(self._stream):
                self._write(self._initial, _STATE_FIELDS)
                self._write(self._defaults, _INPUT_FIELDS)
                self._device_execution = MuJoCoTyxDeviceExecution(self)
        return self._device_execution.state

    def device_inputs(self):
        """GPU control buffers, ordered using device_state().stream."""
        self.device_state()
        return self._device_execution.inputs

    def step_device(self, model, state, inputs, dt):
        if self._device_execution is None:
            raise ValueError("create the solver's device state before device stepping")
        return self._device_execution.submit(model, state, inputs, dt)

    def step_device_frame(self, model, state, inputs, dt, *, substeps):
        if self._device_execution is None:
            raise ValueError("create the solver's device state before device stepping")
        return self._device_execution.submit(model, state, inputs, dt, substeps=substeps)

    def device_observations(self, *fields):
        """Owned GPU forward fields, refreshed explicitly at current live state.

        Preparation performs compilation/capture once. Subsequent refresh()
        calls submit an existing Graph without transfers or integration.
        """
        from .mujoco_tyx_observations import MuJoCoTyxObservations

        self.device_state()
        key = tuple(fields)
        if key not in self._device_observations or self._device_observations[key]._closed:
            self._device_observations[key] = MuJoCoTyxObservations(self._device_execution, key)
        return self._device_observations[key]

    def _read_state(self):
        return ArticulationState(
            model_key=self.model.key,
            **{name: getattr(self._data, name).numpy() for name in _STATE_FIELDS},
        )

    def _read_inputs(self):
        return ArticulationInputs(
            model_key=self.model.key,
            **{name: getattr(self._data, name).numpy() for name in _INPUT_FIELDS},
        )

    def _write(self, value, names):
        for name in names:
            target = getattr(self._data, name)
            if target.size:
                target.assign(getattr(value, name))

    def step(self, model, state_in, inputs, dt):
        if self._closed:
            raise RuntimeError(f"{self._backend} solver is closed")
        if model != self.model:
            raise ValueError("model differs from this solver's prepared model")
        state, inputs, _ = validate_articulation(model, state_in, inputs, dt)
        tx = self._tx
        with _HOST_LOCK, tx.use_device(self._device), tx.use_stream(self._stream):
            # Restore all integration history and all time-varying inputs before
            # every attempt. A previous rejected candidate cannot affect this one.
            self._write(state, _STATE_FIELDS)
            self._write(inputs, _INPUT_FIELDS)
            if self._graph is None:
                self._mjw.step(self._device_model, self._data)
            else:
                self._graph.replay()
            self._stream.synchronize()
            iterations = int(np.max(self._data.solver_niter.numpy(), initial=0))
            contacts = int(self._data.nacon.numpy()[0])
            constraints = int(np.max(self._data.nefc.numpy(), initial=0))
            if contacts >= self._contact_rejection_count or constraints >= self._constraint_rejection_count:
                return StepResult(state, StepReport(
                    accepted=False, iterations=iterations, max_residual=None,
                    max_constraint_error=None, validation_scope="structural",
                    reason="contact/constraint capacity reached; increase capacity",
                    backend=self.capabilities.backend,
                ))
            try:
                candidate = self._read_state()
            except ValueError as error:
                return StepResult(state, StepReport(
                    accepted=False, reason=f"invalid GPU state: {error}",
                    backend=self.capabilities.backend,
                ))
        return StepResult(candidate, StepReport(
            accepted=True, iterations=iterations, max_residual=None,
            max_constraint_error=None, validation_scope="structural",
            backend=self.capabilities.backend,
        ))

    def close(self):
        """Release this adapter's Graph/stream, never globally flush another solver.

        Legacy native Host caches retain their own resources for process lifetime.
        They have no per-instance release API in the tested installed build.
        """
        if self._closed:
            return
        with _HOST_LOCK:
            self._stream.synchronize()
            for observations in self._device_observations.values():
                observations.close()
            if self._device_execution is not None:
                self._device_execution.close()
            if self._graph is not None:
                self._graph.destroy()
                self._graph = None
            self._stream.destroy()
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
