"""FP32 execution and storage for the two PhyCore engines."""

import os
from contextlib import contextmanager
from dataclasses import fields, is_dataclass

import numpy as np


def _tyx_record(value, types):
    """Reuse the frontend's arrays, converting only dataclass wrappers."""
    if isinstance(value, tuple):
        return tuple(_tyx_record(item, types) for item in value)
    if is_dataclass(value) and type(value).__module__ in (
        "phymeo._multibody._src.types", "phycore_tyx._src.types"
    ):
        cls = getattr(types, type(value).__name__)
        return cls(**{f.name: _tyx_record(getattr(value, f.name), types) for f in fields(value)})
    return value


def bind_tyx_data(model, bank, types):
    """Bind compiled PHYMEO contact and tendon operations to their owning Data bank."""
    from functools import partial

    data = _tyx_record(bank, types)
    surface = getattr(model, "_surface_contacts", None)
    if surface is not None and bank.naconmax:
        data._surface_command = surface(model, bank)
    if getattr(model, "_cross_branch_armature", None) is not None:
        from .._multibody._src.smooth import tendon_armature

        data._tendon_mass = partial(tendon_armature, model, bank)
    if getattr(model, "_wrapped_armature_segments", None) is not None:
        from .._multibody import prepare_workspace
        from .._multibody._src.smooth import tendon
        from .._multibody._src.tendon_inertia import add_wrapped_bias

        prepare_workspace(model, bank)
        data._wrapped_tendon = partial(tendon, model, bank)
        data._wrapped_bias = partial(add_wrapped_bias, model, bank)
    return data


class TyxCudaExecution:
    """Run mujoco_tyx on the CUDA runtime's prepared model and transactional banks."""

    def __init__(self, uploaded, device, *, integrator, stream):
        from tyx.compat import warp as wp

        import mujoco_tyx
        from mujoco_tyx._src import solver_condition, types

        self._engine = mujoco_tyx
        self.model = _tyx_record(uploaded, types)
        self._disableflags = uploaded.opt.disableflags
        self._skip_zero_damping = (
            integrator == "euler" and not uploaded.dof_dampingpoly.numpy(stream=stream).any()
        )
        if self._skip_zero_damping:
            self.configure_damping(uploaded.dof_damping.numpy(stream=stream))
        self.banks = []
        self._plans = {}
        if solver_condition.conditional_api(wp) == "device_predicate":
            self.model._public_solver_condition = solver_condition.SolverCondition(device.ordinal)
        from mujoco_tyx._src import cuda_step_plan
        self._eager_plan_supported = cuda_step_plan.supports(self.model)

    def configure_damping(self, damping):
        from mujoco_tyx._src.types import DisableBit

        if self._skip_zero_damping:
            self.model.opt.disableflags = (
                self._disableflags if damping.any() else self._disableflags | DisableBit.EULERDAMP
            )

    @contextmanager
    def graph_options(self):
        # Captured graphs also serve later nonzero damping edits on the same arrays.
        flags = self.model.opt.disableflags
        self.model.opt.disableflags = self._disableflags
        try:
            yield
        finally:
            self.model.opt.disableflags = flags

    def add_bank(self, uploaded, bank):
        from mujoco_tyx._src import types

        self.banks.append(bind_tyx_data(uploaded, bank, types))

    def forward(self, index):
        self._engine.forward(self.model, self.banks[index])

    def step(self, index):
        import tyx
        from tyx.compat import warp as wp

        from mujoco_tyx._src import cuda_step_plan

        stream = wp.get_stream()
        if (not self._eager_plan_supported or not hasattr(tyx.Graph, "is_recording")
                or tyx.Graph.is_recording() or stream.is_capturing
                or self.banks[index].njmax == 0):
            self._engine.step(self.model, self.banks[index])
            return
        plan = self._plans.get(index)
        if plan is None or plan.stream is not stream or plan.flags != self.model.opt.disableflags:
            if plan is not None:
                plan.close()
            try:
                plan = cuda_step_plan.CudaStepPlan(self.model, self.banks[index], stream)
            except tyx.GraphCaptureError:
                # Recording a launch list submits no physics. A model with an
                # unrecordable operation can still execute the ordinary step.
                self._eager_plan_supported = False
                self.close()
                self._engine.step(self.model, self.banks[index])
                return
            self._plans[index] = plan
        plan.advance()

    def close(self):
        for plan in self._plans.values():
            plan.close()
        self._plans.clear()


class MultibodyOwner:
    """One transactional execution owner for Python and product consumers."""

    def __init__(self, template, device, nworld, payload, tyx, collect_contacts, fixed_loads, options, execution_mode):
        self.execution_mode = execution_mode
        binding = template.bind(nworld)
        if device == "cpu":
            self.runtime = binding.create_cpu_runtime(
                body_measurements=fixed_loads, use_cpu_cg_default=False, **options)
        else:
            if not tyx and payload is None:
                from .phycore_payload import PhyCorePayload

                manifest = os.environ.get("PHYMEO_PHYCORE_SOURCES")
                if not manifest:
                    raise ValueError("native CUDA requires payload= or PHYMEO_PHYCORE_SOURCES")
                payload = PhyCorePayload.from_sources(manifest, device=device)
            self.runtime = binding.create_phycore_runtime(
                payload=payload, device=device, use_mujoco_tyx=tyx,
                contact_observations=collect_contacts, body_measurements=fixed_loads, **options)
        try:
            self.storage = self.runtime.storage_binding()
            self._template = template
            self.runtime._bind_layout(template)
            self.fixed = None
        except BaseException:
            self.runtime.close()
            raise

    def fixed_sample(self, *, trial=False):
        if self.fixed is None:
            self.fixed = self._template.prepare_fixed_joint_wrenches(self.runtime)
            self.requests = [(frame.instance, frame.source_name, world)
                             for world in range(self.runtime.nworld)
                             for frame in self._template.fixed_joint_frames]
        out = np.empty((len(self.requests), 7), np.float32)
        self.fixed.read_into(self.requests, out, candidate=trial)
        if not np.all(out[:, 0] == 1):
            raise ValueError("invalid fixed-joint measurement")
        return out[:, 1:].reshape(self.runtime.nworld, len(self.fixed.frames), 6)

    def reset_selected(self, mask):
        self.runtime.reset(mask)

    def prepare_host_frame(self):
        """Called only after the solver has claimed synchronous state publication."""
        from ._phycore_validation import SynchronousFrame

        rt = self.runtime
        with rt._scope():
            rt._validation.frame = SynchronousFrame(rt._banks, rt._validation.flags, rt._device)
            return rt._validation.frame

    def read(self, name, *, trial=False):
        bank = self.runtime.observation_bank if trial else self.runtime.active_bank
        if name == "nefc":
            return self.runtime._banks[bank].nefc.numpy()
        view = self.storage.borrow(name, bank)
        return view.numpy(stream=self.storage.stream)

    def advance(self, effort, ctrl=None):
        rt = self.runtime
        try:
            # An unchanged open-loop packet is part of the accepted integration
            # bank. The fresh graph copies it and steps in one submission.
            if effort is None and ctrl is None:
                rt.enqueue_steps(1, execution_mode=self.execution_mode)
                rt.synchronize()
                return
            ticket = rt.begin_execution()
            self._enqueue(ticket, effort, ctrl)
            rt.commit_execution(ticket)
        finally:
            if rt.pending_execution is not None:
                rt.discard_execution(rt.pending_execution)

    def _enqueue(self, ticket, effort, ctrl):
        rt = self.runtime
        if ctrl is not None:
            if self.storage.fields["ctrl"].writable:
                self.storage.borrow("ctrl", rt.writable_bank, write=True).assign(ctrl, stream=self.storage.stream)
            else:
                first = rt._compilation.imported_actuator_offset
                self.storage.borrow("imported_ctrl", rt.writable_bank, write=True).assign(
                    np.ascontiguousarray(ctrl[:, first:]), stream=self.storage.stream)
        view = self.storage.borrow("qfrc_applied", rt.writable_bank, write=True)
        view.assign(effort, stream=self.storage.stream)
        rt.enqueue_step(ticket, execution_mode=self.execution_mode)

    def begin_trial(self):
        self.runtime.begin_execution()

    def advance_trial(self, effort, ctrl=None, *, last):
        """Keep the original ticket and vary the drive command at each physical step."""
        rt = self.runtime
        ticket = rt.pending_execution
        if rt.writable_bank is None:
            rt.prepare_command_update(ticket)
        self._enqueue(ticket, effort, ctrl)
        if last:
            rt.complete_execution(ticket)

    def commit_trial(self):
        self.runtime.accept_execution(self.runtime.pending_execution)

    def discard_trial(self):
        rt = self.runtime
        if rt.pending_execution is not None:
            rt.discard_execution(rt.pending_execution)

    def contacts(self):
        count = int(self.read("contact_count").item())
        if not count:
            return ()

        def prefix(name):
            view = self.storage.borrow(name, self.runtime.active_bank)
            return view.numpy(stream=self.storage.stream)[:count]

        return zip(prefix("contact_world").reshape(-1), prefix("contact_geom"), prefix("contact_position"), prefix("contact_wrench"), strict=True)

    def close(self):
        self.runtime.close()
