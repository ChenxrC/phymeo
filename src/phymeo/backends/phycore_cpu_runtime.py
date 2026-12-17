"""Synchronous native PhyCore execution over two persistent CPU banks."""

from contextlib import ExitStack, contextmanager
from dataclasses import fields
from threading import RLock

import numpy as np

from ..builders.primitive_phycore import PrimitiveCompilation
from ..builders.scalar_phycore import ScalarCompilation
from ..core.capabilities import Capabilities
from ._phycore_aot import prepare as prepare_native_programs
from ._phycore_binding import bind_storage
from ._phycore_bodies import PreparedBodyObservations
from ._phycore_contacts import PreparedContacts
from ._phycore_controls import PreparedControls
from ._phycore_environment import (
    access_gravity,
    bind_solver_options,
    bind_world_gravity,
    jacobian_layout,
    solver_options_readback,
)
from ._phycore_reset import PreparedReset
from ._phycore_tendon_states import (
    TENDON_OBSERVATIONS,
    prepare_tendon_force,
    sample_tendon_force,
    tendon_states,
)
from ._phycore_validation import capacity_failure, compile_joint_velocity_limits
from .phycore_batch import PhyCoreBatchExecution
from .phycore_initial import INTEGRATION_FIELDS, _equality_rows, initial_body_wrench_array
from .phycore_runtime import OBSERVATION_FIELDS, PhyCoreInputError, _positive


@contextmanager
def _cpu_scope():
    import tyx as tx
    from tyx.compat import warp as wp

    with tx.use_device("cpu"), wp.use_cpu_mode("cpu_llvm"):
        yield


class PhyCoreCpuRuntime(PhyCoreBatchExecution):
    """Own CPU physics and publish only completed candidates."""

    body_observation_contract_version = 1
    contact_observation_contract_version = 1
    capabilities = Capabilities(substepping=True, trial_step=True, rollback=True, reset=True)

    configuration_readback_contract_version = 1
    capacity_info_contract_version = 1
    scalar_drive_parameter_contract_version = 1
    supports_scalar_passive_damping_updates = True
    scalar_joint_parameter_contract_version = 1
    scalar_drive_command_contract_version = 1
    body_wrench_contract_version = 1
    initial_body_wrench_contract_version = 1
    body_measurement_contract_version = 1
    site_measurement_contract_version = 1
    site_magnetic_measurement_contract_version = 1
    substep_pd_contract_version = 1
    prepared_ray_contract_version = 1
    prepared_ray_capacity_rows = True
    step_graph_ready = False

    def __init__(self, compilation, *, nworld, nconmax=64, njmax=256,
                 scalar_controls=(), follower_drives=(), body_measurements=False, substep_pd=None,
                 joint_velocity_limit_scale=None, body_wrench_lifetime="persistent",
                 initial_body_wrenches=None, use_cpu_cg_default=True):
        import tyx as tx

        from mujoco_tyx._src.types import EqType, GeomType

        from .._multibody import primitive

        if not isinstance(compilation, (PrimitiveCompilation, ScalarCompilation)):
            raise TypeError("PhyCore CPU requires autonomous model compilation")
        if type(body_measurements) is not bool:
            raise TypeError("body_measurements must be bool")
        if body_wrench_lifetime not in ("persistent", "one_substep"):
            raise ValueError("body_wrench_lifetime requires persistent or one_substep")
        self._body_wrench_lifetime = body_wrench_lifetime
        if compilation.integrator not in {"euler", "rk4", "implicitfast"}:
            raise NotImplementedError("PhyCore CPU requires Euler, RK4 or implicitfast integration")
        if (scalar_controls and not getattr(compilation, "joints", ())
                or follower_drives and not scalar_controls):
            raise ValueError("PhyCore CPU follower drives require managed scalar controls")
        if substep_pd is not None and not (
            isinstance(compilation, ScalarCompilation) or getattr(compilation, "managed_indices", ())
        ):
            raise NotImplementedError("substep_pd requires compiled scalar drives")
        statics = compilation.statics if isinstance(compilation, PrimitiveCompilation) else compilation.static_shapes
        if (any(shape.kind == "triangle_mesh" for shape in statics)
                and getattr(primitive, "CPU_TRIANGLE_SURFACE_INPUT_CONTRACT", None) != 1):
            raise NotImplementedError("PhyCore CPU finite triangle surface input contract v1 is required")
        self.nworld = _positive(nworld, "nworld")
        self.nconmax = _positive(nconmax, "nconmax")
        self.njmax = _positive(njmax, "njmax")
        capacity = dict(nworld=self.nworld, nconmax=self.nconmax, njmax=self.njmax)
        self._timestep, self._gravity = compilation.timestep, compilation.gravity
        self._tx = tx
        self._cpu_execution_scope = _cpu_scope
        self._stream = None
        self._actuator_control_uploads = {}
        self._imported_controls_finite = None
        self._compilation = compilation
        self._autonomous_drive_parameters = None
        self._drive_parameter_updates = self._drive_parameter_rollbacks = 0
        self._drive_parameter_upload_bytes = 0
        self._lock = RLock()
        self._active = 0
        self._generation = 1
        self._ticket = None
        self._phase = None
        self._closed = self._closing = False
        self._controls_binding = None
        self._free_body_updates = None
        self._body_measurements = None
        self._substep_pd = None
        self._site_measurements = []
        self._ray_queries = []
        self._velocity_limits = compile_joint_velocity_limits(
            compilation, joint_velocity_limit_scale, scalar=isinstance(compilation, ScalarCompilation)
        )

        with self._cpu_execution_scope(), ExitStack() as pending_plans:
            self.kernel_execution = prepare_native_programs("cpu")
            self._cpu_aux_mode = "cpu_cpp" if self.kernel_execution == "aot" else "cpu_llvm"
            model = compilation.upload_model(primitive)
            bind_world_gravity(model, compilation, self.nworld)
            supported = {GeomType.PLANE, GeomType.SPHERE, GeomType.BOX, GeomType.ELLIPSOID,
                         GeomType.CAPSULE, GeomType.CYLINDER, GeomType.MESH, GeomType.HFIELD}
            if set(model.geom_type.host_view()) - supported:
                raise NotImplementedError("PhyCore CPU contact requires primitive or convex mesh geometry")
            if set(model.eq_type.host_view()) - {EqType.JOINT, EqType.WELD, EqType.CONNECT, EqType.TENDON}:
                raise NotImplementedError("PhyCore CPU requires supported joint, body or tendon equalities")
            model.opt.ls_parallel = True
            bind_solver_options(model, compilation.solver_options, cpu=use_cpu_cg_default)
            model.opt.graph_conditional = False
            self._model = model
            self._banks = tuple(compilation.create_initial_bank(primitive, model, **capacity) for _ in range(2))
            if initial_body_wrenches is not None:
                commands = initial_body_wrench_array(
                    initial_body_wrenches, nworld=self.nworld, nbody=model.nbody,
                    lifetime=self._body_wrench_lifetime,
                )
                for bank in self._banks:
                    bank.xfrc_applied.view(tx.f32).flatten().assign(commands)
            from ._phycore_actuators import prepare_imported_actuator_controls

            prepare_imported_actuator_controls(self, None)
            self._counts = tuple(
                (bank.nacon.host_view(), bank.ncollision.host_view(), bank.nefc.host_view())
                for bank in self._banks
            )
            activation_fields = ("act",) if model.na else ()
            self._checked_fields = tuple(
                (tuple(getattr(bank, name).host_view() for bank in self._banks),
                 np.empty(getattr(self._banks[0], name).host_view().shape, dtype=bool))
                for name in ("qpos", "qvel", "time", "ctrl", "qfrc_applied", "xfrc_applied",
                             *activation_fields, "qacc")
            )
            if self._velocity_limits is not None:
                offset = compilation.scalar_offsets[2]
                stop = offset + len(self._velocity_limits)
                self._guarded_velocities = tuple(bank.qvel.host_view()[:, offset:stop] for bank in self._banks)
                self._velocity_magnitudes = np.empty_like(self._guarded_velocities[0])
                self._velocity_exceeded = np.empty_like(self._velocity_magnitudes, dtype=bool)
            self._flags = tx.zeros(1, tx.i32, device="cpu")
            self._flag_value = self._flags.host_view()
            if scalar_controls:
                self._controls_binding = PreparedControls()
                self._controls_binding.initialize(
                    scalar_controls, self._banks, model.nu, [1.] * len(compilation.joints),
                    [[0., -row.kp, -row.kd] for row in compilation.joints],
                    self.nworld, "cpu", self._flags, followers=follower_drives,
                    joints=compilation.joints,
                )
                self._controls_binding.prepare(None)
            if substep_pd is not None:
                from ._phycore_substep_control import PreparedSubstepPD

                self._substep_pd = PreparedSubstepPD(
                    compilation, self._banks, self._controls_binding, substep_pd,
                    "cpu", self._flags,
                    mode=self._cpu_aux_mode,
                )
                self._substep_pd.prepare(None)
            import mujoco_tyx
            from mujoco_tyx._src import cpu_step_plan, types

            from ._phycore_owners import _tyx_record, bind_tyx_data

            # Both record types reference the same TYX arrays. The product banks
            # remain the owners of inputs, accepted observations, and reset data.
            self._solver_model = _tyx_record(model, types)
            self._refresh_euler_damping()
            self._solver_banks = tuple(bind_tyx_data(model, bank, types) for bank in self._banks)
            self._forward, self._step = mujoco_tyx.forward, mujoco_tyx.step
            for index, bank in enumerate(self._banks):
                self._forward(self._solver_model, self._solver_banks[index])
                prepare_tendon_force(model, bank, None, cpu_mode=self._cpu_aux_mode)
                self._validate(index)
            self._observation_fields = (*OBSERVATION_FIELDS, *TENDON_OBSERVATIONS) if model.ntendon else OBSERVATION_FIELDS
            self._reset = PreparedReset(self._banks, self.nworld, "cpu", self._observation_fields)
            self._reset.prepare(None)
            self._cpu_step_plans = []
            if self._solver_banks[0].njmax and cpu_step_plan.supports(self._solver_model):
                try:
                    for bank in self._solver_banks:
                        plan = cpu_step_plan.CpuStepPlan(self._solver_model, bank)
                        pending_plans.callback(plan.close)
                        self._cpu_step_plans.append(plan)
                except tx.CpuLaunchBatchError:
                    # A kernel without a prepared CPU binding can still execute eagerly.
                    pending_plans.close()
                    self._cpu_step_plans.clear()
            prepare_cpu = bool(self._cpu_step_plans)
            self._bodies = PreparedBodyObservations(model, self._banks, "cpu")
            self._bodies.prepare(None, self._reset.all_mask, prepare_cpu=prepare_cpu)
            self._finite_observations = tuple(
                (tuple(bank[name].host_view() for bank in self._bodies.banks),
                 np.empty(self._bodies.banks[0][name].shape, dtype=bool))
                for name in self._bodies.field_names
            )
            if model.ntendon:
                self._finite_observations += tuple(
                    (tuple(getattr(bank, name).host_view() for bank in self._banks),
                     np.empty(getattr(self._banks[0], name).shape, dtype=bool))
                    for name in TENDON_OBSERVATIONS
                )
            self._contacts = PreparedContacts(model, self._banks, "cpu", self._flags)
            self._contacts.prepare(None, self._reset.all_mask)
            if body_measurements:
                from ._phycore_measurements import PreparedMeasurements

                self._body_measurements = PreparedMeasurements(
                    model, self._banks, "cpu", self._flags,
                    mode=self._cpu_aux_mode,
                )
                self._body_measurements.prepare(None, self._reset.all_mask, prepare_cpu=prepare_cpu)
            self._validate(0)
            self._validate(1)
            self._validate_observations(0)
            self._validate_observations(1)
            from ._phycore_parameters import PreparedBodyParameters

            self._body_parameters = PreparedBodyParameters(
                model,
                model.body_inertia.view(tx.f32).host_view()[0],
                model.body_iquat.view(tx.f32).host_view()[0],
                "cpu",
            )
            self._body_parameters.prepare(None)
            self._storage = bind_storage(
                self, self._banks, None, "cpu", self._generation,
                controls=self._controls_binding, bodies=self._bodies, contacts=self._contacts,
                validation=self._flags, measurements=self._body_measurements,
                parameters=self._body_parameters,
            )
            pending_plans.pop_all()

    @contextmanager
    def _scope(self):
        with self._lock, self._cpu_execution_scope():
            if self._closed or self._closing:
                raise RuntimeError("PhyCore CPU runtime is closed or closing")
            yield

    def _validate(self, index, *, outputs=True):
        if outputs:
            bank = self._banks[index]
            contacts, pairs, rows = self._counts[index]
            peak_rows = rows.max()
            if (not 0 <= contacts[0] <= bank.naconmax or not 0 <= pairs[0] <= bank.naconmax
                    or rows.min() < 0 or peak_rows > bank.njmax):
                raise capacity_failure((contacts[0], pairs[0], peak_rows), bank.naconmax, bank.njmax)
            if self._flag_value[0]:
                raise RuntimeError("PhyCore CPU contact validation failed")
        checked = self._checked_fields if outputs else self._checked_fields[:-1]
        for arrays, scratch in checked:
            if not np.isfinite(arrays[index], out=scratch).all():
                raise RuntimeError("non-finite PhyCore CPU state or input")

    def _validate_joint_velocity(self, index):
        np.abs(self._guarded_velocities[index], out=self._velocity_magnitudes)
        np.greater(self._velocity_magnitudes, self._velocity_limits, out=self._velocity_exceeded)
        if self._velocity_exceeded.any():
            raise RuntimeError("joint velocity limit exceeded; PhyCore candidate not published")

    def _validate_observations(self, index):
        for arrays, scratch in self._finite_observations:
            if not np.isfinite(arrays[index], out=scratch).all():
                raise RuntimeError("non-finite PhyCore CPU body observation")

    @property
    def storage_generation(self):
        return self._generation

    @property
    def writable_bank(self):
        return 1 - self._active if self._phase == "prepared" else None

    @property
    def pending_execution(self):
        return self._ticket

    @property
    def active_bank(self):
        return self._active

    @property
    def observation_bank(self):
        if self._ticket is None:
            return self._active
        if self._phase not in ("enqueued", "completed"):
            raise RuntimeError("observations require an enqueued or accepted execution")
        return self._ticket[1]

    def prepare_command_update(self, ticket):
        """Continue on the unpublished bank without recopying the accepted state."""
        with self._scope():
            self._require_ticket(ticket)
            if self._phase not in ("prepared", "enqueued"):
                raise ValueError("command continuation requires prepared/enqueued execution")
            self._phase = "prepared"

    def read_geom_contact(self, geom):
        """Read compiled contact values by native geometry index."""
        from ._phycore_contact_config import read_geom_contact

        with self._scope():
            return read_geom_contact(self._model, geom)

    def read_body_welds(self):
        return tuple(row for row in self.read_body_equalities() if "torque_scale" in row)

    def read_body_equalities(self):
        return tuple(row for row in self.read_equalities() if "anchor" in row)

    def read_equalities(self):
        """Read native equality parameters and enabled states in the published bank."""
        with self._scope():
            if not self._model.neq:
                return ()
            return _equality_rows(
                self._compilation, self._model.eq_data.host_view()[0],
                self._banks[self._active].eq_active.host_view(),
                self._model.site_pos.host_view()[0] if self._model.nsite else None,
            )

    def set_tendon_controls(self, values):
        from ._phycore_actuators import set_tendon_controls

        with self._scope():
            set_tendon_controls(self, values, None)

    def set_imported_actuator_controls(self, values):
        from ._phycore_actuators import set_imported_actuator_controls

        with self._scope():
            set_imported_actuator_controls(self, values, None)

    def read_tendon_states(self):
        with self._scope():
            self._require_idle()
            return tendon_states(self._compilation, self._banks[self._active], None)

    def access_world_gravity(self, indices, rows, *, mark_rollback_failed):
        with self._scope():
            self._require_idle()
            return access_gravity(self._model, indices, rows, stream=None,
                                  mark_rollback_failed=mark_rollback_failed)

    @property
    def effective_jacobian(self):
        with self._scope():
            return jacobian_layout(self._model)

    def configuration_info(self):
        with self._scope():
            if self._ticket is not None:
                raise RuntimeError("configuration readback requires an idle runtime")
            opt = self._model.opt
            return dict(
                contract_version=1, device="cpu", nworld=self.nworld,
                engine="mujoco_tyx", cpu_mode="cpu_llvm",
                timestep=self._timestep, gravity=list(self._gravity),
                device_timestep=opt.timestep.host_view().reshape(-1).tolist(),
                device_gravity=opt.gravity.host_view().reshape(-1, 3).tolist(),
                integrator=int(opt.integrator), nconmax=self.nconmax, njmax=self.njmax,
                solver_options=solver_options_readback(self._model, self._compilation.solver_options),
                substep_pd_joints=sorted(self._substep_pd.names) if self._substep_pd is not None else [],
                nv=self._model.nv,
                bank_capacities=[(b.nworld, b.naconmax, b.njmax) for b in self._banks],
            )

    def capacity_info(self):
        with self._scope():
            banks = []
            for bank in self._banks:
                arrays = {
                    f"{name}.{field.name}": int(getattr(group, field.name).capacity)
                    for name, group in (("contact", bank.contact), ("constraint", bank.efc))
                    for field in fields(group)
                }
                banks.append(dict(nworld=bank.nworld, naconmax=bank.naconmax, njmax=bank.njmax,
                                  array_bytes=arrays, partial_buffer_bytes=sum(arrays.values())))
            return dict(contract_version=1, nworld=self.nworld, nconmax=self.nconmax,
                        njmax=self.njmax, banks=banks,
                        partial_buffer_bytes=sum(b["partial_buffer_bytes"] for b in banks),
                        scope="allocated_contact_and_constraint_arrays_both_banks",
                        total_device_memory=False)

    def execution_costs(self):
        return dict(contact_extractions=self._contacts.extractions,
                    contact_mask_merges=self._contacts.merges,
                    endpoint_kinematics_passes=self._bodies.kinematics_passes,
                    drive_parameter_updates=self._drive_parameter_updates,
                    drive_parameter_rollbacks=self._drive_parameter_rollbacks,
                    drive_parameter_upload_bytes=self._drive_parameter_upload_bytes)

    def storage_binding(self, *, contract_version=1):
        with self._scope():
            if contract_version != 1:
                raise ValueError("unsupported runtime storage contract")
            return self._storage

    def prepare_ray_query(self, scene, *, max_rays):
        """Prepare geometry against the same packed endpoint poses used for body readback."""
        from ..builders.native_rays import NativeRayScene
        from .prepared_rays import PreparedRayQuery

        with self._scope():
            if self._ticket is not None:
                raise RuntimeError("ray preparation requires idle execution")
            if (not isinstance(scene, NativeRayScene) or scene.contract_version != 1
                    or scene.compilation is not self._compilation):
                raise ValueError("ray scene belongs to another compilation or contract")
            plan = PreparedRayQuery(
                self._storage, scene.surfaces, scene.bodies, max_rays,
                self.nworld, lambda: self.observation_bank,
            )
            self._ray_queries.append(plan)
            return plan

    def prepare_site_measurements(self, binding, *, magnetic=False, inertial=True):
        """Own a CPU projection over the accepted solver evaluation banks."""
        from ._phycore_sites import PreparedSiteMeasurements

        with self._scope():
            self._require_idle()
            plan = PreparedSiteMeasurements(self, binding, magnetic=magnetic, inertial=inertial)
            self._site_measurements.append(plan)
            return plan

    def _require_idle(self):
        if self._ticket is not None:
            raise RuntimeError("an execution is pending; accept or discard it first")

    def begin_execution(self):
        with self._scope():
            self._require_idle()
            index = 1 - self._active
            for name in INTEGRATION_FIELDS:
                getattr(self._banks[index], name).assign(getattr(self._banks[self._active], name))
            if self._controls_binding is not None:
                self._controls_binding.copy(self._active, index, None)
            self._flags.zero_()
            self._ticket = (object(), index)
            self._phase = "prepared"
            return self._ticket

    def _require_ticket(self, ticket, phase=None):
        if ticket is None or ticket is not self._ticket:
            raise RuntimeError("stale or foreign execution ticket")
        if phase is not None and self._phase != phase:
            raise RuntimeError(f"execution requires {phase} phase")
        return ticket[1]

    @property
    def body_wrench_lifetime(self):
        """Frozen command policy. Forward does not consume an external wrench."""
        return self._body_wrench_lifetime

    def update_authored_body_wrench(self, env_id, body_id, *, force=None, torque=None):
        from .phycore_initial import update_authored_body_wrench

        with self._scope():
            update_authored_body_wrench(self, env_id, body_id, force=force, torque=torque)

    def update_articulated_body_inertia(self, body_id, *, mass=None, diag_inertia=None):
        from ._phycore_parameters import update_articulated_body_inertia

        with self._scope():
            update_articulated_body_inertia(self, body_id, mass=mass, diag_inertia=diag_inertia)

    def _advance(self, ticket, *, steps, mask=None, selected_worlds=None, substep_commands=None):
        index = self._require_ticket(ticket)
        if self._phase != "prepared" and not (steps and self._phase == "enqueued"):
            raise RuntimeError("execution is not prepared")
        self._phase = "failed"
        bank = self._banks[index]
        # Validate edited integration inputs before invoking the solver.
        self._validate(index, outputs=False)
        selector = selected_worlds
        if steps:
            guard_velocity = self._velocity_limits is not None
            if guard_velocity:
                self._validate_joint_velocity(index)
            for substep in range(steps):
                if substep == 1 and self._body_wrench_lifetime == "one_substep":
                    bank.xfrc_applied.zero_()
                if self._substep_pd is not None:
                    self._substep_pd.apply(index, None)
                if substep_commands is not None:
                    substep_commands(None, substep, bank.qpos, bank.qvel, bank.ctrl, bank.qfrc_applied)
                if substep == steps - 1:
                    self._contacts.capture_time(index, None)
                    if self._body_measurements is not None:
                        self._body_measurements.capture(index, None)
                if self._cpu_step_plans:
                    self._cpu_step_plans[index].advance()
                else:
                    self._step(self._solver_model, self._solver_banks[index])
                self._validate(index)
                if guard_velocity:
                    self._validate_joint_velocity(index)
            sample_tendon_force(self._model, bank, None, cpu_mode=self._cpu_aux_mode)
        else:
            if mask is not None:
                selector = self._reset.restore(index, mask, None)
                if self._controls_binding is not None:
                    self._controls_binding.reset(index, selector, None)
            self._forward(self._solver_model, self._solver_banks[index])
            sample_tendon_force(self._model, bank, None, cpu_mode=self._cpu_aux_mode)
            self._validate(index)
            if selector is not None:
                self._reset.preserve_observations(index, None, selector)
        self._bodies.update(index, None, integrated=bool(steps))
        if selector is not None:
            self._bodies.preserve(index, selector, None)
        self._contacts.update(index, None, integrated=bool(steps), mask=selector)
        if self._body_measurements is not None:
            self._body_measurements.update(index, None, integrated=bool(steps), mask=selector)
        if steps == 1 and self._body_wrench_lifetime == "one_substep":
            bank.xfrc_applied.zero_()
        self._validate(index)
        self._validate_observations(index)
        self._phase = "enqueued"

    def enqueue_step(self, ticket, *, steps=1, execution_mode="direct", substep_commands=None):
        if execution_mode != "direct":
            raise ValueError("PhyCore CPU requires direct execution")
        with self._scope():
            if substep_commands is not None and self._substep_pd is not None:
                raise ValueError("substep_commands cannot be combined with substep_pd")
            self._advance(ticket, steps=_positive(steps, "steps"), substep_commands=substep_commands)

    def enqueue_forward(self, ticket):
        with self._scope():
            self._advance(ticket, steps=0)

    def enqueue_update(self, ticket, *, refresh_state=False, compose_controls=False,
                       selected_worlds=None, defer_refresh=False):
        with self._scope():
            index = self._require_ticket(ticket, "prepared")
            if defer_refresh:
                raise ValueError("PhyCore CPU state updates require immediate forward")
            if selected_worlds is not None and (
                not isinstance(selected_worlds, self._tx.Array)
                or str(selected_worlds.device) != "cpu" or selected_worlds.dtype != self._tx.bool1
                or tuple(selected_worlds.shape) != (self.nworld,) or tuple(selected_worlds.strides) != (1,)
            ):
                raise ValueError("state update selection requires contiguous CPU bool[nworld]")
            if compose_controls:
                if self._controls_binding is None:
                    raise ValueError("this model has no managed scalar controls")
                self._controls_binding.compose(index, None)
                if self._flag_value[0]:
                    self._phase = "failed"
                    raise PhyCoreInputError("non-finite PhyCore CPU derived scalar control")
            if refresh_state:
                self._advance(ticket, steps=0, selected_worlds=selected_worlds)
                return
            self._phase = "failed"
            self._validate(index, outputs=False)
            old, new = self._banks[self._active], self._banks[index]
            for name in self._observation_fields:
                if name not in INTEGRATION_FIELDS:
                    getattr(new, name).assign(getattr(old, name))
            self._bodies.copy(self._active, index, None)
            self._contacts.copy(self._active, index, None)
            if self._body_measurements is not None:
                self._body_measurements.copy(self._active, index, None)
            self._phase = "enqueued"

    free_body_component_contract_version = 1

    def prepare_free_body_updates(self):
        with self._scope():
            self._require_idle()
            if self._free_body_updates is None:
                from ._phycore_free import PreparedFreeBodies

                self._free_body_updates = PreparedFreeBodies(
                    self._compilation.free_bindings, self._banks, self._flags,
                    self.nworld, "cpu", self._storage,
                )
                self._free_body_updates.prepare(None)
            if not self._free_body_updates.ready:
                raise RuntimeError("free-body preparation failed; close the retained runtime")
            return self._free_body_updates.bindings

    def enqueue_free_body_update(self, ticket, values, *, selected_bodies, components=None,
                                 component_flags=None, selected_worlds=None,
                                 compose_controls=False, defer_refresh=False):
        with self._scope():
            index = self._require_ticket(ticket, "prepared")
            plan = self._free_body_updates
            if plan is None or not plan.ready:
                raise RuntimeError("prepare_free_body_updates is required before execution")
            if components is not None or component_flags is None or defer_refresh:
                raise ValueError("PhyCore CPU body updates require explicit component flags and immediate forward")
            plan.check(values, selected_bodies, component_flags, selected_worlds)
            plan.enqueue(index, values.flatten(), selected_bodies.flatten(), -1, None,
                         component_flags, selected_worlds)
            if self._flag_value[0]:
                self._phase = "failed"
                raise PhyCoreInputError(
                    "invalid PhyCore CPU free-body state: expected finite components "
                    "and a unit-length rotation quaternion"
                )
            self.enqueue_update(ticket, refresh_state=True, compose_controls=compose_controls,
                                selected_worlds=plan.worlds)

    def enqueue_reset(self, ticket, mask=None):
        selector = np.ones(self.nworld, dtype=bool) if mask is None else np.asarray(mask)
        if selector.dtype != np.bool_ or selector.shape != (self.nworld,):
            raise ValueError("reset mask must be bool[nworld]")
        with self._scope():
            self._advance(ticket, steps=0, mask=selector)

    def complete_execution(self, ticket):
        with self._scope():
            self._require_ticket(ticket, "enqueued")
            self._phase = "completed"

    def accept_execution(self, ticket):
        with self._scope():
            self._active = self._require_ticket(ticket, "completed")
            self._ticket = self._phase = None

    def discard_execution(self, ticket):
        with self._scope():
            self._require_ticket(ticket)
            self._ticket = self._phase = None

    @property
    def supports_scalar_armature_updates(self):
        from ._phycore_drive_parameters import supports_armature_edits

        return supports_armature_edits(self._compilation)

    def scalar_drive_parameters(self):
        """Read parameters owned by the compiled scalar model and control binding."""
        from ._phycore_drive_parameters import parameters

        with self._scope():
            return parameters(self)

    def scalar_joint_properties(self, name, joint, dof):
        """Resolve a public joint to compiled type and effective passive parameters."""
        from ._phycore_drive_parameters import joint_properties

        with self._scope():
            return joint_properties(
                self._compilation, self._autonomous_drive_parameters, name, joint, dof
            )

    def _clear_drive_validation(self):
        self._flags.zero_()

    def _validate_drive_commands(self, control):
        self._clear_drive_validation()
        for commands in (control.flat[self._active], control.initial_flat):
            control.validate_commands(commands, None)
        if self._flag_value[0]:
            raise PhyCoreInputError("non-finite PhyCore CPU derived scalar control")

    def update_scalar_drive_parameters(self, updates, **options):
        """Commit a shared-model drive edit after synchronous candidate validation."""
        from ._phycore_drive_parameters import update

        with self._scope():
            result = update(self, updates, **options)
            if any("passive_damping" in patch for patch in updates.values()):
                self._refresh_euler_damping()
            return result

    def _refresh_euler_damping(self):
        """Skip the Euler damping solve only while all effective coefficients are zero."""
        if self._compilation.integrator == "euler":
            from mujoco_tyx._src.types import DisableBit

            flags = self._model.opt.disableflags
            if not (self._model.dof_damping.host_view().any() or self._model.dof_dampingpoly.host_view().any()):
                flags |= DisableBit.EULERDAMP
            self._solver_model.opt.disableflags = flags

    @contextmanager
    def _synchronous_execution(self):
        ticket = self.begin_execution()
        try:
            yield ticket
            self.complete_execution(ticket)
            self.accept_execution(ticket)
        except BaseException:
            self.discard_execution(ticket)
            raise

    def reset(self, mask=None):
        with self._scope(), self._synchronous_execution() as ticket:
            self.enqueue_reset(ticket, mask)

    def close(self):
        with self._lock:
            if self._closed:
                return
            for plan in self._cpu_step_plans:
                plan.close()
            self._cpu_step_plans.clear()
            while self._ray_queries:
                self._ray_queries[-1].close()
                self._ray_queries.pop()
            while self._site_measurements:
                self._site_measurements[-1].close()
                self._site_measurements.pop()
            for batch in self._bodies.cpu_kinematics:
                batch.close()
            if self._body_measurements is not None:
                for batch in self._body_measurements.cpu_evaluations:
                    batch.close()
            self._solver_model, self._solver_banks = None, ()
            self._closed = True
            self._generation += 1
            self._storage._release()
            self._ticket = self._phase = None
            self._checked_fields = self._finite_observations = self._counts = self._banks = ()
            self._guarded_velocities = ()
            self._velocity_magnitudes = self._velocity_exceeded = self._velocity_limits = None
            self._model = self._reset = self._bodies = self._contacts = None
            self._body_parameters = self._body_measurements = None
            self._substep_pd = None
            self._free_body_updates = None
            self._controls_binding = self._compilation = None
            self._actuator_control_uploads.clear()
            self._imported_controls_finite = None
            self._flags = self._flag_value = None
