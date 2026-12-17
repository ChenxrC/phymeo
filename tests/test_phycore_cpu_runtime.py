"""CPU owner publication, measured contacts and masked reset."""

import numpy as np
import pytest

from phymeo import compile_phymeo_native
from phymeo.builders.native_assembly import (
    NativeAssetInstance,
    NativeJointInput,
    NativeRigidShape,
    NativeStaticShape,
)


@pytest.mark.parametrize("algorithm", ["newton", "cg"])
def test_product_cpu_uses_mujoco_tyx_with_requested_algorithm(algorithm, monkeypatch):
    import mujoco_tyx
    from mujoco_tyx._src import cpu_step_plan, solver
    from mujoco_tyx._src.types import SolverType

    template = compile_phymeo_native(
        timestep=.005, gravity=(0, 0, -9.81), integrator="implicitfast",
        solver_options={"solver": algorithm, "ls_parallel": algorithm == "cg"},
        static_shapes=(NativeStaticShape("floor", "plane", (0, 0, 1)),),
        rigid_shapes=(NativeRigidShape("ball", "sphere", (.1,), (0, 0, .18), mass=2),),
    )
    # Exercise eager convergence independently of the prepared launch path.
    monkeypatch.setattr(cpu_step_plan, "supports", lambda model: False)
    runtime = template.bind(2).create_cpu_runtime(nconmax=32, njmax=64, body_measurements=True)
    try:
        assert not runtime._cpu_step_plans
        assert runtime._step is mujoco_tyx.step
        assert runtime.configuration_info()["engine"] == "mujoco_tyx"
        assert runtime._solver_model.opt.solver == SolverType[algorithm.upper()]
        iteration = solver._solver_iteration
        active_worlds = []

        def record_iteration(model, data, context, costs, remaining):
            active_worlds.append(int(remaining.host_view()[0]))
            iteration(model, data, context, costs, remaining)

        monkeypatch.setattr(solver, "_solver_iteration", record_iteration)
        ticket = runtime.begin_execution()
        runtime.enqueue_step(ticket, steps=100)
        runtime.complete_execution(ticket)
        runtime.accept_execution(ticket)
        assert active_worlds and min(active_worlds) > 0
        storage = runtime.storage_binding()
        def read(name):
            return storage.borrow(name, runtime.active_bank).numpy().copy()

        np.testing.assert_array_equal(read("contact_count_by_world"), [1, 1])
        np.testing.assert_allclose(read("contact_wrench")[:2, 2], 19.62, atol=.1)
        previous = {name: read(name)[1] for name in ("time", "qpos", "measured_body_internal_wrench")}
        runtime.reset(np.array([True, False]))
        for name, value in previous.items():
            np.testing.assert_array_equal(read(name)[1], value)
        np.testing.assert_array_equal(read("time")[:1], 0)
    finally:
        runtime.close()


@pytest.mark.parametrize("algorithm", ["newton", "cg"])
@pytest.mark.parametrize("integrator", ["euler", "implicitfast"])
def test_cpu_step_plan_replays_changing_contacts_like_eager(algorithm, integrator, monkeypatch):
    from mujoco_tyx._src import cpu_step_plan, solver

    template = compile_phymeo_native(
        timestep=1 / 240, gravity=(0, 0, -9.81), integrator=integrator,
        solver_options={"solver": algorithm, "ls_parallel": algorithm == "cg"},
        static_shapes=(NativeStaticShape("floor", "plane", (0, 0, 1)),),
        rigid_shapes=(NativeRigidShape("ball", "sphere", (.1,), (0, 0, .18), mass=2),),
    )

    def run(prepared):
        runtime = template.bind(2).create_cpu_runtime(nconmax=32, njmax=64)
        try:
            assert len(runtime._cpu_step_plans) == (2 if prepared else 0)

            def unexpected(*args, **kwargs):
                pytest.fail("hot steps must reuse the captured solver workspace")

            storage = runtime.storage_binding()
            history = []
            for steps in (1, 45, 54, 1, 1, 50):
                if len(history) == 3:
                    runtime.reset(np.array([True, False]))
                ticket = runtime.begin_execution()
                # Reset refreshes forward kinematics independently of hot stepping.
                with monkeypatch.context() as patch:
                    if prepared:
                        patch.setattr(solver, "create_solver_context", unexpected)
                    runtime.enqueue_step(ticket, steps=steps)
                runtime.complete_execution(ticket)
                runtime.accept_execution(ticket)
                data = runtime._solver_banks[runtime.active_bank]
                q, v, counts, wrench = (
                    storage.borrow(field, runtime.active_bank).numpy().copy()
                    for field in ("qpos", "qvel", "contact_count_by_world", "contact_wrench")
                )
                history.append((q, v, counts, wrench[:int(counts.sum())], data.solver_niter.numpy().copy()))
            np.testing.assert_array_equal(history[0][2], [0, 0])
            np.testing.assert_array_equal(history[2][2], [1, 1])
            np.testing.assert_array_equal(history[3][2], [0, 1])
            np.testing.assert_allclose(history[2][3][:, 2], 19.62, atol=.1)
            return history
        finally:
            runtime.close()

    with monkeypatch.context() as patch:
        patch.setattr(cpu_step_plan, "supports", lambda model: False)
        reference = run(False)
    for actual, expected in zip(run(True), reference, strict=True):
        for field, baseline in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(field, baseline)


def test_compiled_triangle_surface_reaches_product_cpu_contacts():
    from phymeo.geometry.visual import VisualMesh

    mesh = VisualMesh("patch", [(-1, -1, 0), (1, -1, 0), (0, 1, 0)], [(0, 1, 2)])
    template = compile_phymeo_native(
        timestep=.002, gravity=(0, 0, -9.81), integrator="euler",
        static_shapes=(NativeStaticShape("patch", "triangle_mesh", (1, 1, 1), mesh=mesh),),
        rigid_shapes=(NativeRigidShape("ball", "sphere", (.1,), (0, 0, .099), mass=1),),
    )
    runtime = template.bind(2).create_cpu_runtime(nconmax=16, njmax=32)
    try:
        ticket = runtime.begin_execution()
        runtime.enqueue_step(ticket)
        runtime.complete_execution(ticket)
        runtime.accept_execution(ticket)
        storage = runtime.storage_binding()
        counts = storage.borrow("contact_count_by_world", runtime.active_bank).numpy()
        np.testing.assert_array_equal(counts, [1, 1])
        force = storage.borrow("contact_wrench", runtime.active_bank).numpy()[:2, 2]
        assert np.all(force > 0)
    finally:
        runtime.close()


@pytest.mark.parametrize("jacobian", ["dense", "sparse"])
def test_cpu_tendon_armature_couples_sibling_slides(tmp_path, jacobian):
    path = tmp_path / "sibling_slides.xml"
    path.write_text("""<mujoco><worldbody><body name="root">
      <body name="left"><joint name="a" type="slide" axis="1 0 0"/>
        <inertial pos="0 0 0" mass="1" diaginertia=".01 .01 .01"/></body>
      <body name="right"><joint name="b" type="slide" axis="1 0 0"/>
        <inertial pos="0 0 0" mass="2" diaginertia=".01 .01 .01"/></body>
      </body></worldbody><tendon><fixed name="cross" armature=".5">
      <joint joint="a" coef="1"/><joint joint="b" coef="-.5"/>
      </fixed></tendon></mujoco>""", encoding="utf-8")
    template = compile_phymeo_native(
        timestep=.002, gravity=(0, 0, 0), integrator="euler", static_shapes=(), rigid_shapes=(),
        assets=(NativeAssetInstance("rig", str(path)),), cpu=True,
        solver_options={"solver": "newton", "ls_parallel": False, "jacobian": jacobian},
    )
    runtime = template.bind(1).create_cpu_runtime()
    try:
        storage = runtime.storage_binding()
        ticket = runtime.begin_execution()
        storage.borrow("qfrc_applied", runtime.writable_bank, write=True).host_view()[:] = [1., 0.]
        runtime.enqueue_step(ticket)
        runtime.complete_execution(ticket)
        runtime.accept_execution(ticket)
        # Tendon inertia adds armature * J.T @ J to the diagonal body mass.
        mass = np.diag([1., 2.]) + .5 * np.outer([1., -.5], [1., -.5])
        expected = .002 * np.linalg.solve(mass, [1., 0.])
        np.testing.assert_allclose(storage.borrow("qvel", runtime.active_bank).numpy()[0],
                                   expected, atol=1.e-8, rtol=1.e-5)
    finally:
        runtime.close()


def test_cpu_runtime_contact_reset_and_discard():
    template = compile_phymeo_native(
        timestep=0.002, gravity=(0, 0, -9.81), integrator="euler",
        static_shapes=(NativeStaticShape("floor", "plane", (0, 0, 1)),),
        rigid_shapes=(NativeRigidShape("ball", "sphere", (0.1,), (0, 0, 0.099), mass=2),),
    )
    runtime = template.bind(8).create_cpu_runtime(nconmax=32, njmax=64)
    assert "jacobian" not in dict(template.compilation.solver_options)
    assert runtime.effective_jacobian == runtime.configuration_info()["solver_options"]["jacobian"] == "dense"
    storage = runtime.storage_binding()
    assert storage.device == "cpu" and storage.stream is None

    def snapshot(name):
        return storage.borrow(name, runtime.active_bank).numpy()

    def publish(ticket):
        runtime.complete_execution(ticket)
        runtime.accept_execution(ticket)

    def contact_wrenches_by_world():
        world = snapshot("contact_world")[:8].reshape(-1)
        order = np.argsort(world)
        np.testing.assert_array_equal(world[order], np.arange(8))
        return snapshot("contact_wrench")[:8][order]

    try:
        initial_q = snapshot("qpos")
        ticket = runtime.begin_execution()
        runtime.enqueue_step(ticket, steps=50)
        np.testing.assert_array_equal(snapshot("qpos"), initial_q)
        publish(ticket)
        np.testing.assert_array_equal(snapshot("contact_count_by_world"), np.ones(8))
        wrenches = contact_wrenches_by_world()
        assert np.all(wrenches[:, 2] > 19)
        advanced = {field: snapshot(field) for field in (
            "qpos", "qvel", "time", "body_position", "contact_sample_time", "contact_sample_id",
        )}
        mask = np.arange(8) == 3
        ticket = runtime.begin_execution()
        runtime.enqueue_reset(ticket, mask)
        publish(ticket)
        for field, previous in advanced.items():
            np.testing.assert_array_equal(snapshot(field)[~mask], previous[~mask])
        np.testing.assert_array_equal(contact_wrenches_by_world()[~mask], wrenches[~mask])
        np.testing.assert_array_equal(snapshot("qpos")[mask], initial_q[mask])
        assert snapshot("time")[3] == 0

        ticket = runtime.begin_execution()
        storage.borrow("qpos", ticket[1], write=True).host_view()[0, 2] = np.nan
        with pytest.raises(RuntimeError, match="non-finite"):
            runtime.enqueue_step(ticket)
        runtime.discard_execution(ticket)
        np.testing.assert_array_equal(snapshot("qpos")[~mask], advanced["qpos"][~mask])
        ticket = runtime.begin_execution()
        runtime.enqueue_step(ticket)
        publish(ticket)
        assert snapshot("time")[3] > 0
    finally:
        runtime.close()
    with pytest.raises(RuntimeError, match="stale"):
        storage.require_valid()


@pytest.mark.parametrize("integrator", ["euler", "implicitfast"])
def test_cpu_runtime_joint_force_limit_and_partial_reset(tmp_path, integrator):
    source = tmp_path / "hinge.urdf"
    source.write_text(
        '<robot name="pin"><link name="base"/><link name="arm">'
        '<inertial><mass value="2"/><inertia ixx="1" ixy="0" ixz="0" '
        'iyy="1" iyz="0" izz="1"/></inertial></link>'
        '<joint name="hinge" type="revolute"><parent link="base"/><child link="arm"/>'
        '<axis xyz="0 0 1"/><limit lower="-0.2" upper="0.2" effort="10" velocity="20"/>'
        '</joint></robot>',
        encoding="utf-8",
    )
    initial = NativeJointInput(
        # This settled-stop regression explicitly uses the native 20 ms response.
        "hinge", position=0.195, velocity=1, kp=0, kd=0, damping=0, frictionloss=0, armature=0, limit_ke=0.,
    )
    template = compile_phymeo_native(
        timestep=0.002, gravity=(0, 0, -9.81), static_shapes=(), rigid_shapes=(),
        integrator=integrator, solver_options={"solver": "cg"}, assets=(NativeAssetInstance(
            "robot", str(source), joints=(initial,), drive_mode="scalar_pd",
        ),),
    )
    runtime = template.bind(8).create_cpu_runtime(nconmax=32, njmax=64)
    try:
        assert len(runtime._cpu_step_plans) == 2
        storage = runtime.storage_binding()
        ticket = runtime.begin_execution()
        storage.borrow("qfrc_applied", ticket[1], write=True).host_view().fill(4)
        runtime.enqueue_step(ticket, steps=50)
        runtime.enqueue_step(ticket, steps=50)
        runtime.complete_execution(ticket)
        runtime.accept_execution(ticket)

        limit = storage.borrow("qfrc_constraint", runtime.active_bank).numpy()
        np.testing.assert_allclose(limit, -4, atol=0.05, rtol=0)
        reset = np.arange(8) == 0
        runtime.reset(reset)
        position = storage.borrow("qpos", runtime.active_bank).numpy()
        force = storage.borrow("qfrc_applied", runtime.active_bank).numpy()
        np.testing.assert_array_equal(position[0], np.asarray([0.195], np.float32))
        np.testing.assert_array_equal(force[0], [0])
        np.testing.assert_array_equal(force[~reset], np.full((7, 1), 4))
        np.testing.assert_array_equal(
            storage.borrow("qfrc_constraint", runtime.active_bank).numpy()[~reset], limit[~reset],
        )
    finally:
        runtime.close()



def test_cpu_scalar_drive_import_readback_edit_and_rollback(monkeypatch):
    from phymeo.backends.phycore_runtime import PhyCoreInputError

    urdf = """<robot name="slider"><link name="base"/><link name="link">
    <inertial><origin xyz=".125 .25 -.125"/><mass value="2"/><inertia ixx=".1" iyy=".1" izz=".1"
    ixy="0" ixz="0" iyz="0"/></inertial></link>
    <joint name="slide" type="prismatic"><parent link="base"/><child link="link"/>
    <axis xyz="1 0 0"/><limit lower="-1" upper="1" effort="8" velocity="2"/>
    <dynamics friction=".05" damping=".125"/></joint></robot>"""
    template = compile_phymeo_native(
        timestep=.002, gravity=(0, 0, 0), integrator="implicitfast", static_shapes=(),
        rigid_shapes=(), assets=(NativeAssetInstance(
            "arm", "slider.urdf", urdf_xml=urdf, drive_mode="scalar_pd",
            joints=(NativeJointInput("slide", kp=4., kd=1., armature=.02, target_position=.25),),
        ),),
    )
    runtime = template.bind(2).create_cpu_runtime(nconmax=32, njmax=64)
    name, joint, _, dof, _ = template.scalar_joint_bindings[0]
    try:
        def check_limit_reference():
            inv = runtime._model.dof_invweight0.numpy()[0, dof]
            scale = inv * .05
            ref = runtime._model.jnt_solref.numpy()[0, joint].copy()
            np.testing.assert_allclose(ref, [1 / (.7 * np.sqrt(10000 * scale)), .7], rtol=2e-6)
            return ref

        before_ref = check_limit_reference()
        initial = runtime.scalar_drive_parameters()
        assert initial[name] == dict(kp=4., kd=1., effort_limit=8., armature=.02,
                                     mode=None, frictionloss=.05, passive_damping=.125, lower_limit=-1., upper_limit=1.)
        kind, friction, armature, damping = runtime.scalar_joint_properties(name, joint, dof)
        assert kind == "prismatic"
        assert (friction, armature, damping) == (.05, .02, .125)
        with pytest.raises(ValueError, match="unknown"):
            runtime.scalar_joint_properties(name, joint, dof + 1)
        new = runtime.update_scalar_drive_parameters({
            name: dict(kp=8., effort_limit=3., armature=.04, frictionloss=.0625, passive_damping=4.)
        })
        assert new[name] == dict(kp=8., kd=1., effort_limit=3., armature=.04,
                                 mode=None, frictionloss=.0625, passive_damping=4., lower_limit=-1., upper_limit=1.)
        assert runtime.scalar_joint_properties(name, joint, dof)[2:] == (.04, 4.)
        edited_ref = check_limit_reference()
        assert not np.array_equal(before_ref, edited_ref)
        owner = runtime.storage_binding()

        def read(field):
            return owner.borrow(field, runtime.active_bank).numpy()

        body = next(slot for label, slot, *_ in template.body_bindings if label == "arm::link")
        np.testing.assert_array_equal(read("model_body_com")[0, body], [.125, .25, -.125])
        np.testing.assert_array_equal(read("model_body_mass")[0, body], 2.)

        force_before, q_before = read("qfrc_actuator"), read("qpos")
        assert np.all(force_before > 0)
        with monkeypatch.context() as patch:
            def reject(*args, **kwargs):
                raise PhyCoreInputError("test: reject the prepared candidate")

            patch.setattr(runtime, "enqueue_update", reject)
            with pytest.raises(PhyCoreInputError, match="prepared candidate"):
                runtime.update_scalar_drive_parameters({
                    name: dict(kp=12., armature=.05, frictionloss=.125, passive_damping=0., mode="velocity")
                })
        assert runtime.scalar_drive_parameters() == new
        np.testing.assert_array_equal(check_limit_reference(), edited_ref)
        np.testing.assert_array_equal(runtime._model.dof_damping.numpy()[0, dof], 4.)
        np.testing.assert_array_equal(runtime._model.dof_frictionloss.numpy()[0, dof], .0625)
        np.testing.assert_array_equal(read("qfrc_actuator"), force_before)
        np.testing.assert_array_equal(read("qpos"), q_before)
        runtime.reset(np.array([True, False]))
        np.testing.assert_array_equal(read("qfrc_actuator"), force_before)
        assert runtime.execution_costs()["drive_parameter_rollbacks"] == 1
        # Recompute from the latest mass and armature, including after a failed edit.
        runtime.update_articulated_body_inertia(body, mass=4.)
        mass_ref = check_limit_reference()
        assert not np.array_equal(mass_ref, edited_ref)
        np.testing.assert_allclose(runtime._model.dof_invweight0.numpy()[0, dof], 1. / 4.04)
        for lo, hi in [(1., 1.000000001), (1.000000001, 1.)]:
            with pytest.raises(ValueError, match="collapse|exceeds"):
                runtime.update_scalar_drive_parameters({
                    name: dict(lower_limit=lo, upper_limit=hi, armature=.06)
                })
            np.testing.assert_array_equal(check_limit_reference(), mass_ref)
            assert runtime.scalar_drive_parameters() == new
        runtime.update_scalar_drive_parameters({name: dict(lower_limit=.25, upper_limit=.25)})
        runtime.reset(np.array([True, False]))
        np.testing.assert_array_equal(runtime._model.jnt_range.numpy()[0, joint], [.25, .25])
        np.testing.assert_array_equal(check_limit_reference(), mass_ref)
    finally:
        runtime.close()


def test_cpu_fixed_child_measurement_uses_solve_time_and_masked_publication(tmp_path):
    source = tmp_path / "fixed_load.urdf"
    source.write_text(
        """<robot name="probe"><link name="base"/>
        <link name="arm"><inertial><mass value="1"/>
          <inertia ixx=".1" ixy="0" ixz="0" iyy=".1" iyz="0" izz=".1"/></inertial></link>
        <link name="tip"><inertial><origin xyz=".2 0 0"/><mass value="1"/>
          <inertia ixx=".1" ixy="0" ixz="0" iyy=".1" iyz="0" izz=".1"/></inertial></link>
        <joint name="hinge" type="revolute"><parent link="base"/><child link="arm"/>
          <axis xyz="0 0 1"/><limit lower="-1" upper="1" effort="25" velocity="10"/></joint>
        <joint name="mount" type="fixed"><parent link="arm"/><child link="tip"/>
          <origin xyz="0 0 .22"/></joint></robot>""",
        encoding="utf-8",
    )
    template = compile_phymeo_native(
        timestep=.002, gravity=(0, 0, -9.81), static_shapes=(), rigid_shapes=(),
        integrator="implicitfast", solver_options={"solver": "cg"}, assets=(
            NativeAssetInstance("robot", str(source), drive_mode="scalar_pd"),
        ), capture_frames=True,
    )
    child = dict(template.body_bindings)["robot::tip"]
    runtime = template.bind(2).create_cpu_runtime(nconmax=32, njmax=64, body_measurements=True)
    field = "measured_body_internal_wrench"
    try:
        assert len(runtime._cpu_step_plans) == 2
        storage = runtime.storage_binding()

        def read(name):
            return storage.borrow(name, runtime.active_bank).numpy().copy()

        assert runtime.body_measurement_contract_version == 1
        assert not storage.fields[field].writable
        initial = read(field)
        np.testing.assert_allclose(initial[:, child, :],
                                   np.tile([0, 0, 9.81, 0, 0, 0], (2, 1)), atol=2e-5, rtol=0)
        np.testing.assert_array_equal(read("measurement_sample_time"), [0, 0])
        ticket = runtime.begin_execution()
        runtime.enqueue_step(ticket, steps=4)
        runtime.complete_execution(ticket)
        np.testing.assert_array_equal(read("measurement_sample_time"), [0, 0])
        runtime.accept_execution(ticket)
        np.testing.assert_allclose(read("measurement_sample_time"), [.006, .006], atol=1e-7, rtol=0)
        accepted = read(field)
        ticket = runtime.begin_execution()
        runtime.enqueue_update(ticket)
        runtime.complete_execution(ticket)
        runtime.accept_execution(ticket)
        np.testing.assert_array_equal(read(field), accepted)
        runtime.reset(np.array([True, False]))
        np.testing.assert_allclose(read("measurement_sample_time"), [0, .006], atol=1e-7, rtol=0)
        np.testing.assert_allclose(read(field)[0], initial[0], atol=2e-5, rtol=0)
        np.testing.assert_array_equal(read(field)[1], accepted[1])
    finally:
        runtime.close()


def test_jacobian_selection_counts_implicit_free_bodies():
    bodies = tuple(NativeRigidShape(f"ball{i}", "sphere", (.1,), (i, 0., 1.), mass=1)
                   for i in range(11))
    args = dict(timestep=.005, gravity=(0, 0, -9.81), integrator="euler", static_shapes=(),
                rigid_shapes=bodies)
    for device_is_cpu in (True, False):
        template = compile_phymeo_native(**args, cpu=device_is_cpu)
        assert dict(template.compilation.solver_options)["jacobian"] == "sparse"
    explicit = {"jacobian": "dense"}
    with pytest.raises(ValueError, match="nv=66"):
        compile_phymeo_native(**args, solver_options=explicit)
    cpu = compile_phymeo_native(**args, cpu=True, solver_options=explicit)
    assert dict(cpu.compilation.solver_options)["jacobian"] == "dense"
