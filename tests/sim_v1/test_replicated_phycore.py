"""Both FP32 CUDA engines consume one replicated model and honor per-world reset."""
import os
from pathlib import Path

import numpy as np
import pytest

from phymeo import sim

ARM = Path(__file__).resolve().parents[1] / "reference_newton/robot/arm.mjcf.xml"


def joint_state(state):
    return np.column_stack((state.joint_q.reshape(-1, 2), state.joint_qd.reshape(-1, 2)))


@pytest.mark.parametrize("tyx", [False, True])
@pytest.mark.parametrize("count", [2, 1024])
def test_cuda_graph_keeps_direct_step_contract(tyx, count, request, monkeypatch):
    if not pytest.importorskip("tyx").cuda.is_available():
        pytest.skip("requires CUDA")
    if not tyx:
        request.getfixturevalue("phycore_cuda_payload")
    template = sim.ModelBuilder(gravity=(0, 0, 0))
    template.add_mjcf(ARM, name="arm")
    builder = sim.ModelBuilder(gravity=template.gravity)
    builder.replicate(template, copy_count=count)
    builder.configure_multibody(timestep=.001, solver_options={"solver": "cg", "jacobian": "dense"})
    model = builder.finalize(device="cuda:0")
    control = model.control()
    joints = [model.lookup(model.find_instance("arm", world=w), "joint", "yaw") for w in model.world_keys]
    with (sim.solvers.SolverPhyCore(model, use_mujoco_tyx=tyx) as direct,
          sim.solvers.SolverPhyCore(model, use_mujoco_tyx=tyx, execution_mode="cuda_graph") as graph):
        a, b = model.state(), model.state()
        uploads = []
        apply = graph._apply_commands

        def track(packet):
            uploads.append(packet)
            return apply(packet)

        monkeypatch.setattr(graph, "_apply_commands", track)
        for tick, effort in enumerate((2., None, -1., None, 0.), 1):
            if effort is not None:
                control.set_external_joint_effort(joints[0], effort)
                control.set_external_joint_effort(joints[-1], -effort)
            rejected = graph.step(b, model.state(), control, dt=.002)
            assert rejected.status is sim.StepStatus.REJECTED
            a = advance(direct, model, a, control)
            b = advance(graph, model, b, control)
            for solver in (direct, graph):
                costs = solver._owner.runtime.execution_costs()
                assert costs["synchronous_frame_bytes"] == tick * count * 5 * 4
            np.testing.assert_allclose(joint_state(a), joint_state(b), rtol=1e-5, atol=2e-7)
            assert a.time == b.time
            if effort == -1.:
                a, b = direct.reset(worlds=[0]), graph.reset(worlds=[0])
                np.testing.assert_allclose(joint_state(a), joint_state(b), rtol=1e-5, atol=2e-7)
            if tick == 4:
                assert b.time[0] == .001 and b.time[-1] == .004
                assert b.stamps[0].tick == 1 and b.stamps[-1].tick == 4
                assert b.joint_qd[0] < 0
        assert len(uploads) == 4  # Held once, then re-uploaded after partial reset.
        a, b = direct.reset(), graph.reset()
        np.testing.assert_allclose(joint_state(advance(direct, model, a, control)),
                                   joint_state(advance(graph, model, b, control)), rtol=1e-5, atol=2e-7)


def advance(solver, model, state, control):
    out = model.state()
    receipt = solver.step(state, out, control, dt=.001)
    assert receipt.status == sim.StepStatus.ACCEPTED, receipt.reason
    return out


@pytest.fixture
def phycore_cuda_payload():
    if not os.environ.get("PHYMEO_PHYCORE_SOURCES"):
        pytest.skip("cross-engine test requires the native CUDA payload")
    tx = pytest.importorskip("tyx")
    if not tx.cuda.is_available():
        pytest.skip("requires CUDA")


@pytest.mark.cuda
def test_paired_host_read_never_exposes_an_unaccepted_bank():
    if not pytest.importorskip("tyx").cuda.is_available():
        pytest.skip("requires CUDA")
    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    builder.add_mjcf(ARM, name="arm")
    model = builder.finalize(device="cuda:0")
    with sim.solvers.SolverPhyCore(model, use_mujoco_tyx=True, execution_mode="cuda_graph") as solver:
        batch = solver.batch_execution()
        batch.prepare_step_graph(steps=1)
        storage = batch.storage_binding()
        read = batch.prepare_joint_readback()
        q, v = np.empty((2, 1, 2), np.float32)
        read("qpos", q)
        read("qvel", v)
        batch.enqueue_steps(1, execution_mode="cuda_graph")
        batch.synchronize()
        assert batch.execution_costs()["synchronous_frame_readbacks"] == 0
        for publish in (False, True):
            read("qpos", q)
            read("qvel", v)
            np.testing.assert_array_equal(q, 0.)
            np.testing.assert_array_equal(v, 0.)
            ticket = batch.begin_execution()
            storage.borrow("qfrc_applied", batch.writable_bank, write=True).assign(
                np.array([[2., 0.]], np.float32), stream=storage.stream)
            batch.enqueue_step(ticket, execution_mode="cuda_graph")
            batch.complete_execution(ticket)
            with pytest.raises(RuntimeError, match="pending"):
                read("qpos", q)
            if publish:
                batch.accept_execution(ticket)
            else:
                batch.discard_execution(ticket)
        read("qpos", q)
        read("qvel", v)
        assert q[0, 0] > 0 and v[0, 0] > 0
        assert batch.execution_costs()["synchronous_frame_readbacks"] == 2
        batch.reset()
        read("qpos", q)
        np.testing.assert_array_equal(q, 0.)


@pytest.mark.cuda
def test_replicated_cuda_backends_share_model_and_reset_one_world(phycore_cuda_payload, record_property):
    count = 1024
    template = sim.ModelBuilder(gravity=(0, 0, 0))
    template.add_mjcf(ARM, name="arm")
    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    builder.add_ground_plane()
    assert builder.replicate(template, copy_count=count) == tuple(range(count))
    model = builder.finalize(device="cuda:0")
    control = model.control()
    efforts = np.resize([-2., 0., 2.], count)
    for key, value in zip(model.world_keys, efforts, strict=True):
        arm = model.find_instance("arm", world=key)
        control.set_external_joint_effort(model.lookup(arm, "joint", "yaw"), value)

    # A separate uninterrupted trajectory on the same frozen model is the oracle
    # for the 1,023 worlds that must carry on after the reset.
    with sim.solvers.SolverPhyCore(model, use_mujoco_tyx=True) as reference:
        first = advance(reference, model, model.state(), control)
        second = advance(reference, model, first, control)
    first_values, second_values = joint_state(first), joint_state(second)
    np.testing.assert_array_equal(np.sign(first_values[:, 0]), np.sign(efforts))
    np.testing.assert_array_equal(np.sign(first_values[:, 2]), np.sign(efforts))
    np.testing.assert_array_equal(first_values[efforts == 0], 0.)

    selected = count - 1
    keep = np.arange(count) != selected
    for use_tyx in (True, False):
        with sim.solvers.SolverPhyCore(model, use_mujoco_tyx=use_tyx) as solver:
            assert solver.backend == ("mujoco_tyx" if use_tyx else "phycore_cuda")
            before = advance(solver, model, model.state(), control)
            np.testing.assert_allclose(joint_state(before), first_values, atol=2e-9, rtol=2e-5)
            restored = solver.reset(worlds=[selected])
            np.testing.assert_array_equal(joint_state(restored)[keep], joint_state(before)[keep])
            np.testing.assert_array_equal(joint_state(restored)[selected], 0.)
            np.testing.assert_array_equal(restored.time, np.where(keep, .001, 0.))
            assert restored.stamps[selected].generation == before.stamps[selected].generation + 1
            assert restored.stamps[:selected] == before.stamps[:selected]
            after = advance(solver, model, restored, control)
            actual = joint_state(after)
            expected = second_values.copy()
            expected[selected] = first_values[selected]
            np.testing.assert_allclose(actual, expected, atol=2e-9, rtol=2e-5)
            np.testing.assert_array_equal(after.time, np.where(keep, .002, .001))
            record_property(solver.backend + "_max_q_qd_error", np.max(abs(actual-expected), axis=0).tolist())
            record_property(solver.backend + "_reset_world_next", actual[selected].tolist())


@pytest.mark.cuda
def test_shared_ground_contacts_every_arm_on_both_cuda_backends(phycore_cuda_payload, record_property):
    template = sim.ModelBuilder()
    # Rotate the horizontal slide upwards. The original tool sphere starts
    # 1 mm into the plane and can respond along the contact normal.
    s = np.sqrt(.5)
    template.add_mjcf(ARM, name="arm", base_orientation=(s, 0, 0, s),
                      base_position=(0, 0, .40525))
    builder = sim.ModelBuilder()
    builder.add_ground_plane()
    worlds = builder.replicate(template, copy_count=1024)
    model = builder.finalize(device="cuda:0")
    assert model.world_keys == worlds == tuple(range(1024))
    assert tuple(c.world_key for c in model.terrain_colliders) == worlds

    measurements = []
    for use_tyx in (False, True):
        with sim.solvers.SolverPhyCore(model, use_mujoco_tyx=use_tyx, contact_observations=True) as solver:
            assert solver.backend == ("mujoco_tyx" if use_tyx else "phycore_cuda")
            out = advance(solver, model, model.state(), model.control())
            samples = []
            for world in worlds:
                obs = solver.observe_constraints(out, world=world)
                assert obs.stamp.world_key == world and obs.stamp.tick == 1
                assert len(obs.contacts) == 1, (world, obs.contacts)
                contact = obs.contacts[0]
                ground_first = contact.first.name == "ground::surface"
                ground, tool = ((contact.first, contact.second) if ground_first else (contact.second, contact.first))
                assert ground.name == "ground::surface" and tool.source_geom_name == "arm::marker", contact
                normal_force = contact.force_n[2] if ground_first else -contact.force_n[2]
                assert normal_force > 0, (world, contact)
                samples.append((*contact.position_m, normal_force))
            values = np.array(samples)
            assert np.isfinite(values).all()
            np.testing.assert_allclose(values[:, 2], -.0005, atol=1e-6)
            np.testing.assert_allclose(values, np.broadcast_to(values[0], values.shape), rtol=1e-5, atol=1e-6)
            measurements.append(values)
            record_property(solver.backend + "_worlds_in_contact", len(samples))
            record_property(solver.backend + "_normal_force_range_N", [values[:, 3].min(), values[:, 3].max()])
    np.testing.assert_allclose(measurements[0], measurements[1], rtol=1e-3, atol=1e-5)


@pytest.mark.parametrize(("device", "tyx"), [
    ("cpu", True), pytest.param("cuda:0", True, marks=pytest.mark.cuda),
    pytest.param("cuda:0", False, marks=pytest.mark.cuda),
])
def test_batch_matches_eight_public_steps_and_isolates_unpublished_updates(device, tyx):
    tx = pytest.importorskip("tyx")
    if device != "cpu" and not tx.cuda.is_available():
        pytest.skip("requires CUDA")
    if not tyx and not os.environ.get("PHYMEO_PHYCORE_SOURCES"):
        pytest.skip("requires native CUDA payload")
    template = sim.ModelBuilder(gravity=(0, 0, 0))
    template.add_mjcf(ARM, name="arm")
    builder = sim.ModelBuilder(gravity=template.gravity)
    builder.replicate(template, copy_count=2)
    model = builder.finalize(device=device)
    control = model.control()
    efforts = (2., -1.)
    for world, force in enumerate(efforts):
        arm = model.find_instance("arm", world=world)
        control.set_external_joint_effort(model.lookup(arm, "joint", "yaw"), force)
    with sim.solvers.SolverPhyCore(model, use_mujoco_tyx=tyx) as solver:
        state, out = model.state(), model.state()
        for _ in range(8):
            assert solver.step(state, out, control, dt=.001).status is sim.StepStatus.ACCEPTED
            state, out = out, state
        with pytest.raises(RuntimeError, match="synchronous"):
            solver.batch_execution()

    with sim.solvers.SolverPhyCore(model, use_mujoco_tyx=tyx) as solver:
        batch = solver.batch_execution()
        assert batch is solver.batch_execution()
        assert batch.nworld == len(model.world_keys)
        assert batch._compilation is model.multibody_template.compilation
        storage = batch.storage_binding()

        def accepted(field):
            return storage.borrow(field, batch.active_bank).numpy(stream=storage.stream).copy()

        original = accepted("qpos")
        bank = batch.active_bank
        force = np.zeros_like(accepted("qfrc_applied"))
        index = model.joint_layout.public_slices["arm::yaw"][1].start
        force[:, index] = efforts
        for publish in (False, True):
            ticket = batch.begin_execution()
            storage.borrow("qfrc_applied", batch.writable_bank, write=True).assign(force, stream=storage.stream)
            batch.enqueue_step(ticket, steps=8)
            batch.complete_execution(ticket)
            assert batch.active_bank == bank
            np.testing.assert_array_equal(accepted("qpos"), original)
            if publish:
                batch.accept_execution(ticket)
            else:
                batch.discard_execution(ticket)
        np.testing.assert_allclose(accepted("qpos").flatten(), state.joint_q, atol=1e-7)
        np.testing.assert_allclose(accepted("qvel").flatten(), state.joint_qd, atol=1e-7)
        kept = accepted("qpos")[1].copy()
        batch.reset(np.array([True, False]))
        np.testing.assert_array_equal(accepted("qpos")[0], original[0])
        np.testing.assert_array_equal(accepted("qpos")[1], kept)
        with pytest.raises(RuntimeError, match="batch consumer"):
            solver.step(model.state(), model.state(), control, dt=.001)
