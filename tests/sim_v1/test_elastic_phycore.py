"""Explicit two-way elastic/PhyCore coupling, with the actual FP32 backends."""
import os

import numpy as np
import pytest

from phymeo import sim


def build(tmp_path, device):
    path = tmp_path / "impactors.xml"
    path.write_text("""<mujoco>
      <option timestep="0.001" gravity="0 0 0"/>
      <worldbody>
        <body name="weight" pos="0 0 .041">
          <freejoint name="root"/>
          <geom name="ball" type="sphere" size=".04" mass=".15"/>
        </body>
        <body name="link" pos=".5 0 .081">
          <joint name="hinge" axis="0 1 0"/>
          <geom name="cap" type="capsule" size=".04 .04" pos=".1 0 0" mass=".2"/>
        </body>
        <body name="block" pos="1 0 .041">
          <freejoint name="slide"/>
          <geom name="box" type="box" size=".04 .04 .04" mass=".3"/>
        </body>
      </worldbody>
    </mujoco>""")
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    b.add_mjcf(path, name="rig")
    m = b.finalize(device=device)
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    for x in (0., .6, 1.):
        b.add_cloth_mesh([[x-.1, -.1, 0], [x+.1, -.1, 0], [x, .2, 0]], [[0, 1, 2]],
                         density=1500., thickness=.01, young_modulus=3000., poisson_ratio=.3)
    return b.finalize(device=device), m


@pytest.mark.parametrize("method", ["xpbd", "vbd"])
@pytest.mark.parametrize("device,tyx,graph", [
    ("cpu", True, False), pytest.param("cuda:0", True, False, marks=pytest.mark.cuda),
    pytest.param("cuda:0", False, False, marks=pytest.mark.cuda),
    pytest.param("cuda:0", True, True, marks=pytest.mark.cuda),
    pytest.param("cuda:0", False, True, marks=pytest.mark.cuda),
])
def test_articulated_mesh_impacts(tmp_path, device, tyx, graph, method, record_property, monkeypatch):
    tx = pytest.importorskip("tyx")
    if device != "cpu" and not tx.cuda.is_available():
        pytest.skip("CUDA required")
    if not tyx and not os.getenv("PHYMEO_PHYCORE_SOURCES"):
        pytest.skip("native payload required")
    s, m = build(tmp_path, device)
    with (sim.solvers.create_solver(method, s, cuda_graph=graph) as soft,
          sim.solvers.SolverPhyCore(m, use_mujoco_tyx=tyx,
                                     execution_mode="cuda_graph" if graph else "direct") as rigid,
          soft.couple_phycore(rigid, friction=.25, iterations=40) as pair):
        assert rigid.backend == ("mujoco_tyx" if tyx else "phycore_cuda")
        a, out = (s.state(), m.state()), (s.state(), m.state())
        control = s.control(), m.control()
        a[0].velocity[:, 2] = 2.
        a[0].velocity[:3, 0] = 1.
        out[0].position[:] = 9.
        from unittest.mock import Mock
        commands = Mock(wraps=rigid._resolve_commands)
        trial = Mock(wraps=soft._backend.step)
        monkeypatch.setattr(rigid, "_resolve_commands", commands)
        monkeypatch.setattr(soft._backend, "step", trial)
        rejected = pair.step(a, out, control, dt=.0005)
        commands.assert_not_called()
        trial.assert_not_called()
        assert rejected.status == sim.StepStatus.REJECTED
        np.testing.assert_array_equal(out[0].position, 9.)
        np.testing.assert_array_equal(out[1].joint_qd, 0.)
        with pytest.raises(RuntimeError, match="coupling"):
            rigid.step(a[1], out[1], control[1], dt=.001)
        r = pair.step(a, out, control, dt=.001)
        assert r.status == sim.StepStatus.ACCEPTED, r.reason
        commands.assert_called_once()
        trial.assert_called_once()
        if graph:
            work = soft._backend._worlds[0].backend._workspace
            assert work._rigid_block.graph.backend == "cuda"
            assert rigid._owner.runtime.step_graph_ready
        hits = r.diagnostics["rigid_mesh_contacts"]
        assert sorted(h.shape for h in hits) == ["rig::ball"] + ["rig::box"]*4 + ["rig::cap"]
        impulse = np.sum([h.generalized_impulse for h in hits], axis=0)
        velocity = out[1].joint_qd
        record_property("velocity", velocity.tolist())
        print(method, device, rigid.backend, velocity[[2, 4, 6, 9]], impulse[[2, 4, 6, 9]])
        # Centered free sphere. Inertia = 2/5 m r², angular impulse = -r Jx.
        np.testing.assert_allclose(.15 * velocity[:3], impulse[:3], atol=2.e-6)
        assert velocity[2] == pytest.approx(1.5, abs=1.e-4)
        assert velocity[4] < -10.
        assert .4 * .15 * .04**2 * velocity[4] == pytest.approx(-.04 * impulse[0], abs=1.e-6)
        # Independently project the capsule's world impulse onto the actual hinge.
        cap, = (h for h in hits if h.shape == "rig::cap")
        load = np.array(cap.normal) * cap.normal_impulse + cap.tangent_impulse
        angular = np.cross(np.array(cap.point) - [.5, 0, .081], load)[1]
        assert angular == pytest.approx(impulse[6], abs=1.e-6)
        assert velocity[6] < -10. and out[1].joint_q[7] < 0.
        # All four corners share one inertia, symmetric load produces no net spin.
        assert velocity[9] == pytest.approx(1.2, abs=1.e-5)
        np.testing.assert_allclose(velocity[10:], 0., atol=3.e-5)
        mass = 1. / s.particles.model.inverse_mass
        reaction = mass @ (out[0].velocity - a[0].velocity)
        for h in hits:
            assert np.linalg.norm(h.tangent_impulse) <= .25*h.normal_impulse + 1.e-7
            reaction += np.array(h.normal) * h.normal_impulse + h.tangent_impulse
        np.testing.assert_allclose(reaction, 0., atol=2.e-6)
        expected = velocity.copy()
        for _ in range(4):
            a, out = out, a
            r = pair.step(a, out, control, dt=.001)
            assert r.status == sim.StepStatus.ACCEPTED, r.reason
        assert out[1].time == pytest.approx((.005,))
        a = pair.reset()
        np.testing.assert_array_equal(a[0].velocity, 0.)
        np.testing.assert_array_equal(a[1].joint_qd, 0.)
        a[0].velocity[:, 2] = 2.
        a[0].velocity[:3, 0] = 1.
        out = s.state(), m.state()
        r = pair.step(a, out, control, dt=.001)
        assert r.status == sim.StepStatus.ACCEPTED, r.reason
        np.testing.assert_allclose(out[1].joint_qd, expected, atol=1.e-6)
        # A failed readback after native integration must not publish the elastic
        # candidate. Both states must reset before this coupling can advance.
        with monkeypatch.context() as fault:
            advance = rigid._advance

            def lost_readback(*args):
                advance(*args)
                raise RuntimeError("lost readback")

            fault.setattr(rigid, "_advance", lost_readback)
            previous = a[0].position.copy()
            uncertain = pair.step(out, a, control, dt=.001)
            assert uncertain.status == sim.StepStatus.UNKNOWN
            np.testing.assert_array_equal(a[0].position, previous)
            with pytest.raises(RuntimeError, match="requires recovery"):
                pair.step(out, a, control, dt=.001)
        a = pair.reset()
        assert pair.step(a, (s.state(), m.state()), control, dt=.001).status == sim.StepStatus.ACCEPTED


@pytest.mark.parametrize("method", ["xpbd", "vbd"])
@pytest.mark.parametrize("device,tyx,graph", [
    ("cpu", True, False), pytest.param("cuda:0", True, False, marks=pytest.mark.cuda),
    pytest.param("cuda:0", False, False, marks=pytest.mark.cuda),
    pytest.param("cuda:0", True, True, marks=pytest.mark.cuda),
    pytest.param("cuda:0", False, True, marks=pytest.mark.cuda),
])
def test_batch_uses_one_step_reaction_and_recovers(device, tyx, graph, method, monkeypatch):
    from pathlib import Path

    tx = pytest.importorskip("tyx")
    if device != "cpu" and not tx.cuda.is_available():
        pytest.skip("CUDA required")
    if not tyx and not os.getenv("PHYMEO_PHYCORE_SOURCES"):
        pytest.skip("native payload required")
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    b.add_urdf(Path(sim.__file__).with_name("arm.urdf"), actuated_joints=("yaw",))
    arm = b.finalize(device=device)
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    center = np.array([.8125, -.375-.03125-.001, .15625])
    b.add_cloth_mesh(center + [[-.1, 0., -.1], [.1, 0., -.1], [0., 0., .2]],
                     [[0, 1, 2]], density=1500., thickness=.01, velocity=(0., 2., 0.),
                     young_modulus=3000., poisson_ratio=.3)
    elastic = b.finalize(device=device)
    # Measure the impulse relative to the same FP32 free-flight prediction.
    # Velocity is reconstructed from displacements at the cloth's offset.
    with sim.solvers.create_solver(method, elastic) as reference:
        free = elastic.state()
        receipt = reference.step(elastic.state(), free, elastic.control(), dt=.001)
        assert receipt.status is sim.StepStatus.ACCEPTED
        np.testing.assert_allclose(free.velocity[:, 1], 2., atol=np.spacing(np.float32(.40725))/.001, rtol=0.)
    with (sim.solvers.create_solver(method, elastic, cuda_graph=graph) as soft,
          sim.solvers.SolverPhyCore(arm, timestep=.001, use_mujoco_tyx=tyx,
                                     execution_mode="cuda_graph" if graph else "direct") as rigid,
          soft.couple_phycore_batch(rigid) as pair):
        rt = rigid.batch_execution()
        initial = pair.read_field("particle_position")
        pair.step()
        if graph:
            assert pair._whole.articulated
            assert pair._whole.replays == 1 and pair._whole.retries == 0
            assert pair._state is None and pair._contacts is None
        hit, = pair.read_rigid_contacts()
        first = rt.read_field("qvel")
        transferred = .45 * (free.velocity[:, 1].astype(float) - pair.read_field("particle_velocity")[:, 1]).mean()
        assert hit.normal_impulse == pytest.approx(transferred, abs=2.e-6)
        assert .5 * first[0, 1] == pytest.approx(transferred, abs=2.e-6)
        np.testing.assert_array_equal(rt.read_field("qfrc_applied"), 0.)
        pair.step()
        np.testing.assert_allclose(rt.read_field("qvel"), first, atol=2.e-6)
        with monkeypatch.context() as fault:
            def reject(ticket):
                # CUDA normally fuses completion and publication. Inject the
                # failure after real completion but before either side accepts.
                rt.complete_execution(ticket)
                raise RuntimeError("failed completion")

            fault.setattr(rt, "commit_execution", reject)
            with pytest.raises(RuntimeError, match="failed completion"):
                pair.step()
            assert not rt.has_pending
            np.testing.assert_allclose(rt.read_field("qvel"), first, atol=2.e-6)
            with pytest.raises(RuntimeError, match="reset"):
                pair.read_field("particle_position")
        pair.reset()
        np.testing.assert_array_equal(initial, pair.read_field("particle_position"))
        np.testing.assert_array_equal(rt.read_field("qvel"), 0.)
        pair.step(2)
        np.testing.assert_allclose(rt.read_field("qvel"), first, atol=2.e-6)
        # A previously staged command must participate in the step and
        # survive the reaction. Check the published command on both banks.
        pair.reset()
        storage = rt.storage_binding()
        command = np.full_like(rt.read_field("qfrc_applied"), .125)
        rt.begin_execution()
        storage.borrow("qfrc_applied", rt.writable_bank, write=True).assign(command, stream=storage.stream)
        pair.step()
        if graph:
            assert pair._whole.replays == 1 and pair._whole.retries == 0
            assert pair._state is None
        assert pair.progress["normal_impulse_ns"] > 0.
        np.testing.assert_array_equal(rt.read_field("qfrc_applied"), command)
        pair.step()
        np.testing.assert_array_equal(rt.read_field("qfrc_applied"), command)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
def test_nearly_coincident_normal_rows(tmp_path, device):
    # Shared vertex and two nearby edge witnesses. In this patch relaxing
    # one triangle at a time leaves a separating contact carrying impulse.
    tx = pytest.importorskip("tyx")
    if device != "cpu" and not tx.cuda.is_available():
        pytest.skip("CUDA required")

    n = np.array([0., 0., 1.])
    jac = n[:, None]
    shape = np.array([[1., 0., 0.], [.994, .006, 0.], [.994, 0., .006]])
    rows = [(None, None, np.arange(3), w, n, jac, jac @ jac.T + np.eye(3)*(w@w), 0., 0., np.zeros(3))
            for w in shape]
    model, _ = build(tmp_path, device)
    with sim.solvers.SolverXPBD(model) as solver:
        solver.step(model.state(), model.state(), model.control(), dt=.001)
        solver._backend.project_rigid(rows, np.ones((1, 1)), np.ones(3), np.array([-1.]),
                                      np.zeros((3, 3)), np.zeros(1), 100, 0)
        values = np.array([row[9]@n for row in rows])
    gap = (1. + shape @ shape.T) @ values - 1.
    assert min(values) >= 0. and min(gap) >= -1.e-8
    np.testing.assert_allclose(values * gap, 0., atol=1.e-8)


@pytest.mark.parametrize("device,tyx,graph", [
    ("cpu", True, False), pytest.param("cuda:0", True, False, marks=pytest.mark.cuda),
    pytest.param("cuda:0", False, False, marks=pytest.mark.cuda),
    pytest.param("cuda:0", True, True, marks=pytest.mark.cuda),
    pytest.param("cuda:0", False, True, marks=pytest.mark.cuda),
])
def test_compiled_convex_tip_impulse(tmp_path, device, tyx, graph):
    tx = pytest.importorskip("tyx")
    if device != "cpu" and not tx.cuda.is_available():
        pytest.skip("CUDA required")
    if not tyx and not os.getenv("PHYMEO_PHYCORE_SOURCES"):
        pytest.skip("native payload required")
    path = tmp_path / "tool.xml"
    path.write_text("""<mujoco>
      <option timestep=".001" gravity="0 0 0"/>
      <asset><mesh name="tip" vertex="0 0 0  .03 0 .06  0 .03 .06  -.03 -.03 .06"/></asset>
      <worldbody><body name="tool" pos="0 0 .001">
        <joint name="slide" type="slide" axis="0 0 1"/>
        <inertial pos="0 0 .04" mass=".15" diaginertia=".001 .001 .001"/>
        <geom name="punch" type="mesh" mesh="tip"/>
      </body></worldbody></mujoco>""")
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    b.add_mjcf(path, name="tool")
    model = b.finalize(device=device)
    cloth = sim.ModelBuilder(gravity=(0, 0, 0))
    cloth.add_cloth_mesh([[-.1, -.1, 0], [.1, -.1, 0], [0, .2, 0]], [[0, 1, 2]],
                         density=1500., thickness=.01, young_modulus=3000., poisson_ratio=.3)
    sheet = cloth.finalize(device=device)
    for method in ("xpbd", "vbd"):
        with (sim.solvers.create_solver(method, sheet) as soft,
              sim.solvers.SolverPhyCore(model, use_mujoco_tyx=tyx,
                                        execution_mode="cuda_graph" if graph else "direct") as rigid,
              soft.couple_phycore(rigid) as pair):
            a, out = (sheet.state(), model.state()), (sheet.state(), model.state())
            a[0].velocity[:, 2] = 2.
            command = model.control()
            r = pair.step(a, out, (sheet.control(), command), dt=.001)
            assert r.status == sim.StepStatus.ACCEPTED, r.reason
            hit, = r.diagnostics["rigid_mesh_contacts"]
            assert hit.shape == "tool::punch"
            # 0.45 kg membrane and 0.15 kg tool share the post-impact speed.
            assert hit.normal_impulse == pytest.approx(.225, abs=2.e-6)
            np.testing.assert_allclose(hit.point, [0., 0., .001], atol=2.e-6)
            np.testing.assert_allclose(out[1].joint_qd, 1.5, atol=2.e-6)
            np.testing.assert_allclose(out[0].velocity[:, 2], 1.5, atol=2.e-6)
            # The same command object must not retain the last mesh reaction
            # after the coupled clock is released.
            pair.close()
            free = model.state()
            assert rigid.step(out[1], free, command, dt=.001).status == sim.StepStatus.ACCEPTED
            np.testing.assert_allclose(free.joint_qd, 1.5, atol=2.e-6)


@pytest.mark.parametrize("device,cloth,offset,graph", [
    ("cpu", False, 0., False), ("cpu", True, .006, False),
    pytest.param("cuda:0", False, 0., False, marks=pytest.mark.cuda),
    pytest.param("cuda:0", False, 0., True, marks=pytest.mark.cuda),
])
def test_motorized_grip(device, cloth, offset, graph, monkeypatch):
    """Shared-edge contacts and subnormal displacements on a symmetry axis."""
    import runpy
    from pathlib import Path

    tx = pytest.importorskip("tyx")
    if device != "cpu" and not tx.cuda.is_available():
        pytest.skip("CUDA required")
    if not cloth:
        # Direct and replay encountered different near-dependent contact
        # patches at steps 59 and 20. Neither should require a host solve.
        from phymeo.sim import _elastic_friction

        def unexpected_fallback(*args):
            pytest.fail("unexpected host friction refinement")

        monkeypatch.setattr(_elastic_friction, "friction_patch", unexpected_fallback)
    example = Path(__file__).resolve().parents[2] / "examples" / "elastic_grip.py"
    lift = runpy.run_path(str(example))["lift"]
    dz = lift(device, "vbd", cloth, True, .8, offset, graph=graph)
    assert dz == pytest.approx(.00582 if cloth else .00381, abs=5.e-5)
