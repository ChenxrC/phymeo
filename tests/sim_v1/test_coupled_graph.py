"""Whole-step graph, device ownership, contact impulse and retry."""
import os

import numpy as np
import pytest

from phymeo import sim

pytestmark = pytest.mark.cuda


def _slider(tmp_path, *, two=False):
    tx = pytest.importorskip("tyx")
    if not tx.cuda.is_available():
        pytest.skip("CUDA required")
    xml = tmp_path / "slider.xml"
    xml.write_text("""<mujoco>
      <option timestep=".001" gravity="0 0 0"/>
      <worldbody><body name="tool" pos="0 0 .041">
        <joint name="slide" type="slide" axis="0 0 1"/>
        <geom name="ball" type="sphere" size=".04" mass=".15"/>
      </body></worldbody></mujoco>""")
    if two:
        sphere = '<geom name="ball" type="sphere" size=".04" mass=".15"/>'
        xml.write_text(xml.read_text().replace(
            sphere, '<geom name="left" type="sphere" pos="-.02 0 0" size=".04" mass=".075"/>'
                    '<geom name="right" type="sphere" pos=".02 0 0" size=".04" mass=".075"/>'))
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    b.add_mjcf(xml, name="tool")
    hand = b.finalize(device="cuda:0")
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    b.add_cloth_mesh([[-.1, -.1, 0], [.1, -.1, 0], [0, .2, 0]], [[0, 1, 2]],
                     density=1500., thickness=.01, young_modulus=3000., poisson_ratio=.3,
                     velocity=(0., 0., 2.))
    return b.finalize(device="cuda:0"), hand


def _no_host(*args):
    pytest.fail("unexpected segmented execution")


def test_overflow_discards_both_candidates(tmp_path, monkeypatch):
    from phymeo.backends import _coupled_graph

    monkeypatch.setattr(_coupled_graph, "_MAX_ROWS", 1)
    sheet, hand = _slider(tmp_path, two=True)
    with (sim.solvers.create_solver("xpbd", sheet, cuda_graph=True) as soft,
          sim.solvers.SolverPhyCore(hand, use_mujoco_tyx=True, execution_mode="cuda_graph") as rigid,
          soft.couple_phycore(rigid) as pair):
        a, out = (sheet.state(), hand.state()), (sheet.state(), hand.state())
        receipt = pair.step(a, out, (sheet.control(), hand.control()), dt=.001)
        assert receipt.status == sim.StepStatus.ACCEPTED, receipt.reason
        assert pair._whole.replays == pair._whole.retries == 1
        hits = receipt.diagnostics["rigid_mesh_contacts"]
        assert len(hits) == 2
        assert sum(h.normal_impulse for h in hits) == pytest.approx(.225, abs=2.e-6)
        np.testing.assert_allclose(out[1].joint_qd, 1.5, atol=2.e-6)
        np.testing.assert_allclose(out[1].joint_q, .0015, atol=2.e-7)


def test_staged_overflow_restores_commands_and_clock(tmp_path, monkeypatch):
    from phymeo.backends import _coupled_graph

    sheet, hand = _slider(tmp_path, two=True)
    with (sim.solvers.create_solver("xpbd", sheet, cuda_graph=True) as soft,
          sim.solvers.SolverPhyCore(hand, use_mujoco_tyx=True, execution_mode="cuda_graph") as rigid,
          soft.couple_phycore_batch(rigid) as pair):
        runtime = rigid.batch_execution()
        storage = runtime.storage_binding()
        command = np.full_like(runtime.read_field("qfrc_applied"), 1.5)
        for capacity in (2, 1):
            monkeypatch.setattr(_coupled_graph, "_MAX_ROWS", capacity)
            runtime.begin_execution()
            storage.borrow("qfrc_applied", runtime.writable_bank, write=True).assign(command, stream=storage.stream)
            pair.step()
            assert pair._whole.retries == 2-capacity
            assert len(pair.read_rigid_contacts()) == 2
            np.testing.assert_array_equal(runtime.read_field("qfrc_applied"), command)
            fields = [runtime.read_field(k).copy() for k in ("qpos", "qvel", "time")]
            fields.append(pair.read_field("particle_velocity").copy())
            if capacity == 2:
                expected = fields
                pair.reset()
            else:
                for a, b in zip(fields, expected, strict=True):
                    np.testing.assert_allclose(a, b, rtol=0, atol=2.e-6)


@pytest.mark.slow
@pytest.mark.parametrize("tyx", [False, True])
@pytest.mark.parametrize("method,block", [("xpbd", False), ("vbd", True)])
def test_panda_articulated_graph(tyx, method, block, monkeypatch):
    import runpy
    from pathlib import Path

    tx = pytest.importorskip("tyx")
    if not tx.cuda.is_available() or (not tyx and not os.getenv("PHYMEO_PHYCORE_SOURCES")):
        pytest.skip("CUDA and corresponding backend required")
    from phymeo.backends.phycore_runtime import PhyCoreRuntime

    # Check the cache owner instead of imposing a machine-specific time limit.
    # The segmented reference and the coupled run use different rigid solvers.
    owners = {}
    recorded = []
    enqueue = PhyCoreRuntime._enqueue_step_work

    def observe(runtime, index, steps, **kwargs):
        if not kwargs.get("record", True):
            owner = tx.current_runtime()
            if runtime.step_graph_ready:
                assert owner is owners[id(runtime)]
                recorded.append(index)
            else:
                owners[id(runtime)] = owner
        return enqueue(runtime, index, steps, **kwargs)

    monkeypatch.setattr(PhyCoreRuntime, "_enqueue_step_work", observe)
    bench = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/benchmark_articulated_contact.py"))
    scene = bench["build"]("pad", block)
    _, data = bench["compare"](scene, method, tyx, 16, 0.)
    assert recorded == [0, 1]
    assert np.ptp(data["state"][:, -18]) > 1.e-4
    # Only the left finger is touching. Its sibling must get no direct impulse.
    assert np.max(np.abs(data["contacts"][:, -2])) > 1.e-6
    np.testing.assert_array_equal(data["contacts"][:, -1], 0.)


def test_graph_resident_batch(tmp_path, monkeypatch):
    sheet, hand = _slider(tmp_path)
    import tyx as tx
    with (sim.solvers.create_solver("xpbd", sheet, cuda_graph=True) as soft,
          sim.solvers.SolverPhyCore(hand, use_mujoco_tyx=True, execution_mode="cuda_graph") as rigid,
          soft.couple_phycore_batch(rigid) as pair):
        pair.enable_device_publication()
        runtime = rigid.batch_execution()
        monkeypatch.setattr(pair, "_trial", _no_host)
        monkeypatch.setattr(pair, "_predict_mesh", _no_host)
        initial = pair.read_field("particle_position")
        pair.step()
        plan = pair._whole
        assert plan.replays == 1 and plan.retries == 0
        assert pair._state is None and pair._contacts is None
        hit, = pair.read_rigid_contacts()
        assert hit.normal_impulse == pytest.approx(.225, abs=2.e-6)
        np.testing.assert_allclose(runtime.read_field("qvel"), 1.5, atol=2.e-6)
        np.testing.assert_array_equal(runtime.read_field("qfrc_applied"), 0.)
        pair.step(2)
        assert plan.uploads == 1 and plan.replays == 3
        assert pair._state is None and pair._contacts is None
        assert pair.progress["steps"] == 3
        np.testing.assert_allclose(runtime.read_field("qvel"), 1.5, atol=2.e-5)
        target = tx.empty(3, tx.vec3f, device="cuda:0")
        pair.copy_particle_field_into("particle_position", target)
        np.testing.assert_array_equal(target.numpy(), pair.read_field("particle_position"))
        pair.reset()
        np.testing.assert_array_equal(pair.read_field("particle_position"), initial)
        pair.step()
        assert pair.read_rigid_contacts()[0].normal_impulse == pytest.approx(.225, abs=2.e-6)


def test_graph_accept_edit_reject_retry(tmp_path):
    sheet, hand = _slider(tmp_path)
    with (sim.solvers.create_solver("vbd", sheet, cuda_graph=True) as soft,
          sim.solvers.SolverPhyCore(hand, use_mujoco_tyx=True, execution_mode="cuda_graph") as rigid,
          soft.couple_phycore(rigid, friction=.4) as pair):
        a, out = (sheet.state(), hand.state()), (sheet.state(), hand.state())
        ctrl = sheet.control(), hand.control()
        assert pair.step(a, out, ctrl, dt=.001).status == sim.StepStatus.ACCEPTED
        plan = pair._whole
        assert plan.replays == 1 and plan.uploads == 1
        a, out = out, a
        original = a[0].position.copy()
        a[0].position[:] = 0.
        out[0].position.fill(9.)
        assert pair.step(a, out, ctrl, dt=.001).status == sim.StepStatus.REJECTED
        np.testing.assert_array_equal(out[0].position, 9.)
        np.testing.assert_array_equal(out[1].joint_qd, 0.)
        a[0].position[:] = original
        a[0].velocity.fill(0.)
        ctrl[0].force[:, 0] = .15
        assert pair.step(a, out, ctrl, dt=.001).status == sim.StepStatus.ACCEPTED
        assert plan.uploads == 2 and plan.replays == 2 and plan.retries == 0
        np.testing.assert_allclose(out[0].velocity[:, 0], .001, atol=1.e-5)
        a = pair.reset()
        out = sheet.state(), hand.state()
        ctrl[0].force.fill(0.)
        assert pair.step(a, out, ctrl, dt=.001).status == sim.StepStatus.ACCEPTED
        assert pair._whole is not plan
        np.testing.assert_allclose(out[1].joint_qd, 1.5, atol=2.e-6)


@pytest.mark.parametrize("method", ["xpbd", "vbd"])
@pytest.mark.parametrize("cloth", [False, True])
def test_native_grip_one_replay_per_step(method, cloth, monkeypatch):
    import runpy
    from pathlib import Path

    tx = pytest.importorskip("tyx")
    if not tx.cuda.is_available() or not os.getenv("PHYMEO_PHYCORE_SOURCES"):
        pytest.skip("native CUDA payload required")
    from phymeo.sim._elastic_coupling import ElasticCoupling

    step = ElasticCoupling.step

    def check(pair, *args, **kwargs):
        previous = pair._whole.replays if pair._whole else 0
        receipt = step(pair, *args, **kwargs)
        assert pair._whole.replays == previous+1 and pair._whole.retries == 0
        assert pair._whole.uploads == 1
        return receipt

    monkeypatch.setattr(ElasticCoupling, "step", check)
    monkeypatch.setattr(ElasticCoupling, "_trial", _no_host)
    lift = runpy.run_path(str(Path(__file__).resolve().parents[2] / "examples/elastic_grip.py"))["lift"]
    dz = lift("cuda:0", method, cloth, False, .8, .006 if cloth else 0., graph=True)
    assert dz == pytest.approx(.00582 if cloth else .00381, abs=5.e-5)
