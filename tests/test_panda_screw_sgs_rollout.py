"""CPU tensor and native-FK contract checks for the resident sparse screw collector."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def screw(monkeypatch):
    pytest.importorskip("mujoco")
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"examples"))
    import _panda_screw_sgs_rollout
    return _panda_screw_sgs_rollout


def test_sparse_absolute_goal_stability_reset_and_one_shot(screw):
    t = screw.torch
    goal = t.full((4,), screw.GOAL_RAD)
    z = t.full_like(goal, screw.GOAL_M)
    start = t.tensor([0., 1.88, 1.97, 2.])*float(2*np.pi)
    check = screw.ScrewCompletion(start, (-.003, .006))
    live = t.ones(4, dtype=t.bool)
    # Arrival crosses the target at speed. Only subsequently held physical
    # intervals can satisfy the dwell. The last two starts are ineligible.
    award, unsafe = check.step(start, start*screw.LEAD_M_PER_RAD, goal, z, live)
    assert not award.any() and not unsafe.any()
    for _ in range(30):
        assert not check.step(goal, z, goal, z, live)[0].any()
    away = z+.0002
    assert not check.step(goal, z, goal, away, live)[0].any()
    assert not check.step(goal, away, goal, z, live)[0].any()
    for _ in range(49):
        assert not check.step(goal, z, goal, z, live)[0].any()
    award, _ = check.step(goal, z, goal, z, live)
    assert award.tolist() == [True, True, False, False]
    assert not check.step(goal, z, goal, z, live)[0].any()
    # Either endpoint outside the native travel safety envelope is terminal.
    assert check.step(goal, z, goal, z+.005, live)[1].all()


def test_signed_pad_moments_from_solved_slot_geometry(screw):
    t = screw.torch
    model = SimpleNamespace(geom=lambda name: SimpleNamespace(id={"part_handle": 2,
                                    screw.PAD_NAMES[0]: 7, screw.PAD_NAMES[1]: 9}[name]))
    def view(data):
        return SimpleNamespace(shape=data.shape, copy_to_torch=lambda out: out.copy_(data))
    # First wrench acts directly on the screw as geometry2. The second
    # acts on the pad as geometry2, hence its on-screw force reverses.
    rows = t.zeros(1, 3, 32)
    rows[0, :, 9] = t.tensor([1., -1., 0.])
    rows[0, :, 12:21] = t.eye(3).reshape(1, 9)
    wrench = t.tensor([[[3., 2., 0., 0., 0., .3], [4., 5., 0., 0., 0., -.4],
                         [900., 900., 900., 900., 900., 900.]]])
    data = dict(slot_ids=np.array([[0,0,7,2], [1,0,2,9], [2,0,2,15]], dtype=int),
                counts=view(t.tensor([[3, 2, 0]], dtype=t.int32)),
                contact_map=view(t.tensor([[[0,0,1], [1,1,1], [2,2,0]]], dtype=t.int32)),
                contact_wrench=view(wrench), normal_rows=view(rows))
    reader = screw.ScrewLoads(model, "cpu")
    origin = (t.zeros(1, 3), t.eye(3)[None])
    force, moment, valid = reader.read(SimpleNamespace(contact_buffers=lambda: data), origin)
    assert valid.tolist() == [True]
    np.testing.assert_array_equal(force, [[3., 4.]])
    np.testing.assert_allclose(moment, [[2.3, 5.4]], atol=1e-6)


def test_measured_fk_matches_native_and_action_observation_match_ppo(screw):
    from _panda_assembly_scene import _quaternion
    from _panda_grasp_insert_scene import build_scene
    from _panda_multiturn_scene import _from_measured_input
    from _panda_full_assembly_ppo import AssemblyActorCritic

    t, mj = screw.torch, screw.mj
    source = build_scene()
    orig = mj.MjModel.from_xml_string(source.xml)
    d = mj.MjData(orig)
    d.qpos[:] = source.initial_qpos
    mj.mj_kinematics(orig, d)
    entry = d.site("assembly_entry")
    basis = entry.xmat.reshape(3, 3)
    d.qpos[16:19] = entry.xpos-.019*basis[:, 2]+.001*basis[:, 0]
    d.qpos[19:23] = _quaternion(basis)
    scene = _from_measured_input(source.xml, orig, d.qpos.copy(), d.qvel.copy(), d.qpos[:16].copy(), {})
    model = mj.MjModel.from_xml_string(scene.xml)
    frames = screw.ScrewFrames(model, "cpu")
    q = t.tensor(np.stack([scene.initial_qpos]*2), dtype=t.float32)
    q[1, frames.qa[:14]] += t.linspace(-.23, .32, 14)
    q[1, frames.aq], q[1, frames.zq] = 9.2, .00225
    poses = frames.read(q)
    native = mj.MjData(model)
    for i in range(len(q)):
        native.qpos[:] = q[i].numpy()
        mj.mj_kinematics(model, native)
        for (xyz, rot), name in zip(poses, ("assembly_entry", "right_grasp_center", "part_grasp_center"), strict=True):
            np.testing.assert_allclose(xyz[i], native.site(name).xpos, atol=1e-6, rtol=0.)
            np.testing.assert_allclose(rot[i], native.site(name).xmat.reshape(3, 3), atol=1e-6, rtol=0.)
    qm = q[:, frames.qa]
    action = t.linspace(-1., 1., 16).repeat(2, 1)
    limits = t.tensor(model.jnt_range[model.actuator_trnid[:, 0]]).float()
    target = screw.motor_targets(qm, qm, action, limits)
    np.testing.assert_allclose(target[:, 13], (qm[:, 13]+.16*action[:, 13]).clamp(*limits[13]))
    np.testing.assert_allclose(target[:, 14:], .0175*(1.+action[:, 14:]), atol=1e-8)
    v, zero = t.zeros_like(qm), t.zeros(2)
    loads, moments = t.tensor([[2.,0.], [4.,8.]]), t.zeros(2, 2)
    obs, relative = screw.screw_observation(qm, v, target, q[:, frames.aq], q[:, frames.zq],
                  zero, zero, poses, loads, moments, t.ones(2, dtype=t.bool))
    assert obs.shape == (2, 85) and t.isfinite(obs).all()
    t.testing.assert_close(obs[:, 56:58], (loads/8.).tanh())
    again, _ = screw.screw_observation(qm, v, target, q[:, frames.aq], q[:, frames.zq], zero, zero,
                poses, loads, moments, t.ones(2, dtype=t.bool), previous_relative=relative, elapsed=.04)
    t.testing.assert_close(again[:, -6:], t.zeros(2, 6), atol=1e-5, rtol=0.)
    policy = AssemblyActorCritic()
    sampled, raw, logp, _ = policy.sample(obs)
    replay_logp, _, _ = policy.evaluate(obs, raw)
    assert sampled.shape == (2, 16)
    t.testing.assert_close(logp, replay_logp)


def test_rejected_partial_action_has_no_ppo_target_and_previous_action_bootstraps(screw):
    from _panda_full_assembly_ppo import AssemblyActorCritic, update_policy

    t, worlds = screw.torch, 3
    q = t.zeros(worlds, 18)
    q[:, 16] = .45
    data = dict(qpos=q, qvel=t.zeros_like(q), entry_bias=t.zeros_like(q), ctrl=t.zeros(worlds, 16))
    codes = np.array([[0,0,0], [0,0,0], [0,0,0], [5,0,0], [-1,7,0], [-1,-1,0]])
    counts = dict.fromkeys(("resident_steps", "accepted_world_steps", "masked_steps", "isolated_world_steps",
                            "inactive_world_steps", "failed_batches", "resident_resets", "qfrc_applied_submissions",
                            "status_downloaded_bytes", "explicit_readback_bytes", "uploaded_bytes", "downloaded_bytes",
                            "torch_to_tyx_bytes", "tyx_to_torch_bytes", "tyx_to_tyx_bytes", "device_to_device_bytes",
                            "launched_kernels", "completed_kernels"), 0)
    class View:
        def __init__(self, x):
            self.x, self.shape = x, x.shape
        def copy_to_torch(self, out):
            out.copy_(self.x)
            counts["tyx_to_torch_bytes"] += out.numel()*out.element_size()
        def copy_from_torch(self, value):
            self.x.copy_(value)
            counts["torch_to_tyx_bytes"] += value.numel()*value.element_size()
    buffers = {k: View(x) for k, x in data.items()}
    class Bank:
        def step_masked(self, active, *, qfrc_applied):
            code = codes[counts["resident_steps"]]
            np.testing.assert_array_equal(active.numpy(), code != -1)
            assert qfrc_applied.is_contiguous() and qfrc_applied.shape == (worlds, 18)
            assert not qfrc_applied[:, :16].any() and not qfrc_applied[~active].any()
            twist, axial = screw.passive_thread_forces(.45, 0., 0., 0.)
            np.testing.assert_allclose(qfrc_applied[active, 16].numpy(), twist, rtol=1e-6)
            np.testing.assert_allclose(qfrc_applied[active, 17].numpy(), axial, rtol=1e-6)
            for key in ("masked_steps", "resident_steps", "qfrc_applied_submissions", "launched_kernels", "completed_kernels"):
                counts[key] += 1
            counts["accepted_world_steps"] += int((code == 0).sum())
            counts["isolated_world_steps"] += int((code > 0).sum())
            counts["inactive_world_steps"] += int((code == -1).sum())
            counts["torch_to_tyx_bytes"] += 4*worlds*19
            counts["downloaded_bytes"] += 4*worlds
            counts["status_downloaded_bytes"] += 4*worlds
            return buffers, code
        def report(self):
            return dict(counts, device_name="CPU contract fixture", device_index=0,
                        device_to_device_bytes=counts["torch_to_tyx_bytes"]+counts["tyx_to_torch_bytes"])
    def frames_read(_q):
        pose = (t.zeros(worlds, 3), t.eye(3).expand(worlds, 3, 3))
        return (pose, pose, pose)
    ids = t.arange(16)
    frames = SimpleNamespace(qa=ids, va=ids, aq=16, av=16, zq=17, zv=17, read=frames_read)
    reader = SimpleNamespace(buffers={}, read=lambda *_: (t.zeros(worlds, 2), t.zeros(worlds, 2),
                                                           t.ones(worlds, dtype=t.bool)))
    model = SimpleNamespace(nq=18, nv=18, nu=16, actuator_ctrlrange=np.tile([-20.,20.], (16,1)),
                            jnt_range=np.tile([-3., 3.], (18,1)), actuator_trnid=np.c_[np.arange(16), np.zeros(16, int)],
                            joint=lambda _: SimpleNamespace(range=np.array([-.003, .006])))
    batch = SimpleNamespace(rows=[SimpleNamespace(state_id=str(i), target=np.zeros(16), bias=np.zeros(16),
                                   qpos=q[i].numpy(), qvel=np.zeros(18), stage="test") for i in range(worlds)])
    policy = AssemblyActorCritic()
    with t.no_grad():
        rec, outcomes, report = screw._collect(model, Bank(), buffers, batch, policy, frames, reader, 3, 2, True, 0.)
    assert outcomes == [None, None, False]
    assert report["accepted_world_steps"] == 13 and report["active_decisions"] == 6
    assert rec["active"].T.tolist() == [[True,False,False], [True,True,False], [True,True,True]]
    assert rec["truncated"].T.tolist() == [[True,False,False], [False,True,False], [False,False,True]]
    assert not rec["reward"].any() and not rec["terminated"].any()
    result = update_policy(policy, t.optim.Adam(policy.parameters()), rec, epochs=1, minibatch=6)
    assert result["samples"] == 6
