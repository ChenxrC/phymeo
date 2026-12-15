"""The screw SGS bank isolates physical sources and represents partial progress only at reset."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def screw(monkeypatch):
    pytest.importorskip("mujoco")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"examples"))
    import _panda_screw_sgs_bank
    return _panda_screw_sgs_bank


def test_training_reader_refuses_prior_blind_policy_trajectory_before_opening_archive(screw,tmp_path):
    receipt = tmp_path/"report.json"
    receipt.write_text(json.dumps(dict(schema="panda-multiturn-musa-v1", source_role="evaluation",
                                       source=dict(trace_sha256=screw.EVAL_SHA))))
    with pytest.raises(ValueError,match="MUSA02 training"):
        screw._training_replay(None,tmp_path/"unopened.npz",receipt)
    with pytest.raises(ValueError,match="matching receipt"):
        screw._training_replay(None,None,receipt)


def test_gpu_state_reader_never_loads_policy_channels_and_checks_successors(screw,tmp_path):
    n = 4
    states = np.arange((n+1)*18,dtype=np.float32).reshape(n+1,18)
    src = dict(trace_sha256=screw.TRAIN_SHA, source_tick=22)
    scene = SimpleNamespace(xml_sha256="screw", provenance=src, timestep=.002, initial_qpos=states[0],
                            initial_qvel=states[0])
    values = dict(input_tick=np.arange(n),time_s=.002*np.arange(n),next_time_s=.002*np.arange(1,n+1),
                  qpos=states[:-1], qvel=states[:-1], next_qpos=states[1:].copy(), next_qvel=states[1:],
                  pad_normal_n=np.ones((n,2)),pad_contact_count=np.ones((n,2),dtype=int),
                  decision_action=np.array([{"never read this field"}],dtype=object),
                  target=np.array([{"nor this field"}],dtype=object))
    archive, report = tmp_path/"train.npz", tmp_path/"report.json"
    def write():
        np.savez(archive,**values)
        checksum = hashlib.sha256(archive.read_bytes()).hexdigest()
        report.write_text(json.dumps(dict(schema="panda-multiturn-musa-v1", source_role="training", source=src,
              scene_sha256="screw", device="Moore Threads S4000", physical_steps=n, trace_sha256=checksum,
              launched_kernels=40, completed_kernels=40, contact_phase="tyx-euler-input-constraint-evaluation")))
        return checksum
    digest = write()
    read, actual = screw._training_replay(scene,archive,report)
    assert actual == digest and "decision_action" not in read and "target" not in read
    np.testing.assert_array_equal(read["qvel"],states[:-1])
    values["next_qpos"][0,1] += 1.
    write()
    with pytest.raises(ValueError,match="discontinuous"):
        screw._training_replay(scene,archive,report)


def test_measured_sources_static_legal_resets_and_sampler_recovery(screw):
    from _panda_full_assembly_bank import AssemblySampler
    from _panda_multiturn_scene import ANGLE, DEPTH, build_multiturn_scene

    root = Path(__file__).resolve().parents[1]/"artifacts/s4000-panda-grasp-insert-20261126"
    inputs = [(root/f"{n}-scene.xml", root/f"{n}-closed.npz", root/f"{n}-summary.json")
              for n in ("musa02","cpu03")]
    if not all(p.is_file() for files in inputs for p in files):
        pytest.skip("requires both original seated physical sources")
    train = build_multiturn_scene(*inputs[0])
    blind = build_multiturn_scene(*inputs[1],training_source=False)
    with pytest.raises(ValueError,match="MUSA02 training and CPU03"):
        screw.build_screw_bank(blind,train)
    bank = screw.build_screw_bank(train,blind)
    manifest = bank.manifest
    assert manifest["training_gpu_trace_sha256"] is None
    assert len(bank.train) == manifest["train_state_count"] == 12
    assert len(bank.holdout) == manifest["holdout_state_count"] == 6
    assert manifest["holdout_by_start"] == {"full_loaded":3,"full_open":3}
    assert len({n["q_v_sha256"] for n in manifest["train"]+manifest["holdout"]}) == 18
    train_angles = sorted({round(row.start_angle_rad/(2*np.pi),3) for row in bank.train})
    assert train_angles == [0.,.08,.92,1.08,1.84,1.88]
    assert all(row.start_angle_rad == 0. for row in bank.holdout)
    for rows,notes,scene in ((bank.train,manifest["train"],train),(bank.holdout,manifest["holdout"],blind)):
        model = screw.mj.MjModel.from_xml_string(scene.xml)
        qa = list(scene.motor_qadr)
        a, z = int(model.joint(ANGLE).qposadr[0]), int(model.joint(DEPTH).qposadr[0])
        for row,note in zip(rows,notes,strict=True):
            assert row.goal_angle_rad == pytest.approx(4*np.pi) and row.goal_slide_m == pytest.approx(.003)
            assert row.qpos[a] == row.start_angle_rad
            assert row.qpos[z] == pytest.approx(screw.LEAD_M_PER_RAD*row.qpos[a],abs=1e-10)
            np.testing.assert_allclose(row.target[:14],row.qpos[qa[:14]])
            assert not row.qpos.flags.writeable and row.bias.shape == (16,)
            assert note["minimum_gap_m"] >= -.0015
            if row.stage.endswith("_open"):
                assert max(note["native_pad_normal_n"]) <= .0001 and min(note["actual_jaw_m"]) >= .0295
            else:
                assert min(note["native_pad_normal_n"]) > .02
    np.testing.assert_array_equal(bank.train[0].qvel,train.initial_qvel)
    np.testing.assert_array_equal(bank.holdout[0].qvel,blind.initial_qvel)
    q_wrist = blind.motor_qadr[13]
    np.testing.assert_allclose([r.qpos[q_wrist]-bank.holdout[0].qpos[q_wrist] for r in bank.holdout[::2]],
                               screw.BLIND_WRIST_OFFSETS)
    sampler = AssemblySampler(bank,mode="sgs",seed=9)
    drawn = sampler.sample(4)
    sampler.update(drawn,[True,False,None,True])
    restored = AssemblySampler.restore(bank,sampler.snapshot())
    assert restored.completed == 3 and restored.interrupted == 1
    assert restored.sample(8).episode_ids == sampler.sample(8).episode_ids
    assert restored.pending.indices == sampler.pending.indices
    assert {r.state_id for r in bank.validation(6).rows} == {r.state_id for r in bank.holdout}
