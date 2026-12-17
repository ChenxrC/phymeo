"""Candidate isolation and publication on the PhyCore model binding."""

import os
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest

from phymeo import sim
from phymeo.backends._phycore_owners import MultibodyOwner


def scene(device="cpu"):
    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    arm = builder.add_urdf(Path(sim.__file__).with_name("arm.urdf"))
    builder.set_drive(arm, kp=(12, 8), kd=(2, 1), effort_limit=(12, 8))
    model = builder.finalize(device=device)
    control = model.control()
    control.set_joint_targets(arm, q=(0.3, 0.1))
    return model, control, builder.lookup(arm, "joint", "yaw")


@pytest.mark.tyx
@pytest.mark.parametrize(
    "mode",
    [
        "cpu",
        pytest.param("tyx", marks=pytest.mark.cuda),
        pytest.param("native", marks=pytest.mark.cuda),
    ],
)
def test_trial_then_commit_matches_regular_pd_substeps(mode):
    tx = pytest.importorskip("tyx")
    from tyx.compat import warp as wp

    if mode != "cpu" and not tx.cuda.is_available():
        pytest.skip("requires CUDA")
    if mode == "native" and not os.environ.get("PHYMEO_PHYCORE_SOURCES"):
        pytest.skip("requires the native PhyCore CUDA payload")
    m, u, yaw = scene("cpu" if mode == "cpu" else "cuda:0")
    with (
        wp.use_cpu_mode("cpu_llvm") if mode == "cpu" else nullcontext(),
        sim.solvers.SolverPhyCore(
            m, use_mujoco_tyx=mode != "native", contact_observations=True
        ) as s,
    ):
        a, b = m.state(), m.state()
        assert s.step(a, b, u).status is sim.StepStatus.ACCEPTED
        initial = b.snapshot()
        assert s.step_interval(b, a, u, dt=0.003).status is sim.StepStatus.ACCEPTED
        expected = a.snapshot()
        first, second = s.reset(), m.state()
        assert s.step(first, second, u).status is sim.StepStatus.ACCEPTED
        old = s.observe_joint_effort(second, yaw)
        with pytest.raises(ValueError, match="multiple"):
            s.trial_step(second, first, u, dt=0.0015)
        preview = s.trial_step(second, first, u, dt=0.003)
        assert preview.time == expected.time
        assert preview.stamps == second.stamps
        np.testing.assert_array_equal(preview.joint_qd, expected.joint_qd)
        np.testing.assert_array_equal(second.joint_q, initial.joint_q)
        assert first.time == (0.0,)
        assert s.observe_joint_effort(second, yaw) == old
        for operation in (s.step, s.trial_step):
            with pytest.raises(RuntimeError, match="flight"):
                operation(second, first, u)
        with pytest.raises(RuntimeError, match="during"):
            s.reset()
        with pytest.raises(RuntimeError):
            first.copy_from(second)
        s.rollback()
        with pytest.raises(RuntimeError, match="no pending"):
            s.commit()
        assert s.observe_joint_effort(second, yaw) == old
        assert second.time == (0.001,) and first.time == (0.0,)
        again = s.trial_step(second, first, u, dt=0.003)
        np.testing.assert_array_equal(again.joint_q, preview.joint_q)
        again.joint_q[:] = 123
        u.set_external_joint_effort(yaw, 12.0)
        result = s.commit()
        assert result.status is sim.StepStatus.ACCEPTED
        assert result.progress[0].completed_substeps == 3
        assert first.stamps[0].tick == 2
        np.testing.assert_array_equal(first.joint_q, expected.joint_q)
        np.testing.assert_array_equal(first.drive_effort, expected.drive_effort)
        assert s.observe_joint_effort(first, yaw).external == 0
        assert s.observe_constraints(first).sample_time == pytest.approx(0.003)
        with pytest.raises(RuntimeError, match="no pending"):
            s.rollback()
        assert s.step(first, second, u).status is sim.StepStatus.ACCEPTED
        assert s.observe_joint_effort(second, yaw).external == 12.0


@pytest.mark.tyx
def test_bad_trial_discard_and_ambiguous_commit(monkeypatch):
    pytest.importorskip("tyx")
    from tyx.compat import warp as wp

    m, u, _ = scene()
    a, out = m.state(), m.state()
    with wp.use_cpu_mode("cpu_llvm"), sim.solvers.SolverPhyCore(m) as solver:
        original = solver._owner.advance_trial

        def bad(effort, *, last):
            original(effort, last=last)
            if last:
                raise RuntimeError("readback failed after advance")

        with monkeypatch.context() as patch:
            patch.setattr(solver._owner, "advance_trial", bad)
            result = solver.trial_step(a, out, u, dt=0.002)
            assert result.status is sim.StepStatus.REJECTED
            assert result.advanced_dt == (0.0,) and not any(result.reset_required)
        assert a.time == out.time == (0.0,)
        assert solver.trial_step(a, out, u).time == (0.001,)
        commit = solver._owner.commit_trial

        def fail():
            commit()
            raise RuntimeError("lost acknowledgement")

        monkeypatch.setattr(solver._owner, "commit_trial", fail)
        result = solver.commit()
        assert result.status is sim.StepStatus.UNKNOWN and result.reset_required == (True,)
        assert out.stamps == ()
        with pytest.raises(RuntimeError, match="recovery"):
            solver.step(a, out, u)
        fresh = solver.reset()
        solver.trial_step(fresh, out, u)
    # Closing an unresolved trial releases both caller-owned buffers.
    out.copy_from(fresh)


def test_native_owner_retains_one_ticket_across_substeps():
    """Exercise the native adapter's command and bank protocol without a binary payload."""

    class Runtime:
        stream = None
        active_bank = 0
        pending_execution = None
        writable_bank = None
        observation_bank = 1

        def __init__(self):
            self.calls = []
            self.efforts = []

        def begin_execution(self):
            assert self.pending_execution is None
            self.pending_execution = object()
            self.writable_bank = 1
            self.calls.append("begin")
            return self.pending_execution

        def prepare_command_update(self, ticket):
            assert ticket is self.pending_execution
            self.writable_bank = 1
            self.calls.append("command")

        def borrow(self, name, bank, *, write=False):
            if write:
                assert name == "qfrc_applied" and bank == self.writable_bank == 1
            else:
                assert bank == self.observation_bank and name == "time"
            return self

        def assign(self, effort, *, stream):
            self.efforts.append(effort)

        def numpy(self, *, stream):
            return np.array([len(self.efforts)])

        def enqueue_step(self, ticket, *, execution_mode):
            assert execution_mode == "direct"
            assert ticket is self.pending_execution
            self.writable_bank = None
            self.calls.append("enqueue")

        def complete_execution(self, ticket):
            assert ticket is self.pending_execution
            self.calls.append("complete")

        def discard_execution(self, ticket):
            assert ticket is self.pending_execution
            self.pending_execution = None
            self.calls.append("discard")

        def accept_execution(self, ticket):
            assert ticket is self.pending_execution and self.calls[-1] == "complete"
            self.pending_execution = None
            self.active_bank = 1
            self.calls.append("accept")

    owner = MultibodyOwner.__new__(MultibodyOwner)
    owner.execution_mode = "direct"
    rt = owner.storage = owner.runtime = Runtime()
    owner.begin_trial()
    owner.advance_trial(1, last=False)
    assert owner.read("time", trial=True)[0] == 1
    owner.advance_trial(2, last=True)
    assert rt.active_bank == 0
    assert rt.calls == ["begin", "enqueue", "command", "enqueue", "complete"]
    owner.discard_trial()
    assert rt.active_bank == 0 and rt.pending_execution is None
    owner.begin_trial()
    owner.advance_trial(3, last=True)
    owner.commit_trial()
    assert rt.active_bank == 1 and rt.pending_execution is None
    assert rt.efforts == [1, 2, 3]
