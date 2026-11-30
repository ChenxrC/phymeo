"""Collector contracts at physical and action-repeat boundaries, using a CPU bank double."""

from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def collector(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("mujoco")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    module = import_module("_panda_full_assembly_rollout")

    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(()))

        def value(self, obs):
            # The test bank advances joint 0 by one on each accepted solve.
            return obs[:, 0] * torch.pi

        def sample(self, obs, deterministic):
            raw = obs.new_zeros((len(obs), 16))
            return raw, raw, obs.new_zeros(len(obs)), self.value(obs)

    class Frames:
        def read(self, q):
            xyz = q[:, :3].clone()
            pair = (xyz, torch.eye(3).expand(len(q), 3, 3))
            return (pair, pair, pair), xyz

    class Reward:
        def reset(self, worlds, device):
            self.ticks = []

        def step(self, *, tick, qpos, **kw):
            self.ticks.append(tick)
            lane = torch.arange(len(qpos))
            # Each tick offers reward in every lane, so the collector must mask
            # inactive lanes even though this measurement double ignores them.
            success = (lane == 3) & (tick >= 2)
            safe = ~((lane == 4) & (tick >= 0))
            flags = dict.fromkeys(("valid", "hand_contact_seen", "seat_witness", "opened", "pad_unloaded",
                                   "hand_unloaded", "foreign_normal_clear", "released", "withdrawn", "shoulder_bearing",
                                   "board_bearing", "holding"),
                                  torch.ones_like(safe))
            return torch.ones(len(lane)), dict(flags, success=success, new_success=success, safe=safe,
                                               dwell_s=torch.zeros(len(lane)), separation_gain_m=torch.full((len(lane),), .05))

    class View:
        def __init__(self, bank, shape):
            self.bank, self.shape = bank, shape
            self.data = torch.zeros(shape)

        def copy_to_torch(self, out):
            out.copy_(self.data)
            self.bank.counts["tyx_to_torch_bytes"] += 4*out.numel()

        def copy_from_torch(self, values):
            self.data.copy_(values)
            self.bank.counts["torch_to_tyx_bytes"] += 4*values.numel()

    class Bank:
        def __init__(self, worlds, rejection):
            self.rejection, self.masks = rejection, []
            self.counts = dict.fromkeys(("resident_steps", "masked_steps", "accepted_world_steps", "isolated_world_steps",
                                         "inactive_world_steps", "resident_resets", "failed_batches", "uploaded_bytes",
                                         "downloaded_bytes", "status_downloaded_bytes", "explicit_readback_bytes",
                                         "torch_to_tyx_bytes", "tyx_to_torch_bytes", "tyx_to_tyx_bytes",
                                         "launched_kernels", "completed_kernels"), 0)
            self.views = {name: View(self, (worlds, n)) for name, n in
                          (("qpos", 23), ("qvel", 22), ("ctrl", 16), ("entry_bias", 22))}

        def report(self):
            return dict(self.counts, device_to_device_bytes=self.counts["torch_to_tyx_bytes"]+
                        self.counts["tyx_to_torch_bytes"])

        def step_masked(self, alive):
            tick = len(self.masks)
            self.masks.append(alive.tolist())
            assert not self.views["ctrl"].data[~alive].count_nonzero()
            codes = np.where(alive.numpy(), 0, -1).astype(np.int32)
            for world in self.rejection.get(tick, ()):
                assert codes[world] == 0
                codes[world] = 5
            for name in ("resident_steps", "masked_steps", "launched_kernels", "completed_kernels"):
                self.counts[name] += 1
            for name in ("downloaded_bytes", "status_downloaded_bytes", "torch_to_tyx_bytes"):
                self.counts[name] += codes.nbytes
            for name, code in (("accepted_world_steps", 0), ("isolated_world_steps", 5), ("inactive_world_steps", -1)):
                self.counts[name] += int((codes == code).sum())
            self.views["qpos"].data[:, 0] += torch.tensor(codes == 0)
            return self.views, codes

    def collect(worlds, rejection, training=True, release_curriculum=False):
        bank = Bank(worlds, rejection)
        model = SimpleNamespace(jnt_range=np.tile([-2., 2.], (16, 1)), actuator_trnid=np.arange(16)[:, None],
                                actuator_ctrlrange=np.tile([-20., 20.], (16, 1)))
        rows = [SimpleNamespace(target=np.zeros(16), bias=np.zeros(16), state_id=str(i), stage="fork")
                for i in range(worlds)]
        batch = SimpleNamespace(rows=rows, episode_ids=[f"episode-{i}" for i in range(worlds)])
        initial = dict.fromkeys(range(worlds), SimpleNamespace(q=np.zeros(23), v=np.zeros(22)))
        reader = SimpleNamespace(read=lambda: {}, buffers={}, weight_n=1.)
        reward = Reward()
        result = module._collect(model, bank, bank.views, batch, initial, Policy(), Frames(), reader, reward,
                                 decisions=3, repeat=2, training=training, release_curriculum=release_curriculum)
        return *result, bank, reward

    return collect


@pytest.mark.parametrize("training", [True, False])
def test_row_quarantine_keeps_only_measured_decisions_and_real_terminal_scores(collector, training):
    records, outcomes, report, bank, reward = collector(6, {0: [0], 3: [1], 4: [2]}, training=training)
    assert outcomes == [None, None, None, True, False, False]
    assert report["completed_episodes"] == report["numerical_interruptions"] == 3
    assert report["true_terminals"] == 2
    assert report["successes"] == report["safety_failures"] == report["timeouts"] == 1
    assert report["success_rate"] == pytest.approx(1/3)
    assert report["mean_return"] == pytest.approx((3+1+6)/3)
    assert report["active_decisions"] == 9
    assert report["accepted_world_steps"] == 17
    assert not report["reproduced_world_2186_tick_537"]
    assert [(e["world"], e["input_tick"], e["code"], e["episode_id"]) for e in report["numerical_events"]] == [
        (0, 0, 5, "episode-0"), (1, 3, 5, "episode-1"), (2, 4, 5, "episode-2")]
    assert bank.views["qpos"].data[:, 0].tolist() == [0., 3., 4., 3., 1., 6.]
    assert bank.masks[1] == [False, True, True, True, False, True]
    assert bank.masks[3] == [False, True, True, False, False, True]
    assert reward.ticks == list(range(6))
    assert report["reward_mode"] == "sparse"
    gates = report["release_diagnostics"]
    assert gates["worlds_ever"]["seat_witness"] == 5  # World zero never had an accepted contact/input.
    assert gates["worlds_ever"]["success"] == 1
    assert sum(gates["first_missing_completed_failures"].values()) == 2
    assert ("worlds" in gates) == (not training)
    if not training:
        assert records == {}
        return
    assert records["active"].T.tolist() == [
        [False, False, False], [True, False, False], [True, True, False],
        [True, True, False], [True, False, False], [True, True, True]]
    assert records["terminated"].nonzero().tolist() == [[0, 4], [1, 3]]
    assert records["truncated"].nonzero().tolist() == [[0, 1], [1, 2], [2, 5]]
    assert not records["reward"][~records["active"]].count_nonzero()
    _, returns = import_module("_panda_full_assembly_ppo").masked_gae(
        *(records[k] for k in ("reward", "value", "next_value", "active", "terminated", "truncated")),
        gamma=.5, lam=1.)
    # The third physical step in world 1 was accepted, but its action-repeat
    # did not complete. Its earlier transition bootstraps at q=2, never q=3.
    assert returns[0, 1].item() == pytest.approx(2.+.5*2.)
    assert returns[1, 2].item() == pytest.approx(2.+.5*4.)
    assert returns[1, 3].item() == pytest.approx(1.)


def test_eval_with_training_curriculum_requested_still_uses_sparse_reward_only(collector):
    _, outcomes, report, _, _ = collector(6, {}, training=False, release_curriculum=True)
    assert outcomes == [False, False, False, True, False, False]
    assert report["reward_mode"] == "sparse"
    assert report["mean_return"] == report["mean_sparse_return"]
    assert report["mean_auxiliary_return"] == 0.
    assert report["release_diagnostics"]["worlds"][3]["first_ticks"][-1] == 2


def test_training_auxiliary_credit_uses_only_complete_transitions(collector, monkeypatch):
    module = import_module("_panda_full_assembly_rollout")
    t = module.torch

    class FixedProgress:
        contract = {}

        def __init__(self, torch, worlds, device, weight, dt):
            self.bound = self.revoked = torch.zeros(worlds, dtype=torch.bool, device=device)

        def observe(self, active, info, poses, loads, qvel):
            return active.to(t.float32)*.1

    monkeypatch.setattr(module, "ReleaseProgress", FixedProgress)
    records, outcomes, report, _, _ = collector(6, {0: [0], 3: [1], 4: [2]}, release_curriculum=True)
    assert outcomes == [None, None, None, True, False, False]
    assert report["reward_mode"] == "sparse_plus_release_progress"
    assert report["mean_sparse_return"] == pytest.approx(10./3.)
    assert report["mean_auxiliary_return"] == pytest.approx(1./3.)
    assert report["mean_return"] == pytest.approx(11./3.)
    # World 1's accepted third physics tick belongs to an incomplete decision.
    assert report["release_progress"]["sum_on_complete_transitions"] == pytest.approx(1.6)
    assert records["reward"][0, 1].item() == pytest.approx(2.2)
    assert records["reward"][1, 1].item() == 0.


def test_every_first_solver_attempt_rejected_has_no_episode_or_sample(collector):
    records, outcomes, report, bank, reward = collector(2, {0: [0, 1]})
    assert outcomes == [None, None]
    assert not records["active"].any()
    assert record_shape(records) == (1, 2)
    assert report["active_decisions"] == report["timeouts"] == report["safety_failures"] == 0
    assert report["completed_episodes"] == report["accepted_world_steps"] == 0
    assert report["mean_return"] is report["success_rate"] is None
    assert report["transport"]["isolated_world_steps"] == 2
    assert len(bank.masks) == 1
    assert reward.ticks == []


def record_shape(records):
    return tuple(records["active"].shape)
