"""World-frame velocities for a pin sharing a translating and rotating board."""
import math
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def diagnostic(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"examples"))
    return torch, import_module("panda_release_motion_diagnostic")


@pytest.mark.parametrize("angle", [0., math.pi/2])
def test_shared_rigid_motion_has_zero_board_relative_velocity(diagnostic, angle):
    t, diagnostic = diagnostic
    dt = .002
    eye = t.eye(3, dtype=t.float64).unsqueeze(0)
    rotation = t.tensor([[[math.cos(angle), -math.sin(angle), 0.],
                          [math.sin(angle), math.cos(angle), 0.], [0., 0., 1.]]], dtype=t.float64)
    old = t.tensor([[.7, -.2, .4]], dtype=t.float64)
    new = old + t.tensor([[.001, -.002, .003]], dtype=t.float64)
    offset = t.tensor([[.04, .06, -.10]], dtype=t.float64)
    pin0, pin1 = old+offset, new+(rotation@offset.unsqueeze(-1)).squeeze(-1)
    board = diagnostic.board_point_velocity((old, eye), (new, rotation), pin1, dt)
    t.testing.assert_close((pin1-pin0)/dt-board, t.zeros_like(board), atol=1e-12, rtol=0.)
    # Pure pin motion at fixed board appears unchanged in the relative measurement.
    t.testing.assert_close(diagnostic.board_point_velocity((old, eye), (old, eye), pin1, dt), t.zeros_like(board))


def test_solver_gate_uses_actual_velocity_and_intervals_require_adjacent_accepted_inputs(diagnostic):
    t, diagnostic = diagnostic
    monitor = diagnostic.MotionStatistics(1, "cpu", .002)
    q, v = t.zeros(1, 23), t.zeros(1, 22)
    board = (t.zeros(1, 3), t.eye(3).unsqueeze(0))
    yes = t.tensor([True])
    for tick, active, vx in [(0, True, 0.), (1, True, .009), (2, True, .007), (3, False, 0.),
                             (4, True, .005), (6, True, .006), (7, True, .006)]:
        q[:, 16] = tick*.00004
        board[0][:, 0] = tick*.00004
        v[:, 16] = vx
        info = dict(valid=yes, released=yes, withdrawn=yes, board_bearing=yes, holding=t.tensor([abs(vx) <= .008]))
        monitor(tick=tick, active=t.tensor([active]), info=info, poses=(board,), qpos=q, qvel=v)
    batch = SimpleNamespace(rows=[SimpleNamespace(state_id="s")], episode_ids=["e"])
    row = monitor.report(batch, [False])[0]
    assert (row["qualified_inputs"], row["speed_gate_passing_inputs"]) == (6, 5)
    assert (row["comparable_inputs"], row["comparable_speed_gate_passing_inputs"]) == (3, 2)
    assert row["longest_qualified_s"] == .004
    assert row["longest_holding_s"] == .002
    vel = row["velocity"]
    assert vel["pin_solver"]["min_m_s"] == pytest.approx(.006)
    assert vel["pin_solver"]["mean_m_s"] == pytest.approx((.009+.007+.006)/3)
    assert vel["board_point"]["mean_horizontal_m_s"] == pytest.approx(.020)
    assert vel["pin_relative_pose_difference"]["mean_m_s"] == pytest.approx(0., abs=1e-8)
