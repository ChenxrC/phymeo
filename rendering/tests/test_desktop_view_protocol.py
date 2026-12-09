"""Desktop camera calibration and presentation without a simulation asset or a display."""
from pathlib import Path
from queue import Queue
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from phymeo_rendering.scene import Pose


def test_calibrated_pose_reaches_custom_capture_at_its_original_tick(monkeypatch):
    pytest.importorskip("tkinter")
    pytest.importorskip("PIL.ImageTk")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from view_eight_studio import _render_loop

    original = Pose((0., 0., 1.25))
    moved = Pose((.1, -.2, 1.25))
    camera = SimpleNamespace(world_pose=original, width=8, height=6, fx_px=7., fy_px=6.,
                             near_m=.01, far_m=3.)
    captured = []

    class Backend:
        last_tick = 16
        scene_entries = (("Tool", "part"),)

        def desktop_camera_specs(self):
            return ((camera, .6),)

        def capture_view(self, index, tick, *, pose):
            captured.append((index, tick, pose))
            return np.full((6, 8, 3), tick, np.uint8)

        def close(self):
            captured.append("closed")

    requests, replies = Queue(), Queue()
    requests.put((0, 12, 3, 0., Event(), moved, 2))
    requests.put(None)
    _render_loop(None, requests, replies, Event(), lambda _: Backend(), 1)
    ready, frame, stopped = (replies.get_nowait() for _ in range(3))
    assert ready[:3] == ("ready", 16, Backend.scene_entries)
    assert ready[3][0].pose == original and ready[4] == ((8, 6, 7., 6.),)
    assert frame[:5] == ("frame", 0, 12, 3, 12)
    assert frame[5].size == (8, 6) and frame[8] == 2
    assert captured == [(0, 12, moved), "closed"] and stopped == ("stopped",)
