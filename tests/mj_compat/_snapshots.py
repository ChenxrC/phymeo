import numpy as np
import pytest

from phymeo.backends.mujoco_runtime import MuJoCoControl


def same(left, right):
    assert set(left) == set(right)
    for key in left:
        for field in ("q", "v", "ctrl", "act"):
            np.testing.assert_array_equal(getattr(left[key], field), getattr(right[key], field))
        assert (left[key].time, left[key].tick) == (right[key].time, right[key].tick)
        for field in ("ctrl", "qfrc_applied", "xfrc_applied"):
            np.testing.assert_array_equal(
                getattr(left[key].held_control, field), getattr(right[key].held_control, field)
            )


def assert_complete_equal(left, right):
    same(left, right)
    for key in left:
        a, b = left[key].last_step, right[key].last_step
        if a is None or b is None:
            assert a is b
            continue
        for field in (
            "ids",
            "gear",
            "row_offsets",
            "dof_indices",
            "moment",
            "input_control",
            "clamped_control",
            "raw_force",
            "scalar_force",
            "generalized_force",
        ):
            np.testing.assert_array_equal(
                getattr(a.transmission, field), getattr(b.transmission, field)
            )
        for field in ("qfrc_actuator", "qfrc_constraint"):
            np.testing.assert_array_equal(getattr(a, field), getattr(b, field))


def _stored(packet):
    return MuJoCoControl(
        np.asarray(packet.ctrl, np.float32),
        qfrc_applied=np.asarray(packet.qfrc_applied, np.float32),
        xfrc_applied=np.asarray(packet.xfrc_applied, np.float32),
    )


def _deps():
    mj = pytest.importorskip("mujoco")
    pytest.importorskip("tyx")
    assert mj.__version__ == "3.3.7"
    return mj
