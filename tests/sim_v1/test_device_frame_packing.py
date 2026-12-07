"""H06 HOST packing equivalence; protocol doubles here are not physics oracles."""

from dataclasses import replace
from threading import RLock
from types import SimpleNamespace

import numpy as np
import pytest

from phymeo.backends._resident_tree_world import TreeWorldCheckpoint
from phymeo.sim import _device_tyx as module
from phymeo.training.resident_stepper import PhysicsStepFailure

NAMES = ("position", "velocity", "applied_effort", "generalized_applied")
LABELS = ("device q", "device qd", "device drive effort", "device generalized effort")


def checkpoint(values, *, tick=0):
    return TreeWorldCheckpoint(17, ("unchanged-topology",), tick, values[0], values[1], values[2],
                               (("unchanged-history",),), (("unchanged-control",),), values[3])


def original_pack(raw, nq, nv):
    """The former _read_actual four-call route, using its unchanged validator."""
    return tuple(module._native_bytes(getattr(raw, name), count, label)
                 for name, count, label in zip(NAMES, (nq, nv, nv, nv), LABELS, strict=True))


@pytest.mark.parametrize("count", [0, 1, 2, 8, 32])
def test_batch_pack_preserves_all_native_bits_without_per_field_revalidation(monkeypatch, count):
    bits = np.array([0, 0x80000000, 1, 0x80000001, 0x00800000, 0x80800000,
                     0x3dcccccd, 0x7f7fffff, 0xff7fffff], dtype=np.uint32)
    cells = bits.view(np.float32)
    raw = checkpoint(tuple(tuple(float(x) for x in np.resize(np.roll(cells, i), count))
                           for i in range(4)))
    expected = original_pack(raw, count, count)

    def redundant(*args, **kwargs):
        pytest.fail("valid equal-width fields must use the single batch validation")

    monkeypatch.setattr(module, "_native_bytes", redundant)
    actual = module._native_frame_bytes(raw, count, count)
    assert actual == expected and all(type(block) is bytes for block in actual)
    # Byte equality checks signed zero and finite subnormals as well as normal FP32.
    assert all(len(block) == 4 * count for block in actual)


@pytest.mark.parametrize("field", range(4))
def test_invalid_field_matches_original_exception_and_never_returns_a_partial_frame(field):
    invalid = (.1, np.nan, np.inf, -np.inf, 1e300, 1e-100, "not-a-number")
    for value in invalid:
        fields = [(0., 1.)] * 4
        fields[field] = (value, 1.)
        raw = checkpoint(fields)
        with pytest.raises((TypeError, ValueError, OverflowError)) as old:
            original_pack(raw, 2, 2)
        with pytest.raises(type(old.value)) as new:
            module._native_frame_bytes(raw, 2, 2)
        assert str(new.value) == str(old.value)
    # Equal element counts must not disguise an invalid rank; a ragged row also fails.
    for value in (((0., 1.),), (0.,), (0., 1., 2.), None):
        fields = [(0., 1.)] * 4
        fields[field] = value
        raw = checkpoint(fields)
        with pytest.raises((TypeError, ValueError, OverflowError)) as old:
            original_pack(raw, 2, 2)
        with pytest.raises(type(old.value)) as new:
            module._native_frame_bytes(raw, 2, 2)
        assert str(new.value) == str(old.value)


def test_multiple_invalid_fields_keep_first_field_diagnostic():
    raw = checkpoint(((0., 1.), (.1, 0.), (np.inf, 0.), (0.,)))
    with pytest.raises(ValueError, match="device qd") as old:
        original_pack(raw, 2, 2)
    with pytest.raises(ValueError) as new:
        module._native_frame_bytes(raw, 2, 2)
    assert str(new.value) == str(old.value)


def test_unequal_q_v_widths_keep_the_existing_per_field_contract():
    raw = checkpoint(((0., -0., .5), (1., 2.), (-1., -2.), (.25, .5)))
    assert module._native_frame_bytes(raw, 3, 2) == original_pack(raw, 3, 2)


class SnapshotScene:
    """Full checkpoint transport/fault injection only; no physical integration."""

    def __init__(self, raw):
        self.raw, self.time_s = raw, 0.
        self.needs_reset = False
        self.reads = 0
        self.commit = True

    def snapshot(self, keys):
        assert keys == (17,)
        self.reads += 1
        return {17: SimpleNamespace(raw=self.raw, tick=self.raw.tick, time_s=self.time_s)}

    def set_controls(self, controls):
        assert tuple(controls) == (17,)

    def step(self, dt):
        if self.commit:
            self.raw = replace(self.raw, tick=self.raw.tick + 1)
            self.time_s += float(np.float32(dt))
        self.raw = replace(self.raw, generalized_applied=(np.nan, 0.))
        if not self.commit:
            raise PhysicsStepFailure("rejected", accepted_worlds={17: False})
        return {17: True}


def owner(scene):
    # Bypass toolchain construction to isolate publication and packing failures.
    # Existing test_device_tyx runs the actual backend and independent mass oracle.
    result = module.DeviceTyx.__new__(module.DeviceTyx)
    result._scene = scene
    result._model = SimpleNamespace(model_id="packing-model", nq=2, nv=2)
    result._spec = SimpleNamespace(world=17, effort_limit=np.ones(2),
                                   command=lambda packet: SimpleNamespace(effort_limit=np.ones(2)))
    result._runtime_id, result._generation = "packing-runtime", 0
    result._lock = RLock()
    result._closed = result._busy = result._needs_reset = False
    result._confirmed = result._read_actual(0)
    return result


def test_readback_keeps_one_full_checkpoint_and_owned_immutable_frame_headers():
    arrays = tuple(np.array([i, -0.], dtype=np.float64) for i in range(4))
    raw = checkpoint(arrays)
    scene = SnapshotScene(raw)
    device = owner(scene)
    frame = device.read_frame()
    assert scene.reads == 1 and scene.raw is raw
    assert raw.topology == ("unchanged-topology",) and raw.history and raw.control
    expected = original_pack(raw, 2, 2)
    for array in arrays:
        array[:] = 99
    for name, data in zip(("q", "qd", "drive_effort", "generalized_applied"), expected, strict=True):
        value = getattr(frame, name)
        assert value.tobytes() == data and value.dtype == np.float32 and value.shape == (2,)
        with pytest.raises(ValueError):
            value.setflags(write=True)
        header = value.reshape(1, 2)
        header.dtype = np.uint8
        assert getattr(frame, name).dtype == np.float32 and getattr(frame, name).shape == (2,)
        assert getattr(frame, name).tobytes() == data
    assert device.read_frame() is frame and scene.reads == 1


@pytest.mark.parametrize("commit", [True, False])
def test_invalid_generalized_readback_preserves_commit_uncertainty_and_last_frame(commit):
    scene = SnapshotScene(checkpoint(((0., 0.),) * 4))
    device = owner(scene)
    scene.commit = commit
    before = device.read_frame()
    with pytest.raises(PhysicsStepFailure) as caught:
        device.advance(object(), .001)
    assert device.needs_reset and device.read_frame() is before
    assert scene.reads == 2 and not device._busy
    assert caught.value.acceptance_known is commit
    assert dict(caught.value.accepted_worlds) == ({17: True} if commit else {})
