"""CPU-only tests for ownership and publication of native lighting readbacks."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event, RLock
from types import SimpleNamespace

import numpy as np
import pytest

from phymeo_rendering.cameras import Camera
from phymeo_rendering.gpu_lighting import GpuLightingSession
from phymeo_rendering.scene import FrameKey, Pose, SceneFrame, VisualScene


KEY = FrameKey('test', 'world', 0, 0, 0, 'authored')
FRAME = SceneFrame(KEY, 0., ())
CAMERA = Camera('top', KEY, Pose(), 7, 3, 6., 6., 3., 1., .1, 10.)
SHAPE = (3, 7, 4)


class _Readback:
    def __init__(self):
        self.resets = []
        self.result = 1.
        self.on_write = lambda: None

    def pr_resident_lighting_capture(self, handle, transforms, count, params, lenses, w, h,
                                     opts, motion, pixels, nbytes, stats):
        self.resets.append(bool(opts._obj.reset))
        view = np.ctypeslib.as_array(pixels, (h, w, 4))
        assert view.nbytes == nbytes
        self.address = view.ctypes.data
        self.on_write()
        if self.result is None:
            return 1
        view.fill(self.result)
        return 0


def _session(lib):
    device = SimpleNamespace(_lib=lib, _handle=None, _error=lambda: 'readback failed')
    delegate = SimpleNamespace(device=device, scene=VisualScene('test', (), (), ()),
                               triangles=0, effective_lights=())
    owner = SimpleNamespace(_lock=RLock(), _delegate=delegate, _check_open=lambda: None,
                            supports=lambda request: True, close=lambda: None)
    return GpuLightingSession(owner, 'full', False, 'forward', 'full', 'off', 'off', 'fused', 'standard')


def test_output_identity_independent_defaults_and_mask_lifetime():
    lib = _Readback()
    with _session(lib) as session:
        first = session.capture(FRAME, CAMERA)
        mask = session._finite_mask
        assert mask.shape == SHAPE and mask.dtype == np.bool_
        lib.result = 2.
        second = session.capture(FRAME, CAMERA)
        assert not np.shares_memory(first, second)
        out = np.empty(SHAPE, np.float32)
        for value in (3., 4.):
            lib.result = value
            assert session.capture(FRAME, CAMERA, out=out) is out
            assert lib.address == out.ctypes.data
            np.testing.assert_array_equal(out, value)
            assert session._finite_mask is mask
        np.testing.assert_array_equal(first, 1.)
        np.testing.assert_array_equal(second, 2.)
        resized = session.capture(FRAME, replace(CAMERA, width=9))
        assert session._finite_mask.shape == resized.shape == (3, 9, 4)
        assert lib.resets == [True, False, False, False, True]
    assert session._finite_mask is None


def test_invalid_destinations_rejected_before_submission_keep_valid_history():
    lib = _Readback()
    readonly = np.empty(SHAPE, np.float32)
    readonly.setflags(write=False)
    with _session(lib) as session:
        first = session.capture(FRAME, CAMERA)
        for out in ([], np.empty(SHAPE, np.float64), np.empty(SHAPE, np.dtype('f4').newbyteorder()),
                    np.empty((7, 3, 4), np.float32), np.empty(SHAPE, np.float32, order='F'),
                    readonly, first.view(), first[:, ::-1], np.ma.array(first)):
            with pytest.raises((TypeError, ValueError), match='out'):
                session.capture(FRAME, CAMERA, out=out)
        session.capture(FRAME, CAMERA)
    assert lib.resets == [True, False]


@pytest.mark.parametrize('bad', [None, np.inf, np.nan])
def test_failure_discards_history_and_releases_output(bad):
    lib = _Readback()
    with _session(lib) as session:
        out = session.capture(FRAME, CAMERA)
        lib.result = bad
        with pytest.raises(RuntimeError, match='readback failed|nonfinite'):
            session.capture(FRAME, CAMERA, out=out)
        lib.result = 12.
        assert session.capture(FRAME, CAMERA, out=out) is out
        np.testing.assert_array_equal(out, 12.)
    assert lib.resets == [True, False, True]


@pytest.mark.parametrize('checked', [0, 1])
def test_native_finite_check_negotiation_and_reset(checked):
    class Library(_Readback):
        def pr_resident_lighting_checks_finite(self):
            return checked

        def pr_resident_lighting_capture(self, *args):
            status = super().pr_resident_lighting_capture(*args)
            return status or (checked and not np.isfinite(self.result))

    lib = Library()
    with _session(lib) as session:
        out = session.capture(FRAME, CAMERA)
        assert (session._finite_mask is None) == bool(checked)
        lib.result = -np.inf
        with pytest.raises(RuntimeError, match='readback failed|nonfinite'):
            session.capture(FRAME, CAMERA, out=out)
        lib.result = np.finfo(np.float32).max
        assert session.capture(FRAME, CAMERA, out=out) is out
        np.testing.assert_array_equal(out, lib.result)
    assert lib.resets == [True, False, True]


def test_concurrent_sessions_cannot_write_one_output_but_can_use_distinct_buffers():
    started, finish = Event(), Event()

    def wait_for_release():
        started.set()
        assert finish.wait(5.)

    lib = _Readback()
    lib.on_write = wait_for_release
    out = np.empty(SHAPE, np.float32)
    with _session(lib) as a, _session(_Readback()) as b, ThreadPoolExecutor(1) as executor:
        pending = executor.submit(a.capture, FRAME, CAMERA, out=out)
        try:
            assert started.wait(5.)
            for session in (a, b):
                with pytest.raises(RuntimeError, match='already in use'):
                    session.capture(FRAME, CAMERA, out=out)
            b.capture(FRAME, CAMERA, out=np.empty_like(out))
        finally:
            finish.set()
        assert pending.result() is out
        assert b.capture(FRAME, CAMERA, out=out) is out
