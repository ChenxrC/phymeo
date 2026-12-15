"""Independent pinhole ray oracle for the public adaptive RGB capture path."""
from dataclasses import replace

import numpy as np
import pytest

from phymeo_rendering.backends import UnsupportedRequestError
from phymeo_rendering.cameras import Camera
from phymeo_rendering import edge_supersampling
from phymeo_rendering.edge_supersampling import _regions, capture_edge_supersampled
from phymeo_rendering.outputs import Capture, Channel, ImagePlane
from phymeo_rendering.scene import FrameKey, Pose, SceneFrame


KEY = FrameKey("chart", "world", 0, 3, 3, "authored")
FRAME = SceneFrame(KEY, .25, ())
VIEW = Camera("chart", KEY, Pose(), 41, 19, 15., 23., 7.25, 11.75, .1, 5.)


class Chart:
    """A stationary luminous chart, with horizontal position shifted by lens pose."""

    def __init__(self, gain=1., wall=13.4):
        self.gain = gain
        self.wall = wall
        self.cameras = []

    def supports(self, request):
        return True

    def capture(self, frame, request):
        cam = request.camera
        self.cameras.append(cam)
        x = (np.arange(cam.width) + .5 - cam.cx_px) * VIEW.fx_px / cam.fx_px + VIEW.cx_px
        y = (np.arange(cam.height) + .5 - cam.cy_px) * VIEW.fy_px / cam.fy_px + VIEW.cy_px
        x += cam.world_pose.position_m[0] * VIEW.fx_px
        radiance = 4. * ((x >= self.wall) & (y[:, None] > -1.))
        encoded = np.where(radiance * self.gain >= 1., 255, 0).astype(np.uint8)
        data = np.repeat(encoded[:, :, None], 3, axis=-1).tobytes()
        return Capture(frame.key, frame.time_s, cam, (ImagePlane(Channel.RGB, data),))


def test_bright_edge_integrates_in_linear_light_in_one_local_sensor_region():
    sessions = (Chart(1.), Chart(.25))
    image, stats = capture_edge_supersampled(sessions, FRAME, VIEW, exposure_gains=(1., .25),
                                            scale=2, tile_size=4)
    assert image.dtype == np.float32
    assert image.shape == (19, 41, 3)
    assert np.all(image[:, :13] == 0)
    assert np.all(image[:, 13] == 2)
    assert np.all(image[:, 14:] == 4)
    assert stats["regions"] == 1
    assert stats["refined_pixels"] == 4 * 19
    assert stats["high_res_pixels"] < VIEW.width * VIEW.height * 4
    assert sessions[0].cameras == sessions[1].cameras
    assert len(sessions[0].cameras) == 2
    assert sessions[0].cameras[1].cx_px < 0  # Off-axis crop right of the principal point.


def test_uniform_refinement_uses_shifted_lens_principal_points_and_pose_once():
    # Two physical lens samples. The second camera's world-space shift reprojects
    # to +1 pixel at this depth, partly compensated by a half-pixel sensor shift.
    left = VIEW
    right = replace(VIEW, cx_px=VIEW.cx_px + .5, world_pose=Pose((1. / VIEW.fx_px, 0., 0.)))
    session = Chart(.25)
    image, stats = capture_edge_supersampled([session], FRAME, VIEW, exposure_gains=[.25],
                                            lens_cameras=iter((left, right)), scale=2,
                                            contrast_threshold=0, tile_size=5)
    expected = np.zeros_like(image)
    expected[:, 13] = 3.
    expected[:, 14:] = 4.
    np.testing.assert_array_equal(image, expected)
    assert stats["pilot_pixels"] == 0
    assert stats["high_res_pixels"] == VIEW.width * VIEW.height * 4
    assert len(session.cameras) == 2
    assert session.cameras[1].world_pose == right.world_pose


def test_sparse_edges_have_no_tile_seam_and_unselected_pixels_are_preserved():
    class Pattern(Chart):
        def capture(self, frame, request):
            cam = request.camera
            self.cameras.append(cam)
            x = (np.arange(cam.width) + .5 - cam.cx_px) * VIEW.fx_px / cam.fx_px + VIEW.cx_px
            y = (np.arange(cam.height) + .5 - cam.cy_px) * VIEW.fy_px / cam.fy_px + VIEW.cy_px
            on = ((x < 3.34) & (y[:, None] < 6.67)) | ((x > 36.34) & (y[:, None] > 14.67))
            rgb = np.where(on[:, :, None], [255, 0, 0], [0, 255, 0]).astype(np.uint8)
            return Capture(frame.key, frame.time_s, cam, (ImagePlane(Channel.RGB, rgb.tobytes()),))

    session = Pattern()
    kwargs = dict(exposure_gains=(1.,), scale=3, tile_size=4)
    adaptive, stats = capture_edge_supersampled([session], FRAME, VIEW, **kwargs)
    full, _ = capture_edge_supersampled([session], FRAME, VIEW, contrast_threshold=0., **kwargs)
    assert stats["regions"] == 2
    np.testing.assert_allclose(adaptive, full, atol=1e-7)
    np.testing.assert_allclose(adaptive[6, 3], [2 / 9, 7 / 9, 0], atol=1e-7)
    np.testing.assert_allclose(adaptive[14, 36], [2 / 9, 7 / 9, 0], atol=1e-7)


@pytest.mark.parametrize("scale,wall", [(1, 13.4), (3, 54.)])
def test_disabled_or_flat_only_needs_the_pilot(scale, wall):
    session = Chart(wall=wall)
    image, stats = capture_edge_supersampled([session], FRAME, VIEW, exposure_gains=(1.,), scale=scale)
    assert session.cameras == [VIEW]
    assert stats["regions"] == stats["refined_pixels"] == stats["high_res_pixels"] == 0
    assert np.all(image[:, :13] == 0)


@pytest.mark.parametrize("option", [
    {"scale": True}, {"scale": 0}, {"tile_size": 0}, {"tile_size": 2049},
    {"reconstruction": "unknown"},
    {"contrast_threshold": float("nan")}, {"contrast_threshold": -.1}, {"lens_cameras": ()},
    {"lens_cameras": (replace(VIEW, width=37),)},
    {"lens_cameras": (replace(VIEW, frame_key=replace(KEY, tick=4)),)},
])
def test_invalid_inputs_never_submit_camera_work(option):
    session = Chart()
    with pytest.raises(ValueError):
        capture_edge_supersampled([session], FRAME, VIEW, exposure_gains=[1.], **option)
    assert not session.cameras


def test_reject_tone_mapped_session_and_stale_or_unsupported_refinement():
    session = Chart()
    session.diagnostics = lambda: {"display_transform": "pbr-neutral"}
    with pytest.raises(ValueError, match="clip"):
        capture_edge_supersampled([session], FRAME, VIEW, exposure_gains=[1.])
    assert not session.cameras
    del session.diagnostics
    session.supports = lambda req: req.camera == VIEW
    with pytest.raises(UnsupportedRequestError):
        capture_edge_supersampled([session], FRAME, VIEW, exposure_gains=[1.])
    del session.supports
    original = session.capture

    def stale(frame, request):
        capture = original(frame, request)
        return replace(capture, time_s=.75) if request.camera != VIEW else capture

    session.capture = stale
    with pytest.raises(ValueError, match="exposure"):
        capture_edge_supersampled([session], FRAME, VIEW, exposure_gains=[1.])


def test_refuse_history_and_oversize_output_before_allocating_or_capturing():
    session = Chart()
    session.diagnostics = lambda: {"display_transform": "clip", "progressive": {"batches": 1}}
    with pytest.raises(ValueError, match="progressive"):
        capture_edge_supersampled([session], FRAME, VIEW, exposure_gains=[1.])
    del session.diagnostics
    huge = replace(VIEW, width=8192, height=4096)
    with pytest.raises(ValueError, match="budget"):
        capture_edge_supersampled([session], FRAME, huge, exposure_gains=[1.])
    assert not session.cameras


@pytest.mark.parametrize("tile,scale", [(7, 2), (64, 3), (96, 4), (128, 8)])
def test_merged_regions_cover_all_marked_pixels_once_with_bounded_temporary_size(tile, scale):
    weights = np.zeros((720, 1281), np.float32)
    weights[::11, ::13] = 1
    weights[109:407, 20:601] = 0
    visits = np.zeros_like(weights)
    for x, y, right, bottom in _regions(weights, tile, scale):
        assert 0 <= x < right <= weights.shape[1]
        assert 0 <= y < bottom <= weights.shape[0]
        assert (right - x) * (bottom - y) * scale ** 2 <= 2048 ** 2
        visits[y:bottom, x:right] += 1
    assert visits.max() == 1
    assert (weights <= visits).all()


def test_tent_linear_hdr_impulses_sensor_edges_and_internal_tile_seams(monkeypatch):
    # One bright subpixel in each of two opposite sensor corners, plus one
    # directly against a horizontal and a vertical tile boundary.
    bright = np.zeros((VIEW.height * 2, VIEW.width * 2), np.uint8)
    bright[0, 0] = bright[-1, -1] = bright[18, 25] = 255

    class Impulses(Chart):
        def capture(self, frame, request):
            cam = request.camera
            self.cameras.append(cam)
            x = round(VIEW.cx_px * 2 - cam.cx_px)
            y = round(VIEW.cy_px * 2 - cam.cy_px)
            mask = bright[y:y+cam.height, x:x+cam.width]
            data = np.repeat(mask[:, :, None], 3, axis=2).tobytes()
            return Capture(frame.key, frame.time_s, cam, (ImagePlane(Channel.RGB, data),))

    session = Impulses()
    kwargs = dict(exposure_gains=(.25,), scale=2, contrast_threshold=0., reconstruction="tent")
    full, stats = capture_edge_supersampled([session], FRAME, VIEW, **kwargs)
    expected = np.zeros_like(full)
    # Linear white is 4. Replicating the sensor's outer subpixel gives
    # 4 * ((1+3)/8)^2 at a corner. The interior impulse crosses both axes.
    expected[0, 0] = expected[-1, -1] = 1.
    expected[8:10, 12:14] = np.array([[3, 1], [9, 3]])[:, :, None] / 16
    np.testing.assert_array_equal(full, expected)
    assert stats["high_res_pixels"] == bright.size

    def quadrants(weights, tile_size, scale, halo, max_capture_pixels):
        assert max_capture_pixels == 2048**2
        assert halo == 1
        for y, bottom in [(0, 9), (9, VIEW.height)]:
            for x, right in [(0, 13), (13, VIEW.width)]:
                yield x, y, right, bottom

    monkeypatch.setattr(edge_supersampling, "_regions", quadrants)
    session.cameras.clear()
    split, stats = capture_edge_supersampled([session], FRAME, VIEW, **kwargs)
    np.testing.assert_array_equal(split, expected)
    assert stats["high_res_pixels"] == (VIEW.width + 2) * (VIEW.height + 2) * 4
    assert stats["high_res_pixels"] == sum(c.width * c.height for c in session.cameras)


@pytest.mark.parametrize("scale", [2, 3, 4, 8])
def test_tent_adaptive_hdr_matches_whole_sensor_step_and_preserves_constants(scale):
    image, stats = capture_edge_supersampled([Chart(.25)], FRAME, VIEW, exposure_gains=[.25],
                                            reconstruction="tent", scale=scale, tile_size=4)
    x = (np.arange(VIEW.width * scale) + .5) / scale
    weights = np.maximum(1 - np.abs(np.arange(VIEW.width)[:, None] + .5 - x), 0)
    expected = 4 * (weights @ (x >= 13.4)) / weights.sum(axis=1)
    np.testing.assert_allclose(image, np.broadcast_to(expected[None, :, None], image.shape), atol=5e-7)
    assert stats["high_res_pixels"] < VIEW.width * VIEW.height * scale ** 2


def test_tent_halo_is_inside_the_capture_budget_even_at_max_tile_size():
    weights = np.ones((1025, 1025), np.float32)
    visits = np.zeros_like(weights)
    for x, y, right, bottom in _regions(weights, tile_size=1024, scale=2, halo=1):
        w = min(weights.shape[1], right+1) - max(0, x-1)
        h = min(weights.shape[0], bottom+1) - max(0, y-1)
        assert w * h * 4 <= 2048 ** 2
        visits[y:bottom, x:right] += 1
    assert np.all(visits == 1)
