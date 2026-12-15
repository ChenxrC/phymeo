"""Regression checks for the optional scene-linear HDR display conversion."""

import os

import numpy as np
import pytest

from phymeo_rendering.color_management import OCIODisplay

ocio = pytest.importorskip("PyOpenColorIO")


@pytest.fixture
def config_path(tmp_path):
    config = ocio.Config.CreateRaw()
    config.addColorSpace(ocio.ColorSpace(name="linear"))
    config.setRole(ocio.ROLE_SCENE_LINEAR, "linear")
    screen = ocio.ColorSpace(name="screen")
    screen.setTransform(ocio.ExponentTransform(value=[0.5, 0.5, 0.5, 1]),
                        ocio.COLORSPACE_DIR_FROM_REFERENCE)
    config.addColorSpace(screen)
    look = ocio.Look(name="lift", processSpace="linear")
    look.setTransform(ocio.MatrixTransform(offset=[0.0625, 0.0625, 0.0625, 0]))
    config.addLook(look)
    config.addDisplayView("test_display", "test_view", "screen", "lift")
    path = tmp_path / "config.ocio"
    path.write_text(config.serialize(), encoding="utf-8")
    return path


def test_lift_and_display_after_exposure(config_path):
    display = OCIODisplay(config_path, display="test_display", view="test_view", look="lift")
    source = np.array([[[4, .125, .25], [-.125, 0, 1]]], dtype=np.float64)
    source = source[:, ::-1]
    saved = source.copy()
    output = display.apply_rgb(source, exposure_ev=-1)
    expected = np.rint(255 * np.sqrt(np.clip(source * .5 + .0625, 0, 1))).astype(np.uint8)
    np.testing.assert_array_equal(output, expected)
    np.testing.assert_array_equal(source, saved)
    # The input may already be a contiguous native float buffer.
    original = np.array(source, dtype=np.float32, order="C")
    np.testing.assert_array_equal(display.apply_rgb(original, exposure_ev=-1), expected)
    np.testing.assert_array_equal(original, saved)
    # Without an explicit override the display view supplies its own look.
    view_only = OCIODisplay(config_path, display="test_display", view="test_view", look=None)
    np.testing.assert_array_equal(view_only.apply_rgb(original, exposure_ev=-1), expected)


def test_rejects_display_encoded_and_invalid_inputs(config_path):
    display = OCIODisplay(config_path, display="test_display", view="test_view", look=None)
    with pytest.raises(TypeError, match="floating-point"):
        display.apply_rgb(np.zeros((1, 1, 3), np.uint8))
    with pytest.raises(ValueError, match="H x W x 3"):
        display.apply_rgb(np.zeros((2, 4)))
    with pytest.raises(ValueError, match="finite"):
        display.apply_rgb(np.full((1, 1, 3), np.nan))
    with pytest.raises(ValueError, match="finite"):
        display.apply_rgb(np.ones((1, 1, 3)), exposure_ev=np.inf)


def test_blender_agx_medium_high_contrast_ramp():
    path = os.environ.get("PHYMEO_TEST_BLENDER_AGX_CONFIG")
    if not path:
        pytest.skip("set PHYMEO_TEST_BLENDER_AGX_CONFIG to a Blender 4.5 config.ocio")
    samples = np.repeat(np.array([.18, 1., 2., 4.], dtype=np.float32), 3).reshape(1, 4, 3)
    actual = OCIODisplay(path).apply_rgb(samples, exposure_ev=-.42)
    # Neutral ramp measured through Blender 4.5.12's AgX Medium High Contrast config.
    expected = np.repeat(np.array([99, 196, 221, 238]), 3).reshape(1, 4, 3)
    np.testing.assert_allclose(actual, expected, atol=1, rtol=0)
