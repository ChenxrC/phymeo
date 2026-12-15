"""Native clip-mode bracket recovery, independent of the optional OCIO bindings."""

import numpy as np
import pytest

from phymeo_rendering.color_management import recover_clip_brackets


def encode_clip(linear, gain):
    exposed = np.clip(linear * gain, 0, 1)
    encoded = np.where(exposed <= .0031308, exposed * 12.92, 1.055 * exposed ** (1/2.4) - .055)
    return np.rint(255 * encoded).astype(np.uint8)


def test_three_gains_and_independently_clipped_channels():
    scene = np.array([[[.043, 2.4, 18], [100, 1, 0]]])
    gains = (2, .25, .03125)
    clips = [encode_clip(scene, gain) for gain in gains]
    saved = [image.copy() for image in clips]
    hdr = recover_clip_brackets(clips, gains)
    assert hdr.dtype == np.float32
    assert hdr[0, 1, 0] == 32  # All gains saturated in this channel.
    np.testing.assert_allclose(hdr, np.minimum(scene, 32), rtol=.012, atol=.0001)
    for image, original in zip(clips, saved):
        np.testing.assert_array_equal(image, original)


def test_crossfade_tracks_linear_ramp_through_clip_codes():
    # Span both ends of the crossfade and continue past the long exposure's clip.
    ramp = np.linspace(.8, 1.1, 512)
    scene = np.broadcast_to(ramp[None, :, None], (1, ramp.size, 3))
    clips = [encode_clip(scene, gain) for gain in (1., .25)]
    hdr = recover_clip_brackets(clips, (1., .25))[0, :, 0]
    np.testing.assert_allclose(hdr, ramp, atol=.009, rtol=0)
    assert np.max(np.abs(np.diff(hdr))) < .019
    # Include a deliberately different short sample to distinguish linear crossfade
    # in the overlap from any hard switch to the short exposure.
    long = np.array([[[239, 245, 251]]], np.uint8)
    short = np.zeros_like(long)
    actual = recover_clip_brackets([long, short], [1, .25])
    dec = ((long.astype(float)/255 + .055) / 1.055) ** 2.4
    np.testing.assert_allclose(actual, dec * [1, .5, 0], atol=2e-7, rtol=0)


def test_single_capture_permits_arbitrary_gains_and_sub_black():
    codes = np.array([[[0, 1, 255]]], np.uint8)
    result = recover_clip_brackets([codes], [.125])
    np.testing.assert_allclose(result, [[[0, 1/(255*12.92*.125), 8]]], rtol=1e-6)


@pytest.mark.parametrize("gains", [(), (1, 1), (.5, 1), (1, 0), (1, np.nan), (1, np.inf),
                                   (1, 1e-41), (1,), ((1, .5),)])
def test_rejects_invalid_or_unmatched_gains(gains):
    clips = [np.zeros((2, 2, 3), np.uint8)] * 2
    with pytest.raises(ValueError, match="gain"):
        recover_clip_brackets(clips, gains)


@pytest.mark.parametrize("bad", [np.zeros((2, 2, 4), np.uint8), np.zeros((0, 2, 3), np.uint8),
                                 np.zeros((2, 2, 3), np.float32), np.zeros((4, 2, 3), np.uint8)])
def test_rejects_mismatched_or_non_rgb8_captures(bad):
    with pytest.raises(ValueError):
        recover_clip_brackets([np.zeros((2, 2, 3), np.uint8), bad], [1, .5])
    with pytest.raises(ValueError):
        recover_clip_brackets([], [])
