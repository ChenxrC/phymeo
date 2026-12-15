"""Regression fixtures for asset-side signed BOX charts and field baking."""
import numpy as np
import pytest

from phymeo_rendering.box_projection import box_projection, sample_box


def test_cycles_six_signed_faces_and_gltf_origin():
    # Independent ramp measurements on the six faces in Blender 4.5.12.
    normals = np.concatenate([np.eye(3), -np.eye(3)])
    uv, weights = box_projection([.21, .52, .77], normals, blend=.2)
    expected = [[.52, .23], [-.21, .23], [-.52, .79],
                [-.52, .23], [.21, .23], [.52, .79]]
    np.testing.assert_allclose(np.sum(uv * weights[..., None], axis=-2), expected)


@pytest.mark.parametrize("normal, blend, expected", [
    ((.43, .37, .20), .2, (.6875, .3125, 0)),
    ((.35, .34, .31), .2, (.45, .38, .17)),
    ((.40, .33, .27), .5, (.50, .325, .175)),
    ((.40, .20, .40), .2, (.50, 0, .50)),
    ((.20, .50, .30), .5, (0, .75, .25)),
    ((.40, .33, .27), 1., (.40, .33, .27)),
    ((.42, .31, .27), 0., (1., 0., 0.)),
    ((.4, .4, .2), 1e-40, (.5, .5, 0.)),
])
def test_axis_edge_and_corner_weights(normal, blend, expected):
    # Measured using a constant coordinate and a UV ramp, solving three
    # independent face colors for their weights. Normals may be non-unit.
    _, w = box_projection(np.zeros(3), -np.array(normal) * 8, blend=blend)
    np.testing.assert_allclose(w, expected, atol=1e-12)


def test_face_normals_broadcast_to_triangle_corners_without_wrapping():
    p = np.array([[[0., -.05, 0.], [0., .1, 0.], [0., -.05, 1.]]])
    uv, w = box_projection(p, [[[1., 0., 0.]]])
    assert uv.shape == (1, 3, 3, 2)
    np.testing.assert_allclose(w[0], [[1., 0., 0.]] * 3)
    np.testing.assert_allclose(uv[0, :, 0], [[-.05, 1.], [.1, 1.], [-.05, 0.]])


def test_bake_multi_channel_blends_values_and_filters_repeat_seam():
    fields = np.zeros((2, 4, 4))
    fields[0, 0] = [1., 0., .5, .7]
    fields[0, 2] = [0., 1., .3, .9]
    fields[0, -1] = [.2, 1., .1, .1]
    positions = [[-.625, .125, .75], [0., -1., .75]]
    # X and Y charts hit different texel centers. Sampling one averaged
    # coordinate would not reproduce both samples for arbitrary images.
    out = sample_box(fields, positions, [[1., 1., 0.], [1., 0., 0.]], blend=.2)
    np.testing.assert_allclose(out, [[.5, .5, .4, .8], [.6, .5, .3, .4]])


def test_invalid_chart_inputs():
    p, n = np.zeros(3), np.ones(3)
    with pytest.raises(ValueError, match="nonzero"):
        box_projection(p, p)
    for value in (True, -.1, float("nan"), 1.01):
        with pytest.raises(ValueError, match="blend"):
            box_projection(p, n, blend=value)
    for point in ([1., 2.], [0., 0., np.inf]):
        with pytest.raises(ValueError, match="finite XYZ"):
            box_projection(point, n)
    for image in (np.zeros((1, 0, 3)), np.zeros((1, 1, 3), np.uint8), np.full((1, 1, 1), np.nan)):
        with pytest.raises(ValueError, match="linear"):
            sample_box(image, p, n)
