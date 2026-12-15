import json

import numpy as np
import pytest

from phymeo_rendering.coverage_specular import filter_coverage_specular
from phymeo_rendering.adapters.cycles_passes import read_object_coverage


def test_changed_coverage_keeps_constant_surface_radiance():
    a = np.array([[0., .25, .5, .875, 1.]], np.float32)
    b = np.clip(a + .125, 0, 1)
    color = np.array([2., .5, .125], np.float32)
    result = filter_coverage_specular(a[..., None] * color, a,
                                     [(b[..., None] * color, b, a > 0, 2)])
    np.testing.assert_array_equal(result, a[..., None] * color)


def test_no_history_on_disocclusion_mismatch_and_excluded_pixels():
    a = np.array([[0., .25, .25, .5, .25]], np.float32)
    b = np.array([[1., .8, .25, .5, .25]], np.float32)
    current = np.ones((1, 5, 3), np.float32) * a[..., None]
    other = np.ones_like(current) * b[..., None] * 3
    valid = np.array([[True, True, False, True, True]])
    region = np.array([[1, 1, 1, 0, 1]], np.float32)
    result = filter_coverage_specular(current, a, [(other, b, valid, 1)], support=region)
    np.testing.assert_array_equal(result[:, :4], current[:, :4])
    np.testing.assert_allclose(result[:, 4], .5)
    np.testing.assert_array_equal(filter_coverage_specular(current, a, []), current)


def test_invalid_history_is_local():
    a = np.full((1, 2), .5, np.float32)
    radiance = np.repeat(a[..., None], 3, axis=-1)
    other = radiance * 3
    other[0, 0] = np.nan
    result = filter_coverage_specular(radiance, a, [(other, a, a > 0, 1)])
    np.testing.assert_array_equal(result[0, 0], radiance[0, 0])
    np.testing.assert_allclose(result[0, 1], 1.)


def test_read_crypto_weights_from_both_pairs_and_later_ranks(tmp_path):
    exr = pytest.importorskip('OpenEXR')
    path = tmp_path / 'edge.exr'
    prefix = 'cryptomatte/abc1234/'
    header = {prefix + 'name': 'CryptoObject',
              prefix + 'manifest': json.dumps({'wood': '00001118', 'offscreen': '55555555'})}
    ids = np.array([0x00801118], dtype=np.uint32).view(np.float32)[0]
    channels = {f'CryptoObject{rank:02}.{k}': np.zeros((1, 3), np.float32)
                for rank in range(3) for k in 'rgba'}
    channels['CryptoObject00.b'][0, 0] = ids
    channels['CryptoObject00.a'][0, 0] = .25
    channels['CryptoObject00.r'][0, 1] = ids
    channels['CryptoObject00.g'][0, 1] = 1.
    channels['CryptoObject02.r'][0, 0] = ids
    channels['CryptoObject02.g'][0, 0] = .125
    exr.File(header, channels).write(str(path))
    np.testing.assert_array_equal(read_object_coverage(path, 'wood'), [[.375, 1., 0.]])
    np.testing.assert_array_equal(read_object_coverage(path, 'offscreen'), np.zeros((1, 3)))
    with pytest.raises(KeyError):
        read_object_coverage(path, 'typo')
