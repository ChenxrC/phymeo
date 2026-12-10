"""Exercise the file-based shot interface with actual, scene-linear layered EXRs."""
import json

import pytest


def test_filter_shot_uses_only_contiguous_original_captures(tmp_path):
    np = pytest.importorskip("numpy")
    exr = pytest.importorskip("OpenEXR")
    pytest.importorskip("cv2")
    from phymeo_rendering.adapters.cycles_sequence import filter_shot

    source, target = tmp_path / "capture", tmp_path / "out"
    source.mkdir()
    ones = np.ones((16, 23), dtype=np.float32)
    zeros = np.zeros_like(ones)
    matrix = np.eye(4).tolist()
    pose = {"size": [23, 16], "world_to_clip": matrix, "world": {"1": matrix},
            "world_to_camera": np.diag([1., 1., -1., 1.]).tolist()}
    original = {}
    for index in (4, 5, 6, 9):
        gloss = ones * .25
        if index == 5:
            gloss[6, 10] = 4
        beauty = gloss + 3
        original[index] = beauty
        channels = {"Object.V": ones, "Depth.V": ones, "Roughness.V": ones * .4}
        for axis in "XYZ":
            channels["Position."+axis] = channels["Normal."+axis] = ones if axis == "Z" else zeros
        for axis in "RGB":
            channels["Beauty."+axis], channels["Specular."+axis] = beauty, gloss
        exr.File({}, channels).write(str(source / f"capture-{index:04}.exr"))
        (source / f"pose-{index:04}.json").write_text(json.dumps(pose), encoding="utf8")

    def read(directory, index):
        with exr.File(str(directory / f"filtered-{index:04}.exr"), separate_channels=True) as file:
            return file.channels()["R"].pixels.copy()

    assert filter_shot(source, target) == 4
    filtered = read(target, 5)
    assert 3 < filtered[6,10] < original[5][6,10]
    np.testing.assert_array_equal(read(target, 9), original[9])
    assert filter_shot(source, target, frame=5) == 1
    np.testing.assert_array_equal(read(target, 5), filtered)
    assert filter_shot(source, target, frame=5, strength=0) == 1
    np.testing.assert_array_equal(read(target, 5), original[5])
    with pytest.raises(ValueError, match="No capture for frame 7"):
        filter_shot(source, target, frame=7)
