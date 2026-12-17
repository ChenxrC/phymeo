"""CPU-only preallocation checks for the first MUSA execution domain."""

from unittest.mock import Mock

import pytest

from mj_compat.test_mujoco_tyx_activation import source as filterexact_xml
from mj_compat.test_mujoco_tyx_ball import HINGE_BALL_SLIDE
from mj_compat.test_mujoco_tyx_runtime import compile_source
from phymeo.backends._mujoco_tyx_runtime import MuJoCoTyxRuntime
from phymeo.backends.mujoco_runtime import MuJoCoRuntime
from phymeo.backends.mujoco_tyx import MuJoCoTyxUnsupported


@pytest.mark.parametrize(
    "xml",
    [
        pytest.param(filterexact_xml("slide"), id="filterexact-slider"),
        pytest.param(filterexact_xml("coupled"), id="filterexact-linked-arm"),
        pytest.param(HINGE_BALL_SLIDE, id="hinge-ball-slide"),
    ],
)
def test_unsupported_model_is_rejected_before_musa_device_allocation(monkeypatch, xml):
    mj = pytest.importorskip("mujoco")
    if mj.__version__ != "3.3.7":
        pytest.skip("MuJoCo-TYX native state mirroring requires MuJoCo 3.3.7")
    model = compile_source(xml)
    allocate = Mock(side_effect=AssertionError("MUSA device allocation was reached"))
    monkeypatch.setattr(MuJoCoTyxRuntime, "_build_device", allocate)

    with pytest.raises(MuJoCoTyxUnsupported) as caught:
        MuJoCoRuntime(model, mode="musa")

    assert [issue.code for issue in caught.value.issues] == ["musa-domain"]
    allocate.assert_not_called()
