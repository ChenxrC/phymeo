"""R3-N fixed FREE+BALL normal sources and independent native qualification.

Tests-first authoring; only the parent may execute this matrix.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_SPEC = importlib.util.spec_from_file_location(
    "free_ball_normal_consumer",
    Path(__file__).parent.parent / "installed" / "check_free_ball_normal.py",
)
case = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(case)
MODES = ("interpret", pytest.param("cuda", marks=pytest.mark.cuda))
CASES = ("feet", "siblings")


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", CASES)
def test_free_ball_normal_complete_native_24_steps(name, mode, tmp_path):
    pytest.importorskip("mujoco")
    journal = case.Journal(tmp_path / "continuous.jsonl.gz")
    try:
        case.continuous(name, mode, journal)
    finally:
        journal.close()


NEGATIVES = {
    # Exact activation XML is retained by the R3-A original-input positive.
    "ball-limit": "free-ball-constraint",
    "scalar-limit": "free-ball-constraint",
    "dry": "free-ball-constraint",
    "spring": "free-ball-spring",
    "free-target": "actuator-domain",
    "ball-affine": "actuator-domain",
    "parent-transmission": "actuator-domain",
    "explicit-pair": "explicit-pairs",
    "exclude": "explicit-excludes",
    "cylinder": "contact-domain",
    "pair-overflow": "contact-layout-capacity",
    "slot-overflow": "contact-layout-capacity",
    "geom-overflow": "contact-layout-capacity",
}


@pytest.mark.parametrize(
    "negative", tuple(name for name in NEGATIVES if name not in ("scalar-limit", "dry"))
)
def test_free_ball_normal_unsupported_precedes_device(negative, monkeypatch, tmp_path):
    mj = pytest.importorskip("mujoco")
    import phymeo.backends._mujoco_tyx_runtime as runtime_module
    from phymeo.backends.mujoco_runtime import MuJoCoRuntime
    from phymeo.backends.mujoco_tyx import MuJoCoTyxUnsupported
    from phymeo.builders.mujoco_compiler import compile_mujoco_xml

    xml = case.negative_source(negative)
    model = mj.MjModel.from_xml_string(xml)
    assert model.nq > model.nv >= 9
    compiled = compile_mujoco_xml(xml, require_asset=False)
    calls = []

    def forbidden(*args, **kwargs):
        calls.append(True)
        raise AssertionError("R3-N unsupported source reached device allocation")

    monkeypatch.setattr(runtime_module.MuJoCoTyxRuntime, "_build_device", forbidden)
    with pytest.raises(MuJoCoTyxUnsupported) as caught:
        MuJoCoRuntime(compiled, mode="interpret", implementation="tyx")
    assert calls == []
    assert NEGATIVES[negative] in {issue.code for issue in caught.value.issues}
    (tmp_path / "source.xml").write_text(xml, encoding="utf-8")
    (tmp_path / "rejection.txt").write_text(repr(caught.value), encoding="utf-8")


@pytest.mark.parametrize("negative", ("ball-limit",))
def test_free_ball_normal_direct_compiler_flags_cannot_bypass_domain(negative):
    mj = pytest.importorskip("mujoco")
    from phymeo.backends.mujoco_tyx import MuJoCoTyxUnsupported
    from phymeo.backends.mujoco_tyx._floating_model import compile_floating_model

    model = mj.MjModel.from_xml_string(case.negative_source(negative))
    with pytest.raises(MuJoCoTyxUnsupported) as caught:
        compile_floating_model(
            mj, model, allow_normal_contacts=True, allow_constraints=True, allow_activation=True
        )
    assert NEGATIVES[negative] in {issue.code for issue in caught.value.issues}


@pytest.mark.parametrize("capacity", ("pairs", "slots"))
def test_free_ball_normal_original_static_capacity_boundary(capacity):
    mj = pytest.importorskip("mujoco")
    from phymeo.backends.mujoco_tyx._model import compile_model
    from phymeo.backends.mujoco_tyx._normal_model import possible_pairs

    model = mj.MjModel.from_xml_string(case.capacity_source(capacity, overflow=False))
    plan = compile_model(mj, model)
    assert plan.normal_contact and plan.base.kind == 3 and plan.native_joint_layout
    assert len(possible_pairs(model)) == (16 if capacity == "pairs" else 4)
    assert len(plan.slot_ids) == (16 if capacity == "pairs" else 32)
    assert plan.nq == model.nq and plan.nv == model.nv
    assert plan.joint_transmission.moment.shape == (3,)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("location", ("root", "child"))
@pytest.mark.parametrize("bad", ("zero", "nonunit"))
def test_free_ball_normal_invalid_quaternion_before_device(
    mode, location, bad, monkeypatch, tmp_path
):
    mj = pytest.importorskip("mujoco")
    import phymeo.backends._mujoco_tyx_runtime as runtime_module
    from phymeo.backends.mujoco_runtime import MuJoCoInitialState, MuJoCoRuntime
    from phymeo.builders.mujoco_compiler import compile_mujoco_xml

    xml = case.source("feet")
    model = mj.MjModel.from_xml_string(xml)
    start = case.initial(mj, model, "feet", 0)
    q = start.q.copy()
    joint = 0 if location == "root" else 1
    adr = int(model.jnt_qposadr[joint]) + (3 if location == "root" else 0)
    q[adr : adr + 4] = np.zeros(4) if bad == "zero" else (1.1, 0, 0, 0)
    calls = []

    def forbidden(*args, **kwargs):
        calls.append(True)
        raise AssertionError("invalid quaternion reached device allocation")

    monkeypatch.setattr(runtime_module.MuJoCoTyxRuntime, "_build_device", forbidden)
    with pytest.raises(ValueError):
        MuJoCoRuntime(
            compile_mujoco_xml(xml, require_asset=False),
            mode=mode,
            implementation="tyx",
            world_keys=case.KEYS,
            initial_states={
                key: MuJoCoInitialState(q, start.v, time=start.time) for key in case.KEYS
            },
        )
    assert calls == []
    journal = case.Journal(tmp_path / "bad-quaternion.jsonl.gz")
    try:
        journal.emit("rejected", source=xml, q=q, v=start.v, location=location, bad=bad)
    finally:
        journal.close()
