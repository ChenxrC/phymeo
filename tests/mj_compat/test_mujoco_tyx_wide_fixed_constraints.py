"""Full generalized coordinates on two fixed-base arms in the native-address T4 kernels."""

import os
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from phymeo.backends._mujoco_tyx_runtime import _require_musa_plan
from phymeo.backends.mujoco_runtime import MuJoCoControl, MuJoCoInitialState, MuJoCoRuntime
from phymeo.backends.mujoco_tyx import MuJoCoTyxUnsupported
from phymeo.backends.mujoco_tyx._model import WIDTH, compile_model
from phymeo.builders.mujoco_compiler import compile_mujoco_xml


def _xml(nv, *, equality=False):
    root = ET.Element("mujoco")
    ET.SubElement(root, "compiler", angle="radian")
    ET.SubElement(root, "option", gravity="0 0 0", timestep=".001", cone="pyramidal",
                  jacobian="dense", iterations="64", tolerance="1e-8")
    world = ET.SubElement(root, "worldbody")
    actuator = ET.SubElement(root, "actuator")
    for side, count, root_x in (("a", nv // 2, "-.049"), ("b", nv - nv // 2, ".049")):
        parent = world
        for i in range(count):
            pos = f"{root_x} 0 0" if i == 0 else "0 .006 0"
            parent = ET.SubElement(parent, "body", name=f"{side}{i}", pos=pos)
            ET.SubElement(parent, "inertial", pos="0 .003 0", mass=".1", diaginertia=".002 .002 .002")
            joint = ET.SubElement(parent, "joint", name=f"{side}j{i}", armature=".01")
            if i == 0:
                joint.attrib.update(type="slide", axis="1 0 0")
            else:
                joint.attrib.update(type="hinge", axis="0 0 1")
        joint.attrib.update(limited="true", range="-.6 .6")
        ET.SubElement(actuator, "motor", joint=joint.get("name"))
        ET.SubElement(parent, "geom", name=f"{side}_tip", type="sphere",
                      size=".05", pos="0 .012 0", condim="1")
    if equality:
        eq = ET.SubElement(root, "equality")
        ET.SubElement(eq, "joint", joint1="aj1", joint2="bj1")
    return ET.tostring(root, encoding="unicode")


@pytest.mark.parametrize("nv", (8, 9, 18, 35))
def test_native_scalar_forest_layout(nv):
    mj = pytest.importorskip("mujoco")
    model = mj.MjModel.from_xml_string(_xml(nv))
    plan = compile_model(mj, model)
    _require_musa_plan(plan, model, mj)
    assert WIDTH == 8
    assert plan.nq == plan.nv == nv
    assert plan.kind == (2 if nv == WIDTH else 3)
    assert (plan.npair, plan.nlimit, plan.nfriction) == (1, 2, 0)
    if nv > WIDTH:
        assert plan.free_root_bodies == ()
        np.testing.assert_array_equal(plan.dof_ids[:, 1], model.jnt_qposadr)
        np.testing.assert_array_equal(plan.actuator_ids[:, 1], [nv // 2 - 1, nv - 1])
        np.testing.assert_array_equal(plan.ancestors[model.body(f"a{nv//2-1}").id],
                                      np.arange(nv) < nv // 2)
        np.testing.assert_array_equal(plan.ancestors[model.body(f"b{nv-nv//2-1}").id],
                                      np.arange(nv) >= nv // 2)


@pytest.mark.parametrize("nv,eq", [(36, False), (18, True)])
def test_wide_scalar_forest_keeps_size_and_equality_guards(nv, eq):
    mj = pytest.importorskip("mujoco")
    model = mj.MjModel.from_xml_string(_xml(nv, equality=eq))
    with pytest.raises(MuJoCoTyxUnsupported, match="equality" if eq else "joint-domain"):
        compile_model(mj, model)


@pytest.mark.musa
@pytest.mark.skipif(os.environ.get("PHYMEO_TEST_MUSA") != "1", reason="requires a MUSA device")
def test_wide_scalar_contact_and_separation_match_native(tmp_path, monkeypatch):
    mj = pytest.importorskip("mujoco")
    asset = compile_mujoco_xml(_xml(18), require_asset=False)
    m = asset.mj_model
    controls = [.12, -.17]
    cpu, inputs = {}, {}
    for key in (3, 17):
        data = mj.MjData(m)
        if key == 17:
            data.qpos[m.joint("bj0").qposadr[0]] = .04
        data.ctrl[:] = controls
        cpu[key] = data
        inputs[key] = MuJoCoInitialState(data.qpos.copy(), data.qvel.copy())

    def forbidden(*args, **kwargs):
        pytest.fail("a wide MUSA step dispatched native CPU computation")

    with MuJoCoRuntime(asset, mode="musa", initial_states=inputs, world_keys=tuple(inputs),
                       cache_root=tmp_path / "kernels", contact_capacity=2,
                       constraint_capacity=8) as runtime:
        runtime.set_controls({key: MuJoCoControl(controls) for key in inputs})
        for tick in range(1, 4):
            for data in cpu.values():
                mj.mj_step(m, data)
            with monkeypatch.context() as guard:
                for method in ("mj_forward", "mj_step", "mj_contactForce"):
                    guard.setattr(mj, method, forbidden)
                assert runtime.step(.001) == dict.fromkeys(cpu, True)
                published = runtime.integration_snapshot()
            for key, state in published.items():
                data, row = cpu[key], state.last_step
                assert row.backend == "mujoco-tyx-musa"
                assert state.tick == tick
                assert row.contact_time == pytest.approx(.001 * (tick - 1), abs=2e-7)
                np.testing.assert_allclose(state.q, data.qpos, rtol=0, atol=3e-5)
                np.testing.assert_allclose(state.v, data.qvel, rtol=3e-3, atol=3e-4)
                np.testing.assert_allclose(row.qfrc_constraint, data.qfrc_constraint, rtol=3e-3, atol=3e-3)
                assert len(row.contacts) == data.ncon == int(key == 3)
                assert abs(data.qvel[-1]) > 1e-5
                if data.ncon:
                    assert data.qfrc_constraint[0] < -.01 and data.qfrc_constraint[9] > .01
                    assert abs(data.qfrc_constraint[-1]) > 1e-4
                    native_wrench = np.zeros(6)
                    mj.mj_contactForce(m, data, 0, native_wrench)
                    force = data.contact[0].frame.reshape(3, 3).T @ native_wrench[:3]
                    contact = row.contacts[0]
                    assert tuple(contact.geometry_ids) == tuple(data.contact[0].geom)
                    np.testing.assert_allclose(contact.force_on_geometry2_world, force, rtol=3e-3, atol=3e-3)
                    np.testing.assert_allclose(contact.force_on_geometry1_world, -force, rtol=3e-3, atol=3e-3)
