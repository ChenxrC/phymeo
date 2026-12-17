"""Named MJCF initial states through the public model and step contract."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from phymeo import sim


@pytest.mark.parametrize("start", ["default", "home"])
def test_original_h1_keyframe(start, record_property):
    cache = os.environ.get("PHYMEO_NEWTON_ASSET_CACHE")
    if not cache:
        pytest.skip("set PHYMEO_NEWTON_ASSET_CACHE to the pinned H1 pack")
    tyx = pytest.importorskip("tyx")
    from tyx.compat import warp as wp

    path, = Path(cache).glob("*unitree_h1*/unitree_h1/mjcf/h1.xml")
    oracle = json.loads((Path(__file__).resolve().parents[1] /
                         "reference_newton/robot/h1_keyframe_reference.json").read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == oracle["sha256"]
    builder = sim.ModelBuilder()
    builder.add_mjcf(path, name="h1", **({"keyframe": start} if start == "home" else {}))
    targets = [("cpu", [True])]
    if tyx.cuda.is_available():
        targets.append(("cuda:0", [True, False] if os.environ.get("PHYMEO_PHYCORE_SOURCES") else [True]))
    for device, backends in targets:
        model = builder.finalize(device=device)
        fk = model.kinematics("h1")
        for use_tyx in backends:
            with wp.use_cpu_mode("cpu_llvm"), sim.solvers.SolverPhyCore(model, use_mujoco_tyx=use_tyx) as solver:
                assert solver.backend == ("mujoco_tyx" if use_tyx else "phycore_cuda")
                a, out = model.state(), model.state()
                for index, (state, ref) in enumerate(zip((a, out), oracle[start], strict=True)):
                    if index:
                        receipt = solver.step(a, out, model.control(), dt=.001)
                        assert receipt.status == sim.StepStatus.ACCEPTED, receipt.reason
                    assert state.time == (ref["time"],)
                    np.testing.assert_allclose(state.joint_q, ref["q"], rtol=0., atol=2e-7)
                    np.testing.assert_allclose(state.joint_qd, ref["v"], rtol=2e-5, atol=2e-6)
                    poses = fk.published_transforms(state, 0)
                    xyz_error = rotation_error = 0.
                    for name, expected in ref["poses"].items():
                        pose = poses[name]
                        np.testing.assert_allclose(pose[:3, 3], expected["xyz"], rtol=0., atol=3e-7)
                        np.testing.assert_allclose(pose[:3, :3], expected["rotation"], rtol=0., atol=3e-7)
                        xyz_error = max(xyz_error, np.max(np.abs(pose[:3, 3] - expected["xyz"])))
                        rotation_error = max(rotation_error, np.max(np.abs(pose[:3, :3] - expected["rotation"])))
                    record_property(f"{start}-{device}-{solver.backend}-{index}", json.dumps(dict(
                        q=float(np.max(np.abs(state.joint_q - ref["q"]))),
                        v=float(np.max(np.abs(state.joint_qd - ref["v"]))), xyz=float(xyz_error),
                        rotation=float(rotation_error), ankle=poses["left_ankle_link"][:3, 3].tolist())))


def write_probe(path, keys):
    path.write_text('<mujoco><worldbody><body name="ball" pos="1 2 3" quat=".5 .5 .5 .5">'
                    '<freejoint/><geom type="sphere" size=".1" mass="1"/></body></worldbody>'
                    '<keyframe>' + keys + '</keyframe></mujoco>', encoding="utf-8")


@pytest.mark.parametrize("explicit", [False, True])
def test_named_and_unnamed_prefixes_keep_qpos0_and_rotate_into_placement(tmp_path, explicit):
    from tyx.compat import warp as wp
    path = tmp_path / "keys.xml"
    write_probe(path, '<key qpos="4" qvel="2 0 0 0 0 1"/><key name="turn" qpos="1 2 3 0 0 0 2"/>')
    builder = sim.ModelBuilder()
    opts = {"articulation": sim.ArticulationOptions()} if explicit else {}
    builder.add_mjcf(path, keyframe=0, name="probe", base_position=(2, 0, 1),
                     base_orientation=(0, 0, 1, 0), **opts)
    model = builder.finalize(device="cpu")
    with wp.use_cpu_mode("cpu_llvm"), sim.solvers.SolverPhyCore(model, use_mujoco_tyx=True) as solver:
        a, out = model.state(), model.state()
        np.testing.assert_allclose(a.joint_q[:3], [-2, -2, 4])
        np.testing.assert_allclose(a.joint_qd, [-2, 0, 0, 0, 0, 1])
        assert solver.step(a, out, model.control(), dt=.001).status == sim.StepStatus.ACCEPTED
        np.testing.assert_allclose(out.joint_q[:3], [-2.002, -2, 4-.00000981], atol=3e-7, rtol=0)
        reset = solver.reset()
        np.testing.assert_equal(reset.joint_q, a.joint_q)
        np.testing.assert_equal(reset.joint_qd, a.joint_qd)
    b = sim.ModelBuilder()
    b.add_mjcf(path, keyframe="turn")
    np.testing.assert_allclose(b.finalize(device="cpu").initial_q, [1, 2, 3, 0, 0, 1, 0])


@pytest.mark.parametrize("keys,selector,error", [
    ('<key name="a"/><key name="a"/>', None, "duplicate MJCF keyframe"),
    ('<key name="a"/>', "b", "unknown MJCF keyframe"),
    ('<key/>', -1, "invalid MJCF keyframe selector"),
    ('<key qvel="0 0 0 0 0 0 1"/>', None, "invalid qvel size"),
    ('<key act=".1"/>', None, "invalid act size"),
    ('<key time="1 2"/>', 0, "invalid time size"),
])
def test_invalid_keyframe_does_not_register_instance(tmp_path, keys, selector, error):
    path = tmp_path / "keys.xml"
    write_probe(path, keys)
    builder = sim.ModelBuilder()
    with pytest.raises((ValueError, NotImplementedError), match=error):
        builder.add_mjcf(path, name="probe", keyframe=selector)
    write_probe(path, '<key name="a"/>')
    builder.add_mjcf(path, name="probe", keyframe="a")


def test_fixed_root_keyframe_uses_source_order_for_branched_joints(tmp_path):
    reference = Path(__file__).resolve().parents[1] / "reference_newton/robot/arm.mjcf.xml"
    # MJCF writes boom, its tool child, then sibling; the portable joint catalog is breadth-first.
    sibling = '<body name="sibling" pos="0 0 1"><joint name="other" type="hinge" axis="0 0 1" limited="true" range="-90 90"/><inertial mass="1" pos="0 0 0" diaginertia=".1 .1 .1"/></body>'
    source = reference.read_text().replace("    </body>\n  </worldbody>", sibling + "</body></worldbody>")
    path = tmp_path / "branched.xml"
    path.write_text(source.replace("</mujoco>", '<keyframe><key name="pose" qpos=".2 .03 -.4" '
                                   'qvel=".1 .02 -.3"/></keyframe></mujoco>'), encoding="utf-8")
    builder = sim.ModelBuilder()
    builder.add_mjcf(path, name="arm", keyframe="pose")
    model = builder.finalize(device="cpu")
    names = model.instances[0].record.names["joint"]
    assert dict(zip(names, model.initial_q, strict=True)) == {"yaw": .2, "slide": .03, "other": -.4}
    assert dict(zip(names, model.initial_qd, strict=True)) == {"yaw": .1, "slide": .02, "other": -.3}


def test_unselected_control_and_activation_are_not_applied(tmp_path):
    path = tmp_path / "activation.xml"
    path.write_text("""<mujoco><worldbody><body name="base"><freejoint/>
        <geom type="sphere" size=".05"/><body name="arm" pos=".3 0 0"><joint name="yaw"/>
        <geom type="sphere" size=".05"/></body></body></worldbody>
        <actuator><general name="motor" joint="yaw" dyntype="filter"/></actuator>
        <keyframe><key name="energized" qvel="1" ctrl=".8" act=".3"/></keyframe></mujoco>""",
                    encoding="utf-8")
    builder = sim.ModelBuilder()
    builder.add_mjcf(path, name="probe")
    model = builder.finalize(device="cpu")
    np.testing.assert_equal(model.initial_qd, np.zeros(7))
    assert model.multibody_template.compilation.keyframe_reset is None
    chosen = sim.ModelBuilder()
    chosen.add_mjcf(path, name="other", keyframe="energized")
    reset = chosen.finalize(device="cpu").multibody_template.compilation.keyframe_reset
    assert reset.ctrl == ((0, .8),) and reset.act == ((0, .3),)
