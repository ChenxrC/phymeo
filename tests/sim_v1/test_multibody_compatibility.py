"""Qualification from authored files to accepted physical readings on each PhyCore engine."""

import os
import sys
from importlib import import_module
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from phymeo import sim

ASSETS = Path(__file__).resolve().parents[1] / "reference_newton/robot"
PANDA = ASSETS.parents[2] / "src/phymeo/builders/panda_assets/panda.urdf"
ARM_FILES = [("urdf", "arm.urdf"), ("mjcf", "arm.mjcf.xml"),
             ("usd", "arm.usda"), ("usd", "arm_cm_y.usda")]


@pytest.fixture(params=[
    pytest.param("llvm", marks=pytest.mark.tyx),
    pytest.param("tyx_cuda", marks=(pytest.mark.tyx, pytest.mark.cuda)),
    pytest.param("native_cuda", marks=(pytest.mark.tyx, pytest.mark.cuda)),
])
def engine(request):
    name = request.param
    tx = pytest.importorskip("tyx")
    if name != "llvm" and not tx.cuda.is_available():
        pytest.skip("CUDA device required")
    if name == "native_cuda" and not os.environ.get("PHYMEO_PHYCORE_SOURCES"):
        pytest.skip("native GPU payload required")
    from tyx.compat import warp as wp
    with wp.use_cpu_mode("cpu_llvm"):
        yield name


def device(engine):
    return "cpu" if engine == "llvm" else "cuda:0"


def bind(model, engine, **kwargs):
    solver = sim.solvers.SolverPhyCore(model, use_mujoco_tyx=engine != "native_cuda", **kwargs)
    assert solver.backend == ("phycore_cuda" if engine == "native_cuda" else "mujoco_tyx")
    return solver


def advance(model, solver, control):
    start, out = model.state(), model.state()
    receipt = solver.step(start, out, control, dt=.001)
    assert receipt.status == sim.StepStatus.ACCEPTED, receipt.reason
    assert start.time[0] == 0 and out.time[0] == pytest.approx(.001)
    assert np.isfinite(out.joint_q).all() and np.isfinite(out.joint_qd).all()
    return out


def require_usd(request):
    if request.config.getoption("--require-phycore-cuda"):
        import_module("pxr.Usd")  # Required on the model qualification runner.
    else:
        pytest.importorskip("pxr.Usd")


@pytest.mark.parametrize("kind,filename", [*ARM_FILES, ("usd", "arm.usdc"), ("usd", "arm.usdz")])
def test_arm_matches_mujoco_reference(kind, filename, engine, record_property, request, tmp_path, monkeypatch):
    path = ASSETS / filename
    if kind == "usd":
        require_usd(request)
        if path.suffix in (".usdc", ".usdz"):
            from pxr import Sdf, UsdUtils
            source = ASSETS / "arm.usda"
            path = tmp_path / filename
            if path.suffix == ".usdc":
                assert Sdf.Layer.FindOrOpen(str(source)).Export(str(path))
            else:
                assert UsdUtils.CreateNewUsdzPackage(Sdf.AssetPath(str(source)), str(path))
    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    arm = getattr(builder, f"add_{kind}")(path, name="arm")
    model = builder.finalize(device=device(engine))
    desc = model.joint_descriptions()["arm"]
    assert desc.joint_names == desc.drive_names == ("yaw", "slide")
    np.testing.assert_allclose([r[1:3] for r in desc.limits],
                               [[-np.pi / 2, 2*np.pi / 3], [-.1, .25]], atol=2e-7)
    yaw = model.lookup(arm, "joint", "yaw")
    control = model.control()
    control.set_external_joint_effort(yaw, 2.)
    with bind(model, engine) as solver:
        out = advance(model, solver, control)
        assert solver.observe_joint_effort(out, yaw).external == 2.
    # MuJoCo C 4.1.0: qfrc_applied[0]=2, zero gravity, Euler 1 ms, mj_forward after mj_step.
    np.testing.assert_allclose(out.joint_qd, [.00739884393, -.00416184971], rtol=2e-5, atol=2e-9)
    np.testing.assert_allclose(out.joint_q, [.00000739884393, -.00000416184971], atol=2e-10)
    # Public kinematics uses the PHYMEO-owned model even with an older native Host.
    monkeypatch.setitem(sys.modules, "phycore_tyx", None)
    pose = model.kinematics("arm").published_transforms(out, 0)["tool"]
    np.testing.assert_allclose(pose[:3, 3], [.75, -.5000004624, .125], rtol=0, atol=1e-7)
    np.testing.assert_allclose(pose[:3, 0], [-out.joint_q[0], 1., 0.], atol=3e-7)
    xyz, quat = sim.link_pose(model, out.snapshot(), model.lookup(arm, "link", "tool"))
    np.testing.assert_allclose(xyz, pose[:3, 3], rtol=0, atol=1e-7)
    half_angle = (np.pi / 2 + out.joint_q[0]) / 2
    reference = np.array([0., 0., np.sin(half_angle), np.cos(half_angle)])
    np.testing.assert_allclose(np.sign(np.dot(quat, reference)) * np.asarray(quat), reference, atol=3e-7)
    record_property("q_qd_xyz", [*out.joint_q, *out.joint_qd, *pose[:3, 3]])


@pytest.mark.parametrize("kind,filename", ARM_FILES[:3])
def test_tool_sphere_support(kind, filename, engine, record_property, request):
    if kind == "usd":
        require_usd(request)
    builder = sim.ModelBuilder()
    builder.add_ground_plane()
    s = np.sqrt(.5)
    getattr(builder, f"add_{kind}")(ASSETS / filename, name="arm",
                                   base_orientation=(s, 0, 0, s), base_position=(0, 0, .40525))
    model = builder.finalize(device=device(engine))
    with bind(model, engine, contact_observations=True) as solver:
        out = advance(model, solver, model.control())
        observation = solver.observe_constraints(out, world=0)
        assert observation.stamp.tick == 1 and observation.stamp.world_key == 0
        contact, = observation.contacts
        ground_first = contact.first.name == "ground::surface"
        ground, tool = (contact.first, contact.second) if ground_first else (contact.second, contact.first)
        assert ground.name == "ground::surface" and "marker" in tool.name
        force = contact.force_n[2] if ground_first else -contact.force_n[2]
        assert force == pytest.approx(6.18591, rel=.001)
        assert contact.position_m[2] == pytest.approx(-.0005, abs=1e-6)
        record_property("normal_N", force)


@pytest.mark.parametrize("kind,filename,joint", [
    ("urdf", "mesh_assets/mesh_arm.urdf", "tilt"), ("mjcf", "mesh_assets/mesh_arm.xml", "tilt"),
    ("urdf", "mimic_elbow.urdf", "shaft"), ("urdf", "arm.urdf", "yaw"),
    ("urdf", "panda.urdf", "panda_joint1"),
])
def test_robot_features(kind, filename, joint, engine, record_property):
    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    path = PANDA if joint == "panda_joint1" else ASSETS / filename
    opts = {"fixed_base": False} if joint == "yaw" else {}
    arm = getattr(builder, f"add_{kind}")(path, name="arm", **opts)
    if path == PANDA:
        builder.set_initial_state(arm, q=(0, -.785, 0, -2.356, 0, 1.571, .785, .02, .02), qd=(0.,)*9)
    model = builder.finalize(device=device(engine))
    h = model.lookup(arm, "joint", joint)
    control = model.control()
    control.set_external_joint_effort(h, 2.)
    desc = model.joint_descriptions()["arm"]
    with bind(model, engine) as solver:
        out = advance(model, solver, control)
        effort = solver.observe_joint_effort(out, h)
        assert effort.external == 2.
    if joint == "yaw":
        assert desc.dimensions == ((7, 6), (1, 1), (1, 1))
        assert out.joint_q[7] > 1e-6 and out.joint_qd[6] > 1e-3
        assert np.linalg.norm(out.joint_q[3:7]) == pytest.approx(1., abs=1e-6)
        assert np.linalg.norm(out.joint_q[:3]) > 1e-7
    elif joint == "shaft":
        assert desc.followers and desc.drive_names == ("shaft",)
        assert out.joint_q[0] > 0 and effort.constraint < 0
        assert out.joint_q[1] == pytest.approx(1.5*out.joint_q[0]-.125, abs=2e-5)
    elif path == PANDA:
        assert len(desc.joint_names) == 9 and len(desc.drive_names) == 8 and desc.followers
        assert model.state().joint_q[3] == pytest.approx(-2.356)
        assert out.joint_q[0] > 0 and out.joint_qd[0] > 0
    else:
        assert out.joint_q[0] == pytest.approx(8.828e-6, rel=.001)
    record_property("q", out.joint_q.tolist())
    record_property("constraint", effort.constraint)


@pytest.mark.parametrize("limit_kd,q,qd,force", [
    # PHYMEO D0.7 and the explicit Newton 1.9.0 gains, 50 Euler steps at 1 ms.
    (None, [.0002109144, .0000952761], [-.00001560, .00218269], [-.999995, -1.007650]),
    (10., [.0002034315, .0001512286], [.031388, .004474], [-.993982, -.970236]),
])
def test_urdf_point_limits_and_continuous_axis(tmp_path, engine, limit_kd, q, qd, force):
    path = tmp_path / "stops.urdf"
    inertia = ('<inertial><mass value="1"/><inertia ixx=".01" iyy=".01" izz=".01" '
               'ixy="0" ixz="0" iyz="0"/></inertial>')
    names = ("hinge", "slider", "wheel")
    xml = ['<robot name="probe"><link name="base"/>']
    for name, kind in zip(names, ("revolute", "prismatic", "continuous"), strict=True):
        xml.append(f'<link name="{name}">{inertia}</link><joint name="{name}" type="{kind}">'
                   f'<parent link="base"/><child link="{name}"/><axis xyz="1 0 0"/>'
                   '<limit lower="0" upper="0" effort="3" velocity=".2"/>'
                   '<dynamics damping=".05" friction="0"/></joint>')
    path.write_text("".join(xml) + "</robot>")
    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    # Match the bare URDF import's zero armature and disabled PD for the override.
    options = None if limit_kd is None else sim.ArticulationOptions(
        joint_defaults=(("armature", 0.), ("kp", 0.), ("kd", 0.), ("limit_kd", limit_kd)))
    arm = builder.add_urdf(path, name="arm", articulation=options)
    model = builder.finalize(device=device(engine))
    desc = model.joint_descriptions()["arm"]
    assert desc.joint_names == desc.drive_names == names
    assert desc.dimensions == ((1, 1),) * 3
    assert tuple(row[1:] for row in desc.limits) == (
        (0., 0., .2, 3.), (0., 0., .2, 3.), (None, None, .2, 3.))
    joints = [model.lookup(arm, "joint", name) for name in names]
    control = model.control()
    with bind(model, engine) as solver:
        if limit_kd is None:
            refs = solver._owner.runtime._model.jnt_solref.numpy()[0, :2]
            np.testing.assert_allclose(refs, [[.006388766, .7], [.06388766, .7]], rtol=2e-6)
        for direction in (1., -1.):
            for joint in joints:
                control.set_external_joint_effort(joint, direction)
            state, out = solver.reset(), model.state()
            np.testing.assert_array_equal(state.joint_q, 0.)
            np.testing.assert_array_equal(state.joint_qd, 0.)
            for _ in range(50):
                receipt = solver.step(state, out, control, dt=.001)
                assert receipt.status is sim.StepStatus.ACCEPTED, receipt.reason
                state, out = out, state
            hinge, slider, wheel = direction * state.joint_q
            np.testing.assert_allclose([hinge, slider], q, atol=2e-7, rtol=0.)
            # Free hinge with implicit damping and a constant external torque.
            assert wheel == pytest.approx(.11714427, abs=2e-6)
            reactions = [solver.observe_joint_effort(state, j).constraint for j in joints]
            np.testing.assert_allclose(np.asarray(reactions)*direction, [*force, 0.], atol=2e-4)
            np.testing.assert_allclose(direction * state.joint_qd, [*qd, 4.414279], atol=2e-5)


def test_planar_three_coordinate_state(tmp_path, engine, record_property):
    path = tmp_path / "planar.urdf"
    path.write_text("""<robot name="probe"><link name="base"/><link name="arm"><inertial>
      <mass value="1"/><inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/>
      </inertial></link><joint name="test" type="planar"><parent link="base"/><child link="arm"/>
      <axis xyz="0 0 1"/></joint></robot>""")
    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    builder.add_urdf(path, name="arm", articulation=sim.ArticulationOptions(
        joint_coordinates=(("test", (.1, .2, .3), (0., 0., 1.)),)))
    model = builder.finalize(device=device(engine))
    assert model.joint_descriptions()["arm"].dimensions == ((3, 3),)
    np.testing.assert_allclose(model.state().joint_q, [.1, .2, .3], atol=1e-7)
    with bind(model, engine) as solver:
        out = advance(model, solver, model.control())
    np.testing.assert_allclose(out.joint_q, [.1, .2, .301], atol=1e-6)
    np.testing.assert_allclose(out.joint_qd, [0, 0, 1], atol=1e-6)
    record_property("q", out.joint_q.tolist())


@pytest.mark.parametrize("kind,filename", ARM_FILES[:3])
def test_drive_and_upper_stop(kind, filename, engine, request, record_property):
    if kind == "usd":
        require_usd(request)
    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    arm = getattr(builder, f"add_{kind}")(ASSETS / filename, name="arm")
    builder.set_initial_state(arm, q=(0, .24999), qd=(0, .5))
    builder.set_drive(arm, kp=0., kd=0., effort_limit=3.)
    model = builder.finalize(device=device(engine))
    slide = model.lookup(arm, "joint", "slide")
    control = model.control()
    control.set_joint_targets(arm, feedforward=(0., 80.))
    with bind(model, engine) as solver:
        first = advance(model, solver, control)
        second = model.state()
        receipt = solver.step(first, second, control, dt=.001)
        assert receipt.status == sim.StepStatus.ACCEPTED
        effort = solver.observe_joint_effort(second, slide)
        assert effort.external == 0. and effort.drive == pytest.approx(3.)
        assert effort.constraint < -3.
        assert second.joint_qd[1] < first.joint_qd[1]
        record_property("stop_N", effort.constraint)


def test_mimic_equality_and_limit_response_after_selected_reset(tmp_path, engine):
    # Newton 1.9.0 SolverMuJoCo, 1 N on the leader, 50 Euler steps of 1 ms.
    path = tmp_path / "coupled.urdf"
    xml = ['<robot name="pair"><link name="base"/>']
    for name, low, high, relation in (
        ("leader", 0., .04, ""),
        ("guard", -.04, 0., '<mimic joint="leader" multiplier="1" offset="0"/>'),
    ):
        xml.append(f'<link name="{name}"><inertial><mass value="1"/>'
                   '<inertia ixx=".01" iyy=".01" izz=".01" ixy="0" ixz="0" iyz="0"/></inertial></link>'
                   f'<joint name="{name}" type="prismatic"><parent link="base"/><child link="{name}"/>'
                   f'<axis xyz="1 0 0"/><limit lower="{low}" upper="{high}" effort="10" velocity="5"/>'
                   f'<dynamics damping=".05"/>{relation}</joint>')
    path.write_text("".join(xml) + "</robot>")
    template = sim.ModelBuilder(gravity=(0., 0., 0.))
    template.add_urdf(path, name="pair", articulation=sim.ArticulationOptions(
        # Pin the Newton reference gains for the historical mimic trajectory.
        joint_defaults=(("kp", 0.), ("kd", 0.), ("armature", 0.), ("frictionloss", 0.), ("limit_kd", 10.))))
    builder = sim.ModelBuilder(gravity=template.gravity)
    builder.replicate(template, copy_count=2)
    model = builder.finalize(device=device(engine))
    state, out, control = model.state(), model.state(), model.control()
    for world in model.world_keys:
        asset = model.find_instance("pair", world=world)
        control.set_external_joint_effort(model.lookup(asset, "joint", "leader"), 1.)
    with bind(model, engine) as solver:
        native = solver._owner.runtime._model
        np.testing.assert_allclose(native.eq_solref.numpy()[0, 0], [.02, 1.])
        np.testing.assert_allclose(native.eq_solimp.numpy()[0, 0], [.9, .95, .001, .5, 2.])
        np.testing.assert_allclose(native.jnt_solref.numpy()[0], [[4., .01118034]] * 2, rtol=2e-6)
        for _ in range(50):
            receipt = solver.step(state, out, control, dt=.001)
            assert receipt.status is sim.StepStatus.ACCEPTED, receipt.reason
            state, out = out, state
        np.testing.assert_allclose(state.joint_q, [.000172604, .000116242] * 2, atol=2e-7)
        np.testing.assert_allclose(state.joint_qd, [.00483995, .00391282] * 2, atol=2e-5)
        forces = {w: solver.observe_constraints(state, world=w).generalized_force for w in model.world_keys}
        for force in forces.values():
            np.testing.assert_allclose(force, [-.977341, .0442904], atol=2e-4)
        previous = state.joint_q.copy()
        state = solver.reset(worlds=[0])
        np.testing.assert_array_equal(state.joint_q[:2], 0.)
        np.testing.assert_array_equal(state.joint_q[2:], previous[2:])
        np.testing.assert_array_equal(solver.observe_constraints(state, world=1).generalized_force, forces[1])
        out = model.state()  # Reset starts a new publication generation.
        receipt = solver.step(state, out, control, dt=.001)
        assert receipt.status is sim.StepStatus.ACCEPTED, receipt.reason
        assert 0 < out.joint_q[1] < out.joint_q[0] < 2e-6
        assert out.joint_q[2] > previous[2]


def test_original_poser_mimic(engine, record_property):
    path = os.environ.get("PHYMEO_POSER_URDF")
    if not path:
        pytest.skip("set PHYMEO_POSER_URDF to qualify the unmodified customer file")
    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    arm = builder.add_urdf(path, name="arm")
    model = builder.finalize(device=device(engine))
    desc = model.joint_descriptions()["arm"]
    limits = {r[0]: r[1:3] for r in desc.limits}
    np.testing.assert_allclose(limits["travel_stop"], [0, .04])
    np.testing.assert_allclose(limits["guard_slide"], [-.04, 0])
    lead = desc.joint_names.index("travel_stop")
    follow = desc.joint_names.index("guard_slide")
    assert "travel_stop" in desc.drive_names and "guard_slide" not in desc.drive_names
    handle = model.lookup(arm, "joint", "travel_stop")
    control = model.control()
    control.set_external_joint_effort(handle, 1.)
    with bind(model, engine) as solver:
        out = advance(model, solver, control)
        effort = solver.observe_joint_effort(out, handle)
    assert 0 < out.joint_q[lead] < 2e-6
    assert 0 < out.joint_q[follow] < 2e-6
    assert effort.external == 1. and effort.constraint < 0
    record_property("travel_guard_m", [out.joint_q[lead], out.joint_q[follow]])


def test_named_mjcf_free_bodies(tmp_path, engine, record_property):
    path = tmp_path / "free.xml"
    path.write_text("""<mujoco><worldbody>
      <body name="sphere" pos="0 0 1"><freejoint name="ball_root"/>
        <geom name="ball" type="sphere" size=".05" mass="1"/></body>
      <body name="box" pos="1 0 2"><freejoint name="box_root"/>
        <geom name="block" type="box" size=".05 .05 .05" mass="1"/></body>
      </worldbody></mujoco>""")
    builder = sim.ModelBuilder()
    builder.add_mjcf(path, name="asset")
    model = builder.finalize(device=device(engine))
    desc = model.joint_descriptions()["asset"]
    assert desc.joint_names == ("ball_root", "box_root")
    assert desc.dimensions == ((7, 6), (7, 6))
    with bind(model, engine) as solver:
        out = advance(model, solver, model.control())
    np.testing.assert_allclose(out.joint_q[[2, 9]], np.array([1., 2.]) - 9.81e-6, atol=7e-8, rtol=0)
    np.testing.assert_allclose(out.joint_qd[[2, 8]], -.00981, atol=1e-8, rtol=0)
    record_property("vertical_velocity_m_s", out.joint_qd[[2, 8]].tolist())


@pytest.mark.parametrize("kind", ["urdf_metadata", "mjcf_equality"])
def test_authored_joint_features(tmp_path, engine, kind, record_property):
    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    if kind == "urdf_metadata":
        root = ET.parse(ASSETS / "arm.urdf").getroot()
        yaw = root.find("joint[@name='yaw']")
        ET.SubElement(yaw, "calibration", rising=".1")
        ET.SubElement(yaw, "safety_controller", soft_lower_limit="-1", soft_upper_limit="1",
                      k_position="10", k_velocity="2")
        path = tmp_path / "metadata.urdf"
        ET.ElementTree(root).write(path)
        arm = builder.add_urdf(path, name="arm")
    else:
        root = ET.parse(ASSETS / "arm.mjcf.xml").getroot()
        ET.SubElement(ET.SubElement(root, "equality"), "joint", name="pin",
                      joint1="yaw", polycoef="0 0 0 0 0")
        path = tmp_path / "pinned.xml"
        ET.ElementTree(root).write(path)
        arm = builder.add_mjcf(path, name="arm")
    model = builder.finalize(device=device(engine))
    handle = model.lookup(arm, "joint", "yaw")
    control = model.control()
    control.set_external_joint_effort(handle, 2.)
    with bind(model, engine) as solver:
        out = advance(model, solver, control)
        load = solver.observe_joint_effort(out, handle)
    if kind == "mjcf_equality":
        assert load.constraint < -1. and abs(out.joint_q[0]) < 2e-6
    else:
        assert out.joint_q[0] == pytest.approx(7.39884393e-6, rel=2e-5)
        assert load.constraint == 0.
    record_property("yaw_rad", out.joint_q[0])
    record_property("constraint_Nm", load.constraint)


def test_mjcf_fromto_gap(engine):
    builder = sim.ModelBuilder()
    builder.add_mjcf(ASSETS / "joint_interval_arm.xml", name="arm")
    model = builder.finalize(device=device(engine))
    with pytest.raises((ValueError, NotImplementedError), match="fromto"):
        bind(model, engine)


@pytest.mark.parametrize("declaration,reason", [
    ('<sensor><gyro name="imu" site="absent"/></sensor>', "unknown IMU site"),
    ('<keyframe><key name="home" qpos="0 0 0 1 0 0 0 0"/></keyframe>', "invalid qpos size, expected 7"),
])
def test_free_root_observer_validation(tmp_path, declaration, reason):
    path = tmp_path / "bad.xml"
    path.write_text('<mujoco><worldbody><body name="base"><freejoint/>'
                    '<geom type="sphere" size=".1"/></body></worldbody>' + declaration + '</mujoco>')
    with pytest.raises(ValueError, match=reason):
        sim.ModelBuilder().add_mjcf(path)


@pytest.mark.parametrize("kind,pattern,root,tip,counts,expected_tip", [
    ("mjcf", "*unitree_h1*/unitree_h1/mjcf/h1.xml", "pelvis", "left_ankle_link",
     (26, 25), (.039468, .20286, .12579019)),
    ("usd", "*ur10*/universal_robots_ur10/usd/ur10_instanceable.usda", "base_link", "ee_link",
     (13, 12), (1.1842999, .25614099, .011590125)),
])
def test_industrial_free_root_first_step(kind, pattern, root, tip, counts, expected_tip,
                                         request, record_property):
    cache = os.environ.get("PHYMEO_NEWTON_ASSET_CACHE")
    if not cache:
        pytest.skip("point PHYMEO_NEWTON_ASSET_CACHE at the pinned Newton asset packs")
    if kind == "usd":
        require_usd(request)
    tx = pytest.importorskip("tyx")
    from tyx.compat import warp as wp

    path, = sorted(Path(cache).glob(pattern))
    builder = sim.ModelBuilder()
    arm = getattr(builder, f"add_{kind}")(path, name="arm")
    devices = [("cpu", ("llvm",))]
    if tx.cuda.is_available():
        gpu_engines = ("tyx_cuda", "native_cuda") if os.environ.get("PHYMEO_PHYCORE_SOURCES") else ("tyx_cuda",)
        devices.append(("cuda:0", gpu_engines))
    for target, engines in devices:
        model = builder.finalize(device=target)
        desc = model.joint_descriptions()["arm"]
        assert desc.dimensions == ((7, 6),) + ((1, 1),) * (counts[1] - 6)
        if kind == "mjcf":
            expected = tuple(j.get("name") for j in ET.parse(path).findall(".//worldbody//joint"))
            assert desc.joint_names == ("pelvis_free", *expected)
            compilation = model.multibody_template.compilation
            assert len(compilation.imported_actuators) == 19
            for joint in compilation.native_joints[1:]:
                assert joint[5] == (.1,) and joint[8] == (1.,)
            assert len([row for row in desc.limits if row[1] is not None]) == 19
        else:
            assert desc.joint_names == ("rootJoint", "shoulder_pan_joint", "shoulder_lift_joint",
                                        "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")
            np.testing.assert_allclose([row[4] for row in desc.limits[1:]], model.drive_effort_limit)
            assert len(model.multibody_template.contact_shapes) == 14
        fk = model.kinematics("arm")
        initial = model.state()
        before = fk.published_transforms(initial, 0)
        for engine in engines:
            with wp.use_cpu_mode("cpu_llvm"), bind(model, engine) as solver:
                out = advance(model, solver, model.control())
                if kind == "usd":
                    control = model.control()
                    control.set_joint_targets(arm, q=(.001, 0., 0., 0., 0., 0.))
                    next_state = model.state()
                    receipt = solver.step(out, next_state, control, dt=.001)
                    assert receipt.status == sim.StepStatus.ACCEPTED, receipt.reason
                    # An acceleration drive specifies angular acceleration independently of inertia.
                    measured = (next_state.joint_qd[6:] - out.joint_qd[6:]) / .001
                    np.testing.assert_allclose(measured, [.349066, 0, 0, 0, 0, 0], atol=.003)
            after = fk.published_transforms(out, 0)
            q, v = initial.joint_q.copy(), initial.joint_qd.copy()
            assert (len(q), len(v)) == counts
            q[2] -= 9.81e-6
            v[2] -= .00981
            np.testing.assert_allclose(out.joint_q, q, rtol=0, atol=2e-7)
            np.testing.assert_allclose(out.joint_qd, v, rtol=0, atol=1e-6)
            for link in (root, tip):
                expected_pose = before[link].copy()
                expected_pose[2, 3] -= 9.81e-6
                np.testing.assert_allclose(after[link], expected_pose, rtol=0, atol=3e-7)
            np.testing.assert_allclose(after[tip][:3, 3], expected_tip, rtol=0, atol=5e-7)
            tip_rotation = np.eye(3) if kind == "mjcf" else [[0, 0, -1], [1, 0, 0], [0, -1, 0]]
            np.testing.assert_allclose(after[tip][:3, :3], tip_rotation, rtol=0, atol=1e-6)
            record_property(engine, list(map(float, (out.joint_q[2], out.joint_qd[2], *after[tip][:3, 3]))))
