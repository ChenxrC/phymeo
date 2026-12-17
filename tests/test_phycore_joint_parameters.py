"""Constraint declarations must survive scalar and articulated model lowering."""
import numpy as np
import pytest

from phymeo.builders.native_assembly import NativeAssetInstance, NativeJointInput
from phymeo.builders.primitive_phycore import compile_phymeo_native, native_contact_parameters


def test_limit_damping_policy_preserves_authored_values():
    from phymeo._joint_constraints import JointConstraint

    # f = 2 * (1 - .8) = .4, so a stiffness of 250 yields sqrt(k) = 10.
    imp = (.6, .8, .001, .5, 2.)
    spec = JointConstraint.from_gains(ke=250., limit_imp=imp)
    np.testing.assert_allclose(spec.reference(2.), [1. / 7., .7])
    assert JointConstraint.from_gains(kd=0.).reference(2.) == (.02, 1.)
    assert JointConstraint.from_gains(ke=0.).reference(2.) == (.02, 1.)
    assert JointConstraint.from_gains(limit_ref=(-8., -6.)).reference(2.) == (-8., -6.)
    with pytest.raises(ValueError, match="finite FP32"):
        JointConstraint.from_gains(kd=float("nan"))


def test_default_limit_settles_under_saturated_position_drive():
    # Reduced Phyzoic physics_authoring fixture. I_ref = .03 + 1 * .25**2 + .01.
    # The old constant limit_kd=10 still oscillated past .27 rad at t=1 s.
    xml = """<robot name="lever"><link name="base"/><link name="tip">
        <inertial><origin xyz=".25 0 0"/><mass value="1"/>
        <inertia ixx=".01" iyy=".03" izz=".03" ixy="0" ixz="0" iyz="0"/></inertial>
        </link><joint name="pin" type="revolute"><parent link="base"/><child link="tip"/>
        <axis xyz="0 0 1"/><limit lower="-.25" upper=".25" effort="20" velocity="2"/>
        <dynamics damping=".1" friction=".05"/></joint></robot>"""
    drive = NativeJointInput("pin", kp=100., kd=5., target_position=.8, armature=.01)
    asset = NativeAssetInstance("lever", "lever.urdf", urdf_xml=xml, drive_mode="scalar_pd", joints=(drive,))
    template = compile_phymeo_native(assets=(asset,), timestep=.001, gravity=(0., 0., 0.),
                                     integrator="euler", rigid_shapes=(), static_shapes=(), cpu=True)
    runtime = template.bind(1).create_cpu_runtime(nconmax=8, njmax=32)
    try:
        storage = runtime.storage_binding()
        for steps in (1000, 100):
            ticket = runtime.begin_execution()
            runtime.enqueue_step(ticket, steps=steps)
            runtime.complete_execution(ticket)
            runtime.accept_execution(ticket)
            for field, value, tol in (("qpos", .252, 1e-4), ("qvel", 0., 1e-3), ("qfrc_constraint", -20., .1)):
                actual = storage.borrow(field, runtime.active_bank).numpy()
                np.testing.assert_allclose(actual, value, atol=tol, rtol=0.)
    finally:
        runtime.close()


def test_nominal_contact_restitution_does_not_use_joint_gains():
    assert native_contact_parameters({"restitution": 0.}) == {}
    assert native_contact_parameters({"solref": (.03, .6)}) == {"solref": (.03, .6)}
    with pytest.raises(ValueError, match="explicit solref"):
        native_contact_parameters({"restitution": .9, "solref": (.03, .6)})
    for coefficient, damping in ((.9, -3.351845), (1., 0.)):
        params = native_contact_parameters({"restitution": coefficient})
        np.testing.assert_allclose(params["solref"], [-2500., damping], rtol=2e-6)


@pytest.mark.parametrize("kind,mass,inertia,dt,expected", [
    ("prismatic", .25, .01, .0005, (1., .02236068)),
    ("prismatic", 4., .01, .002, (16., .00559017)),
    ("revolute", 1., .002, .002, (.008, .25)),
    ("revolute", 1., .04, .0005, (.16, .0559017)),
])
@pytest.mark.parametrize("limit_kd", [None, 10.])
def test_reference_weight_and_cold_inertia_change(kind, mass, inertia, dt, expected, limit_kd):
    xml = f"""<robot name="probe"><link name="base"/>
        <link name="tip"><inertial><mass value="{mass}"/>
        <inertia ixx="{inertia}" iyy="{inertia}" izz="{inertia}" ixy="0" ixz="0" iyz="0"/>
        </inertial></link><joint name="axis" type="{kind}">
        <parent link="base"/><child link="tip"/><axis xyz="1 0 0"/>
        <limit lower="0" upper="0" effort="10" velocity="5"/></joint></robot>"""
    asset = NativeAssetInstance("probe", "probe.urdf", urdf_xml=xml, drive_mode="scalar_pd",
                                joints=(NativeJointInput("axis", limit_kd=limit_kd),),
                                joint_defaults=(("kp", 0.), ("kd", 0.), ("armature", 0.)))
    template = compile_phymeo_native(assets=(asset,), timestep=dt, gravity=(0., 0., 0.),
                                     integrator="euler", rigid_shapes=(), static_shapes=(), cpu=True)
    runtime = template.bind(2).create_cpu_runtime(nconmax=8, njmax=32)
    body = next(idx for name, idx, *_ in template.body_bindings if name == "probe::tip")
    try:
        def check(reference):
            np.testing.assert_allclose(runtime._model.jnt_solref.numpy()[0, 0], reference, rtol=2e-6)

        if limit_kd is None:
            weight = mass if kind == "prismatic" else inertia
            expected = (np.sqrt(weight / 500.) / .7, .7)
        check(expected)
        if kind == "prismatic":
            runtime.update_articulated_body_inertia(body, mass=mass * 2.)
        else:
            runtime.update_articulated_body_inertia(body, diag_inertia=(inertia * 2.,) * 3)
        # Doubling the effective inertia halves the inverse weight.
        changed = ((np.sqrt(2.) * expected[0], .7) if limit_kd is None
                   else (2. * expected[0], expected[1] / np.sqrt(2.)))
        check(changed)
        runtime.reset(np.array([True, False]))
        check(changed)
    finally:
        runtime.close()


def test_urdf_joint_inertia_and_independent_limit_gains(tmp_path):
    from tyx import use_device

    from phymeo._multibody import primitive

    rows = ['<robot name="fixture"><link name="base"/>']
    for name, kind in (("pin", "revolute"), ("rail", "prismatic"), ("wheel", "continuous")):
        rows.append(f"""<link name="{name}"><inertial><mass value="1"/>
            <inertia ixx=".01" iyy=".01" izz=".01" ixy="0" ixz="0" iyz="0"/></inertial></link>
            <joint name="{name}" type="{kind}"><parent link="base"/><child link="{name}"/>
            <axis xyz="1 0 0"/><limit lower="-1" upper="1" effort="3" velocity="1"/>
            <dynamics damping=".05"/></joint>""")
    path = tmp_path / "axes.urdf"
    path.write_text("".join(rows) + "</robot>")
    asset = NativeAssetInstance(
        "arm", str(path), drive_mode="scalar_pd",
        joint_defaults=(("armature", 0.), ("kp", 0.), ("kd", 0.), ("limit_kd", 20.)),
        joints=(NativeJointInput("pin", limit_kd=10.), NativeJointInput("rail", limit_ke=2000.)),
    )
    template = compile_phymeo_native(assets=(asset,), timestep=.001, gravity=(0., 0., 0.),
                                     integrator="euler", rigid_shapes=(), static_shapes=(), cpu=True)
    with use_device("cpu"):
        m = template.compilation.upload_model(primitive)
    np.testing.assert_array_equal(m.jnt_limited.numpy().reshape(-1), [True, True, False])
    np.testing.assert_allclose(m.dof_damping.numpy(), .05)
    np.testing.assert_allclose(m.jnt_solref.numpy()[0],
                               [[.04, .1118034], [2., .05], [.02, .2236068]], rtol=2e-6)


def _compile(tmp_path, xml, **options):
    from tyx import use_device

    from phymeo._multibody import primitive

    path = tmp_path / "limits.xml"
    path.write_text(xml)
    asset = NativeAssetInstance("arm", str(path), drive_mode="scalar_pd", **options)
    template = compile_phymeo_native(assets=(asset,), timestep=.001, gravity=(0., 0., 0.),
                                     integrator="euler", rigid_shapes=(), static_shapes=(), cpu=True)
    with use_device("cpu"):
        return template.compilation.upload_model(primitive)


@pytest.mark.parametrize("tree", [False, True])
def test_mjcf_authored_joint_parameters_and_dof_layout(tmp_path, tree):
    # Three friction rows for the ball, one limit row per joint.
    root = ('<body name="root"><inertial pos="0 0 0" mass="1" diaginertia=".1 .1 .1"/>'
            '<joint name="ball" type="ball" frictionloss=".1" solreffriction=".012 .7"/>'
            '</body>') if tree else ""
    xml = f"""<mujoco><compiler angle="radian"/>
      <default><default class="stop"><joint solreflimit="-5 -6" solimplimit=".7 .8 .01 .6 3"
        solreffriction=".031 .8" solimpfriction=".6 .7 .02 .4 4"/></default></default>
      <worldbody>{root}<body name="link">
        <inertial pos="0 0 0" mass="1" diaginertia=".1 .1 .1"/>
        <joint name="pin" class="stop" type="hinge" range="-1 1" frictionloss=".1"
               solreflimit="-8" solimplimit=".65 .9"/>
      </body></worldbody></mujoco>"""
    m = _compile(tmp_path, xml, joints=(NativeJointInput("pin", limit_ke=700., limit_kd=4.),))
    np.testing.assert_allclose(m.jnt_solref.numpy()[0, -1], [-8., -6.])
    np.testing.assert_allclose(m.jnt_solimp.numpy()[0, -1], [.65, .9, .01, .6, 3.])
    np.testing.assert_allclose(m.dof_solref.numpy()[0, -1], [.031, .8])
    np.testing.assert_allclose(m.dof_solimp.numpy()[0, -1], [.6, .7, .02, .4, 4.])
    if tree:
        np.testing.assert_allclose(m.dof_solref.numpy()[0, :3], [[.012, .7]] * 3)
        np.testing.assert_allclose(m.jnt_solref.numpy()[0, 0], [.02, 1.])


@pytest.mark.parametrize("gains, expected", [
    ({}, [.02, 1.]), ({"limit_ke": 0.}, [.02, 1.]), ({"limit_kd": 0.}, [.02, 1.]),
    ({"limit_ke": 100.}, [2., .5 / np.sqrt(10.)]),
    ({"limit_ke": 100., "limit_kd": 20.}, [1., 1. / np.sqrt(10.)]),
])
def test_mjcf_native_default_or_authored_force_gains(tmp_path, gains, expected):
    xml = """<mujoco><worldbody><body name="box">
        <inertial pos="0 0 0" mass="2" diaginertia="1 1 1"/>
        <joint name="slide" type="slide" range="-1 1" solimplimit=".6 .8"/>
    </body></worldbody></mujoco>"""
    m = _compile(tmp_path, xml, joint_defaults=tuple(gains.items()))
    np.testing.assert_allclose(m.jnt_solref.numpy()[0, 0], expected, rtol=2e-6)


@pytest.mark.parametrize("field", ['solimplimit="1 2 3 4 5 6"', 'solreffriction="nan 1"',
                                   'solreflimit=".1 -1"', 'solimpfriction=""'])
def test_invalid_joint_parameters_fail_before_upload(tmp_path, field):
    xml = f"""<mujoco><worldbody><body name="link">
        <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
        <joint name="pin" type="hinge" range="-1 1" {field}/>
    </body></worldbody></mujoco>"""
    with pytest.raises(ValueError, match="solref|solimp"):
        _compile(tmp_path, xml)
