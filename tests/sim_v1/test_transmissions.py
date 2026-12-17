"""Kinematics, power and solver integration for the transmission library."""

from math import pi
from pathlib import Path

import numpy as np
import pytest

from phymeo import actuation as ac
from phymeo import sim


def arm_builder(drives=None, **placement):
    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    arm = builder.add_urdf(Path(sim.__file__).with_name("arm.urdf"), actuated_joints=drives, **placement)
    return builder, arm


def boom_line(builder, arm, *, offset=0.4):
    a = builder.add_site(
        body=builder.lookup(arm, "link", "base"), position=(0.25, -0.80, 0.125), name="base_pin"
    )
    b = builder.add_site(body=builder.lookup(arm, "link", "boom"), position=(offset, 0, 0), name="boom_pin")
    return ac.PointToPoint(a, b, zero_length=0.50)


def build_arm(device="cpu", offset=0.4):
    b, arm = arm_builder(("slide",))
    yaw = b.lookup(arm, "joint", "yaw")
    line = boom_line(b, arm, offset=offset)
    handle = b.add_actuator(model=ac.IdealMotor(), transmission=line)
    return b.finalize(device=device), yaw, handle


def advance(solver, a, out, control, model):
    for actuator in model.actuators:
        actuator.step(a, out, control, dt=0.001)
    result = solver.step(a, out, control, dt=0.001)
    assert result.status is sim.StepStatus.ACCEPTED, result.reason


@pytest.mark.parametrize("transmission,factor", [
    (ac.Screw(lead=0.02), 100 * pi),
    (ac.Screw(lead=-0.02), -100 * pi),
    (ac.RackPinion(pitch_radius=0.02), 50),
])
def test_rotary_to_linear(transmission, factor):
    b, arm = arm_builder()
    b.set_initial_state(arm, q=(0.0, 0.01), qd=(0.0, 0.03))
    slide = b.lookup(arm, "joint", "slide")
    h = b.add_actuator(joint=slide, model=ac.IdealMotor(), transmission=transmission)
    m = b.finalize()
    state, out, control = m.state(), m.state(), m.control()
    control.set_actuator(h, effort=0.01)
    with sim.solvers.SolverArticulation(m) as solver:
        advance(solver, state, out, control, m)
    sample = out.actuator(h)
    assert isinstance(m.actuation.descriptor(h).mechanical_port, ac.RotationalPort)
    np.testing.assert_allclose([sample.position, sample.velocity], [0.01 * factor, 0.03 * factor])
    np.testing.assert_allclose(out.drive_effort, [0, 0.01 * factor])
    assert out.drive_effort[1] * 0.03 == pytest.approx(sample.effort * sample.velocity)


@pytest.mark.tyx
def test_dc_motor_screw_back_emf_then_joint_limit():
    pytest.importorskip("tyx")
    b, arm = arm_builder(("slide",))
    b.set_initial_state(arm, q=(0.0, 0.01), qd=(0.0, 0.01))
    feed = b.add_actuator(
        joint=b.lookup(arm, "joint", "slide"),
        model=ac.DCMotor(kt=0.02, resistance=2, supply_voltage=24),
        transmission=ac.Screw(lead=0.01),
    )
    m = b.finalize()
    c = m.control()
    with sim.solvers.SolverArticulation(m) as solver:
        for duty in (0.05, 0.1):
            c.set_actuator(feed, duty=duty)
            out = m.state()
            advance(solver, solver.reset(), out, c, m)
            sample = out.actuator(feed)
            # 10 mm/s at 10 mm/rev produces one revolution per second.
            current = (24 * duty - 0.02 * 2 * pi) / 2
            assert sample.velocity == pytest.approx(2 * pi)
            assert sample.electrical.motor_current == pytest.approx(current)
            assert sample.effort == pytest.approx(0.02 * current)
            # The URDF caps slide force at 8 N, after screw conversion.
            assert out.drive_effort[1] == pytest.approx(min(8, 0.02 * current * 2 * pi / 0.01))


def test_differential_power_and_reversal():
    b, arm = arm_builder()
    other = b.add_urdf(Path(sim.__file__).with_name("arm.urdf"), name="second")
    left, right = (b.lookup(a, "joint", "yaw") for a in (arm, other))
    b.set_initial_state(arm, q=(0.2, 0), qd=(1, 0))
    b.set_initial_state(other, q=(-0.3, 0), qd=(-3, 0))
    h = b.add_actuator(model=ac.IdealMotor(), transmission=ac.Differential(left, right, ratio=4))
    m = b.finalize()
    a, c = m.state(), m.control()
    c.set_actuator(h, effort=2.0)
    packet, (sample,) = m.actuation.evaluate(a, c.freeze(), 0.001)
    np.testing.assert_allclose([sample.position, sample.velocity], [-0.2, -4.0])
    np.testing.assert_allclose(packet.feedforward, [4.0, 0, 4.0, 0])
    assert packet.feedforward @ a.joint_qd == pytest.approx(sample.velocity * sample.effort)


@pytest.mark.parametrize("angle", [0, pi / 3, pi, -0.47])
def test_slider_crank_finite_difference_and_force(angle):
    crank = ac.SliderCrank(crank=0.1, rod=0.4, phase=0.2)
    pos, (ratio,) = crank.position_jacobian((angle,))
    assert 0 <= pos <= 0.2

    def dx(q):
        return crank.position_jacobian((q,))[0]

    assert ratio == pytest.approx((dx(angle + 1e-6) - dx(angle - 1e-6)) / 2e-6, abs=1e-9)
    b, arm = arm_builder()
    yaw = b.lookup(arm, "joint", "yaw")
    b.set_initial_state(arm, q=(0.5, 0), qd=(0, 0))
    h = b.add_actuator(joint=yaw, model=ac.IdealMotor(), transmission=crank)
    m = b.finalize()
    assert isinstance(m.actuation.descriptor(h).mechanical_port, ac.TranslationalPort)
    c = m.control()
    c.set_actuator(h, effort=3)
    packet, _ = m.actuation.evaluate(m.state(), c.freeze(), 0.001)
    assert packet.feedforward[0] == pytest.approx(3 * crank.position_jacobian((0.5,))[1][0])


def test_passive_site_path_and_explicit_step():
    model, yaw, lift = build_arm()
    assert model.joint_target_mode(yaw) is sim.JointTargetMode.NONE
    assert model.site("boom_pin") is lift.transmission.end
    assert model.fingerprint == build_arm()[0].fingerprint
    assert model.fingerprint != build_arm(offset=0.3)[0].fingerprint
    a, out, c = model.state(), model.state(), model.control()
    assert a.actuator(lift).line is None
    c.set_actuator(lift, effort=5)
    with sim.solvers.SolverArticulation(model) as solver:
        lift.step(a, out, c, dt=0.001)
        np.testing.assert_allclose(c.site_f, [1.2, 0])
        assert solver.step(a, out, c, dt=0.001).status is sim.StepStatus.ACCEPTED
        sample = out.actuator(lift)
        assert sample.position == pytest.approx(0)
        assert sample.line.length == pytest.approx(0.5)
        np.testing.assert_allclose(sample.line.direction, (0.8, 0.6, 0))
        np.testing.assert_allclose(sample.line.force_start, (-4., -3., 0))
        np.testing.assert_allclose(sample.line.force_end, (4., 3., 0))
        np.testing.assert_allclose(out.drive_effort, 0)
        assert out.joint_qd[0] == pytest.approx(0.00443930636)
        p, _ = sim.site_pose(model, out.snapshot(), model.site("boom_pin"))
        v, _ = sim.site_velocity(model, out.snapshot(), model.site("boom_pin"))
        advance(solver, out, a, c, model)
        next_sample = a.actuator(lift)
        np.testing.assert_allclose(p, next_sample.line.points[1])
        assert next_sample.velocity == pytest.approx(np.dot(v, next_sample.line.direction))
        assert solver.reset().actuator(lift).line is None
    assert c.freeze().site_effort is None


@pytest.mark.tyx
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
def test_phycore_passive_load_and_user_effort(device):
    tyx = pytest.importorskip("tyx")
    if device == "cuda:0" and not tyx.cuda.is_available():
        pytest.skip("requires actual CUDA")
    model, yaw, lift = build_arm(device)
    a, out, c = model.state(), model.state(), model.control()
    c.set_actuator(lift, effort=5)
    c.set_external_joint_effort(yaw, 0.25)
    with sim.solvers.SolverPhyCore(model, timestep=0.001, use_mujoco_tyx=True) as solver:
        advance(solver, a, out, c, model)
        info = solver.observe_joint_effort(out, yaw)
        np.testing.assert_allclose([info.drive, info.site, info.external], [0., 1.2, 0.25])
        c.set_actuator(lift, effort=0)
        advance(solver, out, a, c, model)
        assert solver.observe_joint_effort(a, yaw).site == 0


@pytest.mark.tyx
def test_site_load_survives_reset_of_another_world():
    pytest.importorskip("tyx")
    b = sim.ModelBuilder(world_keys=(10, 42), gravity=(0, 0, 0))
    handles, joints = [], []
    for key in b.world_keys:
        arm = b.add_urdf(Path(sim.__file__).with_name("arm.urdf"), name="arm",
                         world=key, actuated_joints=("slide",))
        joints.append(b.lookup(arm, "joint", "yaw"))
        handles.append(b.add_actuator(name="lift", model=ac.IdealMotor(), transmission=boom_line(b, arm)))
    model = b.finalize()
    out, c = model.state(), model.control()
    c.set_actuator(handles[0], effort=5)
    c.set_actuator(handles[1], effort=-2)
    with sim.solvers.SolverPhyCore(model, timestep=0.001, use_mujoco_tyx=True) as solver:
        advance(solver, model.state(), out, c, model)
        before = solver.observe_joint_effort(out, joints[0])
        assert before.site == pytest.approx(1.2)
        assert solver.observe_joint_effort(out, joints[1]).site == pytest.approx(-0.48)
        state = solver.reset(worlds=[42])
        assert solver.observe_joint_effort(state, joints[0]) == before
        assert state.actuator(handles[0]).line == out.actuator(handles[0]).line
        assert state.actuator(handles[1]).line is None


def rigid():
    return sim.RigidBody(
        (sim.Shape("box", sim.Box((0.1, 0.1, 0.1))),),
        sim.ExplicitMass(2.0, com=(0, 0.1, 0), inertia_com=np.eye(3)),
    )


def test_two_free_bodies_com_offset_linear_and_angular_reaction():
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    first = b.add_body(rigid(), name="first")
    second = b.add_body(rigid(), name="second", base_position=(1, 0, 0))
    sites = [b.add_site(body=body, position=(0, 0.4, 0)) for body in (first, second)]
    h = b.add_actuator(model=ac.IdealMotor(), transmission=ac.PointToPoint(*sites))
    m = b.finalize()
    a, out, c = m.state(), m.state(), m.control()
    c.set_actuator(h, effort=10)
    with sim.RigidHostSolver(m) as solver:
        advance(solver, a, out, c, m)
    # Each application point is 0.3 m above COM. Both torque and linear impulse balance.
    v = out.joint_qd.reshape(2, 6)
    np.testing.assert_allclose(v[0], [-0.005, 0, 0, 0, 0, 0.003], atol=1e-13)
    np.testing.assert_allclose(v[0] + v[1], 0, atol=1e-13)
    np.testing.assert_allclose(out.actuator(h).line.forces, [[-10, 0, 0], [10, 0, 0]])
    lin, spin = sim.site_velocity(m, out.snapshot(), sites[0])
    np.testing.assert_allclose(spin, v[0, 3:])
    assert lin[0] == pytest.approx(-0.0059)


def test_tendon_guide_receives_both_segments_and_cannot_push():
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    body = b.add_body(rigid(), linear_velocity=(1, 2, 0))
    start = b.add_site(body=None, position=(-1, 0.1, 0))
    guide = b.add_site(body=body, position=(0, 0.1, 0))
    end = b.add_site(body=None, position=(0, 1.1, 0))
    cable = ac.Tendon([start, guide, end], zero_length=2.25)
    h = b.add_actuator(model=ac.IdealMotor(), transmission=cable)
    m = b.finalize()
    a, out, c = m.state(), m.state(), m.control()
    c.set_actuator(h, effort=3)
    with sim.RigidHostSolver(m) as solver:
        advance(solver, a, out, c, m)
        sample = out.actuator(h)
        np.testing.assert_allclose([sample.position, sample.velocity, sample.line.length], [0.25, 1, 2])
        np.testing.assert_allclose(sample.line.forces, [[3, 0, 0], [-3, 3, 0], [0, -3, 0]])
        assert np.dot(a.joint_qd[:3], sample.line.forces[1]) == pytest.approx(sample.effort * sample.velocity)
        np.testing.assert_allclose(out.joint_qd[:3], [0.9985, 2.0015, 0])
        c.set_actuator(h, effort=-10)
        advance(solver, out, a, c, m)
        assert a.actuator(h).requested_effort == -10 and a.actuator(h).effort == 0
        np.testing.assert_allclose(a.actuator(h).line.forces, 0)
        np.testing.assert_allclose(a.joint_qd, out.joint_qd)


def test_site_geometry_placed_arm_dead_center_and_reversal():
    b, arm = arm_builder(base_position=(2, -1, 3), base_orientation=(0, 0, 1, 0))
    b.set_initial_state(arm, q=(pi / 2, 0), qd=(0.2, 0))
    line = boom_line(b, arm)
    h = b.add_actuator(model=ac.IdealMotor(), transmission=line)
    m = b.finalize()
    c = m.control()
    c.set_actuator(h, effort=5)
    packet, (sample,) = m.actuation.evaluate(m.state(), c.freeze(), 0.001)
    np.testing.assert_allclose(sample.line.points, [(1.75, -0.2, 3.125), (1.75, -0.9, 3.125)])
    assert sample.line.length == pytest.approx(0.7)
    assert sample.effort == 5
    np.testing.assert_allclose(packet.site_effort, 0, atol=1e-14)
    b.set_initial_state(arm, q=(1.8, 0), qd=(0.2, 0))
    m = b.finalize()
    c = m.control()
    c.set_actuator(h, effort=5)
    packet, (sample,) = m.actuation.evaluate(m.state(), c.freeze(), 0.001)
    assert packet.site_effort[0] == pytest.approx(-0.19600404)
    assert sample.velocity * sample.effort == pytest.approx(packet.site_effort[0] * 0.2)


def test_editing_projected_site_load_preserves_actuator_observations():
    m, yaw, lift = build_arm()
    a, out, u = m.state(), m.state(), m.control()
    u.set_actuator(lift, effort=5)
    with sim.solvers.SolverArticulation(m) as solver:
        lift.step(a, out, u, dt=0.001)
        i = m.joint_dof(yaw)
        assert u.site_f[i] == pytest.approx(1.2)
        u.site_f[i] = 0
        assert solver.step(a, out, u, dt=0.001).status is sim.StepStatus.ACCEPTED
        assert out.joint_qd[i] == pytest.approx(0)
        np.testing.assert_allclose(out.actuator(lift).line.force_end, [4, 3, 0])


def test_site_load_sums_outside_the_drive_cap_and_endpoint_order_is_invariant():
    b, arm = arm_builder()
    line = boom_line(b, arm)
    first = b.add_actuator(model=ac.IdealMotor(), transmission=line)
    second = b.add_actuator(model=ac.IdealMotor(), transmission=ac.PointToPoint(line.end, line.start))
    m = b.finalize()
    c = m.control()
    c.set_actuator(first, effort=5)
    c.set_actuator(second, effort=5)
    c.set_joint_targets(arm, effort_limit=(0.0, 0.0))
    a, out = m.state(), m.state()
    with sim.solvers.SolverArticulation(m) as solver:
        advance(solver, a, out, c, m)
    assert out.joint_qd[0] == pytest.approx(2 * 0.00443930636)
    np.testing.assert_allclose(out.actuator(first).line.force_start, out.actuator(second).line.force_end)


def test_invalid_mechanisms_and_owners():
    b, arm = arm_builder()
    line = boom_line(b, arm)
    other = sim.ModelBuilder().add_site(body=None)
    yaw = b.lookup(arm, "joint", "yaw")
    with pytest.raises(ValueError, match="builder"):
        b.add_actuator(model=ac.IdealMotor(), transmission=ac.PointToPoint(other, line.end))
    with pytest.raises(ValueError, match="omit joint"):
        b.add_actuator(joint=yaw, model=ac.IdealMotor(), transmission=line)
    with pytest.raises(ValueError, match="same site"):
        ac.PointToPoint(line.start, line.start)
    with pytest.raises(ValueError, match="unit"):
        b.add_site(body=None, rotation_xyzw=(0, 0, 0, 2))
    with pytest.raises(ValueError, match="duplicate site"):
        b.add_site(body=None, name="boom_pin")
    with pytest.raises(ValueError, match="lead"):
        ac.Screw(lead=0)
    with pytest.raises(ValueError, match="positive"):
        ac.RackPinion(pitch_radius=-1)
    with pytest.raises(ValueError, match="crank"):
        ac.SliderCrank(crank=1, rod=0.5)
    b.add_actuator(model=ac.DCMotor(0.2, 2, 24), transmission=line)
    with pytest.raises(ValueError, match="TranslationalPort"):
        b.finalize()


def test_folded_urdf_sites_placed_once_and_mapped_to_physical_owners():
    b = sim.ModelBuilder()
    path = Path(__file__).resolve().parents[1] / "reference_newton" / "robot" / "fixed_tool_probe.urdf"
    arm = b.add_urdf(path, base_position=(0.5, -0.6, 0.25), base_orientation=(0, 0, 1, 0))
    pedestal, tip, collet = (b.lookup(arm, "link", key) for key in ("pedestal", "probe", "collet"))
    anchor = b.add_site(body=pedestal)
    end = b.add_site(body=tip)
    h = b.add_actuator(model=ac.IdealMotor(), transmission=ac.PointToPoint(anchor, end))
    m = b.finalize()
    a, out, c = m.state(), m.state(), m.control()
    c.set_actuator(h, effort=0.1)
    with sim.solvers.SolverArticulation(m) as solver:
        advance(solver, a, out, c, m)
    frame = out.snapshot()
    for site, link in ((anchor, pedestal), (end, tip)):
        p, r = sim.site_pose(m, frame, site)
        expected_p, expected_r = sim.link_pose(m, frame, link)
        np.testing.assert_allclose(p, expected_p, atol=1e-12)
        assert abs(np.dot(r, expected_r)) == pytest.approx(1)
    same = b.add_site(body=collet)
    b.add_actuator(model=ac.IdealMotor(), transmission=ac.PointToPoint(same, end))
    with pytest.raises(ValueError, match="distinct physical owners"):
        b.finalize()


def test_explicit_site_retry_does_not_accumulate_load(monkeypatch):
    from phymeo.sim._publication import KnownRejection

    m, _, h = build_arm()
    a, out, c = m.state(), m.state(), m.control()
    c.set_actuator(h, effort=5)
    with sim.solvers.SolverArticulation(m) as solver:
        h.step(a, out, c, dt=0.001)
        expected = out.actuation

        def reject(packet, dt):
            np.testing.assert_allclose(packet.site_effort, [1.2, 0.0])
            raise KnownRejection("retry")

        with monkeypatch.context() as mock:
            mock.setattr(solver._backend, "advance", reject)
            receipt = solver.step(a, out, c, dt=0.001)
        assert receipt.status is sim.StepStatus.REJECTED
        assert a.actuator(h).line is None and out.actuator(h).line is None
        h.step(a, out, c, dt=0.001)
        assert out.actuation == expected
        assert solver.step(a, out, c, dt=0.001).status is sim.StepStatus.ACCEPTED
        assert out.joint_qd[0] == pytest.approx(0.00443930636)


def test_staged_body_and_world_site():
    b = sim.ModelBuilder(gravity=(0, 0, 0))
    body = b.add_body(name="payload", base_position=(1, 0, 0),
                      mass_properties=sim.ExplicitMass(2, inertia_com=np.eye(3)))
    end = b.add_site(body=body)
    start = b.add_site(body=None)
    b.add_shape(body, sim.Box((0.1, 0.1, 0.1)), name="solid")
    h = b.add_actuator(model=ac.IdealMotor(), transmission=ac.PointToPoint(start, end))
    m = b.finalize()
    a, out, c = m.state(), m.state(), m.control()
    c.set_actuator(h, effort=10)
    with sim.RigidHostSolver(m) as solver:
        advance(solver, a, out, c, m)
    np.testing.assert_allclose(out.joint_qd, [0.005, 0, 0, 0, 0, 0])
    assert out.actuator(h).line.force_start == (-10, 0, 0)
    with pytest.raises(ValueError, match="confirmed"):
        sim.site_pose(m, m.state().snapshot(), end)


def test_screw_position_target_and_custom_extension():
    b, arm = arm_builder()
    h = b.add_actuator(joint=b.lookup(arm, "joint", "slide"), controller=ac.PD(1),
                       transmission=ac.Screw(lead=0.01))
    m = b.finalize()
    c = m.control()
    c.set_position(h, 0.005, velocity=0.01)
    cmd, = c.freeze().actuator_commands
    assert (cmd.q, cmd.qd) == pytest.approx((pi, 2 * pi))
    assert ac.transmissions.Custom is ac.Transmission


def test_reject_cross_world_coincidence_and_same_body():
    b = sim.ModelBuilder(world_keys=(1, 9))
    with pytest.raises(ValueError, match="cross worlds"):
        ac.PointToPoint(b.add_site(body=None, world=1), b.add_site(body=None, world=9))
    for fixed, reason in [(True, "degenerate segment"), (False, "distinct physical owners")]:
        b = sim.ModelBuilder()
        body = b.add_body(rigid())
        first = b.add_site(body=body)
        second = b.add_site(body=None if fixed else body, position=(0., 0. if fixed else 1., 0.))
        b.add_actuator(model=ac.IdealMotor(), transmission=ac.PointToPoint(first, second))
        with pytest.raises(ValueError, match=reason):
            b.finalize()


@pytest.mark.parametrize("name,t", [
    ("yaw", ac.Screw(lead=0.01)),
    ("slide", ac.SliderCrank(crank=0.1, rod=0.2)),
])
def test_joint_port_mismatch(name, t):
    b, arm = arm_builder()
    b.add_actuator(joint=b.lookup(arm, "joint", name), model=ac.IdealMotor(), transmission=t)
    with pytest.raises(ValueError, match="transmission requires"):
        b.finalize()
