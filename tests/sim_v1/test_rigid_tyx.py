"""V20 preregistered gates before execution or implementation acceptance.

Use the exact PR05 model on both owners: m=1, r=.1, z=.101, vz=-1,
gravity=(0,0,-10), one fixed +Z plane, friction=restitution=0.
Compare requested dt=1/128 and .01, with HOST physics at float(FP32(dt)).
One-step position atol=2e-7, velocity/impulse atol=3e-6, force atol=3e-4,
rtol=3e-5. One hundred support steps keep these gates; accumulated free-flight
position has atol=2e-5. Identity, publication and rejection semantics are exact.
Public arrays/time carry FP64; device dynamics and force denominator use FP32
effective dt. The publication clock and packet binding retain requested dt.
"""

from dataclasses import replace

import numpy as np
import pytest

from phymeo.sim import ModelBuilder, _rigid_runtime
from phymeo.sim._rigid import Box, ContactMaterial, Plane, RigidBody, Shape, ShapeMass, Sphere
from phymeo.sim._rigid_runtime import RigidHostSolver
from phymeo.sim._rigid_tyx import RigidTyxSolver

Q_ATOL = 2e-7
V_ATOL = 3e-6
IMPULSE_ATOL = 3e-6
FORCE_ATOL = 3e-4
RTOL = 3e-5
FREE_Q_ATOL = 2e-5


@pytest.fixture(scope="module")
def rigid_tyx_cache(tmp_path_factory):
    return tmp_path_factory.mktemp("rigid-tyx-shared-cache")


def _model(*, mode="internal", excluded=False, count=1, gravity=(0, 0, -10), spin=0, box=False):
    """Same declaration and physical values as the PR05 test_rigid_contacts fixture."""
    builder = ModelBuilder(world_key=17, gravity=gravity)
    bodies = []
    for index in range(count):
        geometry = Box((.2, .2, .2)) if box else Sphere(.1)
        body = builder.add_body(
            RigidBody((Shape("ball", geometry),), ShapeMass(3 / (4 * np.pi * .1**3))),
            name=f"ball{index}", base_position=(index, 0, .101),
            linear_velocity=(0, 0, -1), angular_velocity=(0, 0, spin),
        )
        bodies.append(body)
    ground = builder.add_body(RigidBody((Shape("ground", Plane(), mass=False),), fixed=True),
                              name="ground")
    for index, body in enumerate(bodies):
        selected = mode[index] if isinstance(mode, tuple) else mode
        builder.add_pair(builder.lookup(body, "collider", "ball"),
                         builder.lookup(ground, "collider", "ground"), mode=selected,
                         excluded=excluded, material=ContactMaterial())
    return builder.finalize()


def _owner(model, tyx_mode, cache, capacity=4):
    return RigidTyxSolver(model, mode=tyx_mode, cache_root=cache, contact_capacity=capacity)


@pytest.mark.tyx
@pytest.mark.parametrize("dt", [1 / 128, .01])
@pytest.mark.parametrize("contact_mode", ["internal", "external"])
def test_exact_pr05_model_matches_host_physics_and_independent_normal_impulse(
    tyx_mode, rigid_tyx_cache, dt, contact_mode, monkeypatch,
):
    model = _model(mode=contact_mode)
    effective = float(np.float32(dt))
    with RigidHostSolver(model) as host, _owner(model, tyx_mode, rigid_tyx_cache) as device:
        a, b, c = model.state(), model.state(), model.control()
        ha, hb = model.state(), model.state()
        hp = host.detect_contacts(ha, c, effective) if contact_mode == "external" else None
        hr = host.step(ha, hb, c, effective, contacts=hp)

        def forbidden(*args, **kwargs):
            pytest.fail("TYX owner called the HOST integration/impulse solver")

        with monkeypatch.context() as no_host_response:
            no_host_response.setattr(_rigid_runtime.RigidSemiImplicitSolver, "step", forbidden)
            no_host_response.setattr(_rigid_runtime, "solve_contact_impulses", forbidden)
            packet = device.detect_contacts(a, c, dt) if contact_mode == "external" else None
            receipt = device.step(a, b, c, dt, contacts=packet)
        assert hr.accepted == receipt.accepted == (True,)
        np.testing.assert_allclose(b.joint_q, hb.joint_q, rtol=RTOL, atol=Q_ATOL)
        np.testing.assert_allclose(b.joint_qd, hb.joint_qd, rtol=RTOL, atol=V_ATOL)
        np.testing.assert_allclose(b.contact_effort, hb.contact_effort, rtol=RTOL, atol=FORCE_ATOL)
        expected_impulse = 1 + 10 * effective
        row = receipt.diagnostics["rigid_contacts"][0]
        np.testing.assert_allclose(row["impulse_on_sphere"], [0, 0, expected_impulse],
                                   rtol=RTOL, atol=IMPULSE_ATOL)
        np.testing.assert_allclose(b.contact_effort, [0, 0, expected_impulse / effective, 0, 0, 0],
                                   rtol=RTOL, atol=FORCE_ATOL)
        np.testing.assert_array_equal(np.array(row["force_on_first"]) + row["force_on_second"], 0)
        assert b.joint_q[2] >= .1 and b.joint_q.dtype == b.joint_qd.dtype == np.float64
        for values in (b.joint_q[:3], b.joint_qd, b.contact_effort):
            np.testing.assert_array_equal(values, values.astype(np.float32).astype(np.float64))
        assert b.time == (dt,) and hb.time == (effective,)
        assert receipt.advanced_dt == (dt,)
        assert receipt.diagnostics["effective_dt_s"] == effective
        assert receipt.diagnostics["requested_dt_s"] == dt
        assert receipt.diagnostics["broad_phase"] == tyx_mode
        assert "host" in receipt.diagnostics["narrow_phase"]
        assert receipt.diagnostics["query_calls"] == 1
        assert receipt.diagnostics["response_stats"]["completed_launches"] == 1
        assert row["response_owner"] == "TYX respond_com_spheres"
        assert receipt.diagnostics["collision_stats"][0]["completed_launches"] > 0
        np.testing.assert_array_equal(device.observe().joint_q, b.joint_q)


@pytest.mark.tyx
def test_hundred_support_steps_preserve_zero_velocity_and_report_the_two_clocks(tyx_mode, rigid_tyx_cache):
    model = _model()
    dt = .01
    effective = float(np.float32(dt))
    with RigidHostSolver(model) as host, _owner(model, tyx_mode, rigid_tyx_cache) as device:
        a, b, ha, hb, c = model.state(), model.state(), model.state(), model.state(), model.control()
        requested_time = 0.0
        for tick in range(1, 101):
            assert host.step(ha, hb, c, effective).accepted == (True,)
            receipt = device.step(a, b, c, dt)
            assert receipt.accepted == (True,)
            np.testing.assert_allclose(b.joint_q, hb.joint_q, rtol=RTOL, atol=Q_ATOL)
            np.testing.assert_allclose(b.joint_qd, hb.joint_qd, rtol=RTOL, atol=V_ATOL)
            np.testing.assert_allclose(b.contact_effort, hb.contact_effort, rtol=RTOL, atol=FORCE_ATOL)
            requested_time += dt
            assert b.time == (requested_time,) and b.stamps[0].tick == tick
            a, b, ha, hb = b, a, hb, ha


@pytest.mark.tyx
@pytest.mark.parametrize("mode,excluded", [("none", False), ("internal", True)])
def test_none_and_excluded_pairs_use_device_free_prediction_only(tyx_mode, rigid_tyx_cache, mode, excluded):
    model = _model(mode=mode, excluded=excluded)
    dt = .01
    effective = float(np.float32(dt))
    with _owner(model, tyx_mode, rigid_tyx_cache) as device:
        a, b, c = model.state(), model.state(), model.control()
        for tick in range(1, 101):
            assert device.step(a, b, c, dt).accepted == (True,)
            expected_v = -1 - tick * effective * 10
            expected_z = .101 - tick * effective - 5 * tick * (tick + 1) * effective**2
            np.testing.assert_allclose(b.joint_q[2], expected_z, rtol=RTOL, atol=FREE_Q_ATOL)
            np.testing.assert_allclose(b.joint_qd[2], expected_v, rtol=RTOL, atol=V_ATOL)
            np.testing.assert_array_equal(b.contact_effort, np.zeros(6))
            a, b = b, a
        assert device.diagnostics["query_calls"] == device.diagnostics["response_calls"] == 0
        assert device.diagnostics["prediction_calls"] == 100
        assert device.diagnostics["response_stats"]["launches"] == 0


@pytest.mark.tyx
def test_external_packet_world_epoch_consumption_and_old_commit_follow_pr05(tyx_mode, rigid_tyx_cache, monkeypatch):
    model = _model(mode="external")
    with _owner(model, tyx_mode, rigid_tyx_cache) as device, _owner(model, tyx_mode, rigid_tyx_cache) as other:
        a, b, c = model.state(), model.state(), model.control()
        packet = device.detect_contacts(a, c, .01)
        foreign = other.detect_contacts(model.state(), c, .01)
        before = device.observe()
        for invalid in (foreign, replace(packet, world_key=18), replace(packet, epoch=1),
                        replace(packet, contacts=packet.contacts * 2)):
            receipt = device.step(a, b, c, .01, contacts=invalid)
            assert receipt.accepted == (False,) and receipt.reset_required == (False,)
            np.testing.assert_array_equal(device.observe().joint_q, before.joint_q)
            assert device.diagnostics["response_calls"] == 0
        assert device.step(a, b, c, .02, contacts=packet).accepted == (False,)
        object.__setattr__(packet, "world_key", 18)
        assert device.step(a, b, c, .01, contacts=packet).accepted == (False,)
        object.__setattr__(packet, "world_key", 17)

        def no_redetection(*args, **kwargs):
            pytest.fail("external response redetected an already-issued contact")

        with monkeypatch.context() as scope:
            scope.setattr(_rigid_runtime, "detect", no_redetection)
            assert device.step(a, b, c, .01, contacts=packet).accepted == (True,)
        assert device.diagnostics["query_calls"] == 1
        assert device.diagnostics["response_calls"] == 1
        consumed = device.step(b, a, c, .01, contacts=packet)
        assert consumed.accepted == (False,) and consumed.diagnostics["rigid_contacts"] == ()
        with pytest.raises(ValueError, match="current authorized"):
            device.detect_contacts(a, c, .01)
        reset = device.reset()
        assert reset.stamps[0].generation == 1
        assert device.step(reset, model.state(), c, .01, contacts=packet).accepted == (False,)


@pytest.mark.tyx
@pytest.mark.parametrize("external", [False, True])
def test_zero_capacity_preserves_confirmation_before_any_response(tyx_mode, rigid_tyx_cache, external):
    model = _model(mode="external" if external else "internal")
    with _owner(model, tyx_mode, rigid_tyx_cache, capacity=0) as device:
        a, b, c = model.state(), model.state(), model.control()
        if external:
            with pytest.raises(ValueError, match="capacity"):
                device.detect_contacts(a, c, .01)
        else:
            receipt = device.step(a, b, c, .01)
            assert receipt.accepted == (False,) and receipt.reset_required == (False,)
        np.testing.assert_array_equal(device.observe().joint_q, model.initial_q)
        np.testing.assert_array_equal(b.joint_q, model.initial_q)
        assert device.diagnostics["response_stats"]["launches"] == 0


@pytest.mark.tyx
def test_combined_internal_external_capacity_is_checked_before_any_impulse(tyx_mode, rigid_tyx_cache):
    model = _model(mode=("internal", "external"), count=2)
    with _owner(model, tyx_mode, rigid_tyx_cache, capacity=1) as device:
        a, b, c = model.state(), model.state(), model.control()
        packet = device.detect_contacts(a, c, .01)
        assert len(packet.contacts) == 1
        receipt = device.step(a, b, c, .01, contacts=packet)
        assert receipt.accepted == (False,) and receipt.reset_required == (False,)
        assert device.diagnostics["response_stats"]["launches"] == 0
        np.testing.assert_array_equal(device.observe().joint_q, model.initial_q)


def test_unsupported_spin_shape_and_mode_fail_before_optional_runtime_allocation(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("unsupported rigid model allocated a device collision workspace")

    monkeypatch.setattr(RigidTyxSolver, "_make_workspace", forbidden)
    for model in (_model(spin=1), _model(box=True)):
        with pytest.raises(ValueError, match="E_RIGID_TYX_SPIN|E_RIGID_TYX_ASSET"):
            RigidTyxSolver(model, mode="interpret")
    with pytest.raises(ValueError, match="MODE"):
        RigidTyxSolver(_model(), mode="host")


@pytest.mark.tyx
def test_device_failure_cannot_publish_candidate_or_contact_evidence(tyx_mode, rigid_tyx_cache, monkeypatch):
    model = _model()
    with _owner(model, tyx_mode, rigid_tyx_cache) as device:
        def failure(*args, **kwargs):
            raise RuntimeError("injected device submission failure")

        monkeypatch.setattr(device._response, "call", failure)
        a, b = model.state(), model.state()
        receipt = device.step(a, b, model.control(), .01)
        assert not receipt.acceptance_known and receipt.reset_required == (True,)
        assert not receipt.diagnostics["contact_publication_accepted"]
        assert receipt.diagnostics["rigid_contacts"] == ()
        np.testing.assert_array_equal(b.joint_q, model.initial_q)
        np.testing.assert_array_equal(device.observe().joint_q, model.initial_q)
