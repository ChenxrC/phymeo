"""V20: public coupled declaration, original device geometry and one physical step."""

from dataclasses import replace

import numpy as np
import pytest

from phymeo import sim
from phymeo.backends import _resident_contact_bridge as bridge
from phymeo.builders.scene_compiler import compile_scene
from phymeo.constraints.robot_contact import RobotContactMaterial
from phymeo.sim._device_contacts import DeviceContacts, _lower
from phymeo.sim._publication import KnownRejection
from phymeo.training.resident_stepper import PhysicsStepFailure

H = 1 / 128
URDF = """<robot name="contact-slider"><link name="base"/><link name="mass">
<inertial><mass value="2"/><inertia ixx=".25" iyy=".25" izz=".25"
ixy="0" ixz="0" iyz="0"/></inertial>
<collision name="probe"><geometry><sphere radius=".125"/></geometry></collision>
</link><joint name="slide" type="prismatic"><parent link="base"/><child link="mass"/>
<origin xyz="0 0 .09375"/><axis xyz="0 0 1"/>
<limit lower="-2" upper="2" effort="100" velocity="20"/></joint></robot>"""


def public_contact_model(tmp_path, *, plane=False, dynamic=False, excluded=False):
    path = tmp_path / "contact.urdf"
    path.write_text(URDF, encoding="utf-8")
    builder = sim.ModelBuilder(world_key=17, gravity=(0, 0, 0))
    arm = builder.add_urdf(path, name="robot")
    geometry = sim.Plane() if plane else sim.Box((2, 2, .25))
    mass = sim.ExplicitMass(1, inertia_com=np.eye(3)) if dynamic else None
    support = builder.add_body(
        sim.RigidBody((sim.Shape("support", geometry),), mass=mass, fixed=not dynamic),
        name="support", base_position=(0, 0, -.125),
    )
    builder.add_coupled_pair(arm, support, excluded=excluded,
                             material=None if excluded else RobotContactMaterial(64, 0, 0))
    model = builder.finalize()
    control = model.control()
    control.set_joint_targets(arm, q=[0], feedforward=[1])
    return model, control


@pytest.mark.parametrize("option", ["plane", "dynamic", "excluded"])
def test_unsupported_physical_contract_does_not_relabel_model(tmp_path, option):
    model, _ = public_contact_model(tmp_path, **{option: True})
    with pytest.raises(ValueError):
        _lower(model)


def test_external_packet_channel_is_explicitly_unavailable():
    with pytest.raises(ValueError, match="external packet"):
        DeviceContacts(None, mode="cuda", contact_mode="external", joint_limits="metadata_only")


def test_same_public_geometry_and_material_are_lowered(tmp_path):
    model, _ = public_contact_model(tmp_path)
    solo, static = _lower(model)
    assert (solo.nq, solo.nv, solo.nd) == (model.nq, model.nv, model.nd) == (1, 1, 1)
    assert static.material == model.coupled_pairs[0].material
    np.testing.assert_array_equal(np.max(static.points_m, axis=0), [1, 1, 0])
    np.testing.assert_array_equal(np.min(static.points_m, axis=0), [-1, -1, -.25])


@pytest.mark.tyx
def test_public_model_device_patch_same_compliant_declaration(tmp_path, tyx_mode, monkeypatch):
    model, control = public_contact_model(tmp_path)
    with DeviceContacts(model, mode=tyx_mode, joint_limits="metadata_only",
                        cache_root=tmp_path / "device") as device:
        original = device._scene._batch.step_contacts
        calls = []

        def counted(plan, h, **kwargs):
            calls.append(h)
            return original(plan, h, **kwargs)

        monkeypatch.setattr(device._scene._batch, "step_contacts", counted)
        host = compile_scene(device.declaration, backend="host")
        q = v = 0.0
        try:
            for k in range(1, 4):
                # Independent law: F_contact=64*(1/32-q_entry), m=2,
                # one newton of actual motor feedforward, semi-implicit Euler.
                contact_force = 64 * (1 / 32 - q)
                v += H * (contact_force + 1) / 2
                q += H * v

                def no_host_geometry(*args, **kwargs):
                    pytest.fail("device_patch attempted HOST patch search")

                with monkeypatch.context() as scope:
                    scope.setattr(bridge, "contact_patch_sample", no_host_geometry)
                    observed = device.advance(control.freeze(), H)
                frame, receipt = observed.frame, observed.contact
                assert len(calls) == frame.tick == k
                assert frame.model_id == model.model_id and frame.time_s == k * H
                assert frame.q.dtype == np.float32
                assert receipt.entry_tick == k - 1 and receipt.exit_tick == k
                np.testing.assert_allclose(frame.q, [q], rtol=5e-5, atol=5e-6)
                np.testing.assert_allclose(frame.qd, [v], rtol=5e-5, atol=5e-6)
                np.testing.assert_allclose(receipt.contact_generalized, [contact_force], rtol=5e-5, atol=5e-6)
                assert receipt.diagnostics["device_patch"].query.ticks[0] == k - 1
                host.set_controls({17: device._spec.command(control.freeze())})
                assert host.step(H) == {17: True}
                reference = host.snapshot()[17]
                np.testing.assert_allclose(frame.q, reference.q, rtol=5e-5, atol=5e-6)
                np.testing.assert_allclose(frame.qd, reference.v, rtol=5e-5, atol=5e-6)
                native = reference.raw.robots[(17, device.declaration.worlds[0].robot_body)]
                np.testing.assert_allclose(receipt.contact_generalized, native.contact_effort,
                                           rtol=5e-5, atol=5e-6)
            assert device.stats()["compiled_scene"]["contacts"]["device_patch_queries"] == 3
            saved = device.observe()
            saved.contact.contact_generalized.shape = (1, 1)
            assert device.observe().contact.contact_generalized.shape == (1,)
            reset = device.reset()
            assert reset.frame.generation == 1 and reset.frame.tick == 0
            assert reset.contact is None
        finally:
            host.close()


@pytest.mark.tyx
def test_contact_site_capacity_rejects_without_frame_publication(tmp_path, tyx_mode):
    model, control = public_contact_model(tmp_path)
    with DeviceContacts(model, mode=tyx_mode, joint_limits="metadata_only", site_capacity=0,
                        cache_root=tmp_path / "capacity") as device:
        before = device.read_frame()
        with pytest.raises(KnownRejection):
            device.advance(control.freeze(), H)
        assert device.read_frame() == before and not device.needs_reset
        assert device.observe().contact is None
        assert device.stats()["compiled_scene"]["batch"]["accepted_world_steps"] == 0


@pytest.mark.tyx
@pytest.mark.parametrize("fault", ["receipt_tick", "query_epoch"])
def test_wrong_contact_frame_after_commit_requires_reset(tmp_path, tyx_mode, monkeypatch, fault):
    model, control = public_contact_model(tmp_path)
    with DeviceContacts(model, mode=tyx_mode, joint_limits="metadata_only",
                        cache_root=tmp_path / "fault") as device:
        before = device.read_frame()
        original = device._scene._batch.step_contacts

        def wrong_frame(plan, dt, **kwargs):
            accepted = original(plan, dt, **kwargs)
            receipt = plan.last_accepted[17]
            if fault == "receipt_tick":
                receipt = replace(receipt, entry_tick=receipt.entry_tick + 1)
            else:
                conversion = receipt.diagnostics["device_patch"]
                conversion = replace(conversion, query=replace(conversion.query,
                                                               state_epoch=conversion.query.state_epoch+1))
                receipt = replace(receipt, diagnostics={**receipt.diagnostics, "device_patch": conversion})
            plan._last_accepted = {17: receipt}
            return accepted

        monkeypatch.setattr(device._scene._batch, "step_contacts", wrong_frame)
        with pytest.raises(PhysicsStepFailure) as caught:
            device.advance(control.freeze(), H)
        assert caught.value.acceptance_known and dict(caught.value.accepted_worlds) == {17: True}
        assert device.needs_reset and device.read_frame() == before
        assert device.observe().contact is None
        with pytest.raises(RuntimeError, match="reset"):
            device.advance(control.freeze(), H)


@pytest.mark.tyx
def test_external_submission_is_not_silently_recomputed(tmp_path, tyx_mode, monkeypatch):
    model, control = public_contact_model(tmp_path)
    with DeviceContacts(model, mode=tyx_mode, joint_limits="metadata_only",
                        cache_root=tmp_path / "external") as device:
        def forbidden(*args, **kwargs):
            pytest.fail("external packet unexpectedly entered the internal contact step")

        monkeypatch.setattr(device._scene._batch, "step_contacts", forbidden)
        with pytest.raises(ValueError, match="external contact"):
            device.advance(control.freeze(), H, external_contacts=object())
        assert device.read_frame().tick == 0
