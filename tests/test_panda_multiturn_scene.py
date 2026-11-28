"""Physical joint coupling, reset mapping and solved pad observation on the dual-Panda scene."""
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def multi(monkeypatch):
    pytest.importorskip("mujoco")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import _panda_multiturn_scene
    return _panda_multiturn_scene


@pytest.fixture
def open_fixture(multi):
    from _panda_assembly_scene import _quaternion
    from _panda_grasp_insert_scene import build_scene

    original = build_scene()
    m = multi.mj.MjModel.from_xml_string(original.xml)
    d = multi.mj.MjData(m)
    d.qpos[:] = original.initial_qpos
    multi.mj.mj_kinematics(m,d)
    entry = d.site("assembly_entry")
    axis = entry.xmat.reshape(3,3)
    # A constructed geometry check with the gripper open. Physical training
    # entry points must instead come through the measured-source importer.
    d.qpos[16:19] = entry.xpos - .019*axis[:,2]
    d.qpos[19:23] = _quaternion(axis)
    return multi._from_measured_input(original.xml,m,d.qpos.copy(),d.qvel.copy(),
                                      d.qpos[:16].copy(), dict(test_source="open jaws"))


def test_pitch_direction_and_passivity(multi):
    two_turns = 4*np.pi
    twist, axial = multi.passive_thread_forces(two_turns, .003, 2., 2.*multi.LEAD_M_PER_RAD)
    assert abs(axial) < 1e-12 and abs(twist) < 1e-15
    theta, z, omega, dz = .7, -.0001, -2., .008
    e, edot = z-multi.LEAD_M_PER_RAD*theta, dz-multi.LEAD_M_PER_RAD*omega
    twist, axial = multi.passive_thread_forces(theta,z,omega,dz)
    power = twist*omega+axial*dz
    assert power+multi.STIFFNESS_N_PER_M*e*edot == pytest.approx(-multi.DAMPING_NS_PER_M*edot**2)


def test_no_workpiece_motor_or_hand_link_and_two_unwrapped_turns(multi, open_fixture):
    env = multi.NativeMultiTurn(open_fixture)
    m, d = env.model, env.data
    assert (m.nq,m.nv,m.nu,m.neq,m.npair) == (18,18,16,0,0)
    sleeve, screw = m.body("screw_axial_sleeve"), m.body("assembly_part")
    assert sleeve.parentid[0] == m.body("left_board_fixture").id
    assert screw.parentid[0] == sleeve.id
    for b in (sleeve,screw):
        assert b.jntnum[0] == 1 and b.mass[0] > 0 and (b.inertia > 0).all()
    assert set(env.va).isdisjoint({env.angle_v,env.slide_v})
    assert np.unique(env.qa).size == 16
    assert not np.array_equal(env.qa,np.arange(16))
    # Set an independent scratch state for kinematics only. A rotated hinge
    # changes the screw pose without changing the right hand or the board.
    scratch = multi.mj.MjData(m)
    scratch.qpos[:] = d.qpos
    scratch.qpos[env.angle_q] += 4*np.pi+.3
    scratch.qpos[env.slide_q] += (4*np.pi+.3)*multi.LEAD_M_PER_RAD
    multi.mj.mj_kinematics(m,scratch)
    np.testing.assert_allclose(scratch.site_xpos[env.hand],d.site_xpos[env.hand],atol=1e-12)
    board_z = d.site_xmat[env.board].reshape(3,3)[:,2]
    np.testing.assert_allclose(scratch.site_xpos[env.part]-d.site_xpos[env.part],
                               board_z*scratch.qpos[env.slide_q],atol=1e-12)


def test_motor_hold_uses_each_physical_input_and_only_observes_last(multi, open_fixture):
    env = multi.NativeMultiTurn(open_fixture)
    target = env.motor_target.copy()
    repeated = [env.step(target,opposing_torque_nm=.01) for _ in range(4)]
    env.reset()
    row = env.advance(target,4,opposing_torque_nm=.01)
    for name in ("qpos","qvel","ctrl","next_qpos","next_qvel","pad_normal_n","pad_torque_nm","pad_slip_m_s"):
        np.testing.assert_array_equal(row[name],repeated[-1][name])
    assert row["time_s"] == pytest.approx(.006)
    assert row["next_time_s"] == pytest.approx(.008)
    assert row["screw_speed_rad_s"]*row["opposing_torque_applied_nm"] <= 0.
    for name in ("pad_normal_n","pad_torque_nm","pad_slip_m_s"):
        np.testing.assert_array_equal(row[name],np.zeros(2))
    with pytest.raises(ValueError,match="in-range"):
        env.step(np.full(16, 100.))
    with pytest.raises(ValueError,match="opposing"):
        env.step(target,opposing_torque_nm=-1.)
    with pytest.raises(ValueError,match="outside"):
        env.reset(wrist_offset_rad=10.)


def test_measured_grip_after_screw_conversion(multi):
    folder = Path(__file__).resolve().parents[1] / "artifacts/s4000-panda-grasp-insert-20261126"
    scene, trace = folder/"cpu03-scene.xml", folder/"cpu03-closed.npz"
    if not scene.is_file():
        scene = folder/"scene.xml"
    summary = folder/"cpu03-summary.json"
    if not all(p.is_file() for p in (scene,trace,summary)):
        pytest.skip("requires the hash-bound CPU03 native trajectory")
    converted = multi.build_multiturn_scene(scene,trace,summary,training_source=False)
    env = multi.NativeMultiTurn(converted)
    row = env.step(env.motor_target)
    weight = sum(env.model.body(n).mass[0] for n in ("assembly_part","screw_axial_sleeve")) * 9.81
    assert np.min(row["pad_normal_n"]) >= .02*weight
    assert (row["pad_contact_count"] > 0).all()
    assert row["angle_rad"] == row["slide_m"] == 0.
    np.testing.assert_allclose(row["motor_q16"],np.asarray(converted.initial_qpos)[env.qa],rtol=0,atol=0)
