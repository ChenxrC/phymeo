"""Public declarations reach the existing single-transaction multi-robot owner."""

from dataclasses import replace
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from phymeo import sim
from phymeo.constraints.robot_contact import RobotContactMaterial
from phymeo.core.robot import RobotState
from phymeo.runtime.contact_scene import ContactSceneBuilder
from phymeo.runtime.robot_scene import RobotCommand
from phymeo.sim._coupled_robot import CoupledRobotSolver
from phymeo.sim._coupled_specs import CoupledPair, validate_coupled_pairs

SOURCE = Path(__file__).parents[1] / "reference_newton" / "robot" / "multiobject_pusher.urdf"
LAW = RobotContactMaterial(2000., 0., 0.)


def scene():
    builder = sim.ModelBuilder(world_key=17, gravity=(0, 0, 0))
    arms = [builder.add_urdf(SOURCE, name=name, base_position=(x, 0, 0))
            for name, x in (("left", -.124), ("right", .124))]
    for arm in arms:
        builder.set_drive(arm, kp=0., kd=0., effort_limit=20.)
    box = builder.add_body(sim.RigidBody((sim.Shape("box", sim.Box((.125, .125, .125))),),
                                        sim.ShapeMass(512.)),
                           name="box", base_position=(0, 0, .25))
    builder.add_coupled_pair(*arms, excluded=True)
    for arm in arms:
        builder.add_coupled_pair(arm, box, material=LAW)
    return builder.finalize(), arms, box


def direct(model, arms, box):
    b = ContactSceneBuilder(gravity=(0, 0, 0))
    for arm in arms:
        row = next(r for r in model.instances if r.handle is arm)
        # Independent legacy loader placement uses the actual source, not the wrapper.
        from phymeo.builders.urdf import load_urdf
        from phymeo.dynamics.rotation import quaternion_matrix
        asset = load_urdf(SOURCE, gravity=(0, 0, 0))
        position = asset.model.joint_position.copy()
        position[asset.model.parents == -1] += row.base_position
        asset = replace(asset, model=replace(asset.model, joint_position=position))
        assert np.array_equal(quaternion_matrix(row.base_orientation[None])[0], np.eye(3))
        b.add_urdf(arm.index, SOURCE, world=17, loader=lambda *a, value=asset, **k: value,
                   robot_state=RobotState(row.q, row.qd), kp=[0.], kd=[0.], effort_limit=[20.])
    b.add_box(box.index, (.0625, .0625, .0625), mass=1., position=(0, 0, .25), world=17)
    for a, c in combinations([*arms, box], 2):
        b.pair(a.index, c.index, None if {a, c} == set(arms) else LAW, world=17)
    return b.build(backend="host")


def test_two_real_arms_and_box_match_old_common_owner_each_step():
    model, arms, box = scene()
    with CoupledRobotSolver(model) as new, direct(model, arms, box) as old:
        a, out, control = model.state(), model.state(), model.control()
        for tick in range(5):
            expected = old.step(.001, actions={h.index: RobotCommand([0.], feedforward=[0.]) for h in arms})
            receipt = new.step(a, out, control, .001)
            assert receipt.accepted == (True,), receipt.reason
            assert out.stamps[0].tick == tick + 1
            for arm in arms:
                row = expected.robots[17, arm.index]
                np.testing.assert_array_equal(out.joint_q[model.q_slice(arm)], row.q)
                np.testing.assert_array_equal(out.joint_qd[model.v_slice(arm)], row.v)
                np.testing.assert_array_equal(out.contact_effort[model.v_slice(arm)], row.contact_effort)
            slot = old.rigid_rows[17, box.index]
            np.testing.assert_array_equal(out.joint_q[model.q_slice(box)][:3], expected.rigid.position[slot])
            np.testing.assert_array_equal(out.joint_qd[model.v_slice(box)][:3], expected.rigid.velocity[slot])
            observed = new.observe()
            assert observed.frame.stamps == out.stamps
            assert observed.native.step_number == tick + 1
            assert observed.native.time_s == out.time[0]
            assert len(observed.native.loads.contacts) == 2
            a, out = out, a


def test_pair_checks_preserve_declared_physical_law_and_complete_coverage():
    model, arms, box = scene()
    with pytest.raises(ValueError, match="duplicate"):
        validate_coupled_pairs(model.instances, (*model.coupled_pairs,
                                               CoupledPair(box, arms[0], material=LAW)))
    with pytest.raises(TypeError, match="RobotContactMaterial"):
        CoupledPair(arms[0], box, material=sim.ContactMaterial())
    with pytest.raises(ValueError, match="every|complete"):
        CoupledRobotSolver(replace(model, coupled_pairs=model.coupled_pairs[:-1]))


def test_rejection_and_unknown_keep_entire_last_confirmation(monkeypatch):
    model, _, _ = scene()
    with CoupledRobotSolver(model) as owner:
        a, out, control = model.state(), model.state(), model.control()
        assert owner.step(a, out, control, .001).accepted == (True,)
        before = owner.observe()
        original = owner._backend.step
        def reject(*args, **kwargs):
            raise ValueError("second participant rejected")
        monkeypatch.setattr(owner._backend, "step", reject)
        receipt = owner.step(out, a, control, .001)
        assert receipt.accepted == (False,) and receipt.reset_required == (False,)
        np.testing.assert_array_equal(owner.observe().frame.joint_q, before.frame.joint_q)
        def late(*args, **kwargs):
            original(*args, **kwargs)
            raise ValueError("failure after full native commit")
        monkeypatch.setattr(owner._backend, "step", late)
        receipt = owner.step(out, a, control, .001)
        assert receipt.status is sim.StepStatus.UNKNOWN
        assert receipt.reset_required == (True,)
        assert owner.observe().native.step_number == before.native.step_number
        current = owner.reset()
        assert current.stamps[0].generation == 1
        assert owner.observe().native.step_number == 0
        assert owner.step(current, model.state(), control, .001).accepted == (True,)


def test_installed_example_uses_self_contained_sources_and_real_recovery():
    from phymeo.sim.coupled_host import run_example

    result = run_example()
    assert result["qvd"] == [9, 8, 2]
    assert result["world_key"] == 17
    assert [row["tick"] for row in result["accepted"]] == [1, 2, 3, 4, 5]
    assert result["rejected_frame_unchanged"]
    assert result["reset_generation"] == 1 and result["recovered_tick"] == 1


def test_complete_observation_fingerprint_preserves_key_types_and_nested_fields():
    from phymeo.constraints.collision_shapes import CollisionKey
    from phymeo.sim._coupled_data import observation_fingerprint

    keys = [1, "1", (17, 1), "(17, 1)", CollisionKey(17, 1, 0), (17, 1, 0)]
    assert len({observation_fingerprint({key: [0.]}) for key in keys}) == len(keys)
    mixed = {key: np.array([float(i)]) for i, key in enumerate(keys)}
    assert observation_fingerprint(mixed) == observation_fingerprint(dict(reversed(tuple(mixed.items()))))
    assert observation_fingerprint([1, 2]) != observation_fingerprint((1, 2))
    model, arms, _ = scene()
    with CoupledRobotSolver(model) as owner:
        original = owner.observe().native
        digest = observation_fingerprint(original)
        changed = replace(original, robots={**original.robots, (17, arms[0].index): replace(
            original.robots[17, arms[0].index], entry_q=np.array([.001]))})
        assert observation_fingerprint(changed) != digest
        assert observation_fingerprint(replace(original, load_time_s=.1)) != digest
        changed = owner.observe().native
        changed.external.rigid.force[0, 0] += 1.
        assert observation_fingerprint(changed) != digest
        assert observation_fingerprint(owner.observe().native) == digest


def test_observe_owns_array_headers_and_buffers_in_every_robot_row():
    model, arms, _ = scene()
    with CoupledRobotSolver(model) as owner:
        first, second = owner.observe().native, owner.observe().native
        for field in ("q", "v", "full_q", "entry_q", "contact_effort", "link_wrenches_world"):
            a = getattr(first.robots[17, arms[0].index], field)
            b = getattr(second.robots[17, arms[0].index], field)
            assert a is not b and not np.shares_memory(a, b)
            a.shape = (a.size,)
            np.testing.assert_array_equal(getattr(owner.observe().native.robots[17, arms[0].index], field), b)
