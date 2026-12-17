"""H09 preregistered physical gates; all execution is owned by the parent.

These are this fixture's gates, not universal HTML error budgets. H=1/1024 s.
CPU direct-source q/v gates: 1e-12 / 1e-11. TYX gates reuse the existing forest
continuous-trajectory budget: 1e-4 native Q / 1e-3 native V, never relaxed on data.
"""

from dataclasses import replace

import numpy as np
import pytest

from phymeo import sim
from phymeo.builders.mujoco_scene import MuJoCoWorldProfile
from phymeo.sim.interaction import (
    InteractionPoint,
    PointClosure,
    SolverInteractionModel,
    compile_interaction_model,
)

H = 1 / 1024
PROFILE = MuJoCoWorldProfile(H, (0.0, 0.0, 0.0), False, contact_dim=1)
DEVICE_MODES = ("interpret", pytest.param("cuda", marks=pytest.mark.cuda))


def _urdf(tmp_path, *, two=False, collision=False):
    # All inertias are COM inertias in kg m^2, all joints translate in metres.
    collision_xml = (
        '<collision name="tip"><geometry><sphere radius=".05"/></geometry></collision>'
        if collision
        else ""
    )
    child = (
        '<link name="tip"><inertial><mass value="1"/><inertia ixx=".1" iyy=".1" izz=".1" ixy="0" ixz="0" iyz="0"/></inertial>'
        + collision_xml
        + "</link>"
    )
    joints = '<joint name="slide" type="prismatic"><parent link="base"/><child link="tip"/><axis xyz="1 0 0"/><limit lower="-2" upper="2" effort="10" velocity="10"/></joint>'
    if two:
        child += '<link name="end"><inertial><mass value="1"/><inertia ixx=".1" iyy=".1" izz=".1" ixy="0" ixz="0" iyz="0"/></inertial></link>'
        joints += '<joint name="second" type="prismatic"><parent link="tip"/><child link="end"/><axis xyz="0 1 0"/><limit lower="-2" upper="2" effort="10" velocity="10"/></joint>'
    path = tmp_path / "physical.urdf"
    path.write_text(
        '<robot name="actual_urdf"><link name="base"><inertial><mass value="2"/><inertia ixx=".2" iyy=".2" izz=".2" ixy="0" ixz="0" iyz="0"/></inertial></link>'
        + child
        + joints
        + "</robot>"
    )
    return path


def _reaction(tmp_path):
    builder = sim.ModelBuilder(world_key=17, gravity=(0, 0, 0))
    handle = builder.add_floating_urdf(
        _urdf(tmp_path), name="free", initial_q=[0, 0, 0, 0, 0, 0, 1, 0]
    )
    builder.set_drive(handle, kp=0, kd=0, effort_limit=2)
    model = builder.finalize()
    control = model.control()
    control.set_joint_targets(handle, feedforward=[1.0])
    return model, handle, control


def _closure(tmp_path):
    builder = sim.ModelBuilder(world_key=17, gravity=(0, 0, 0))
    handle = builder.add_urdf(_urdf(tmp_path, two=True), name="closed")
    builder.set_drive(handle, kp=0, kd=0, effort_limit=2)
    anchor = builder.add_body(
        sim.RigidBody(
            (sim.Shape("marker", sim.Sphere(0.01), collision=False, visual=True, mass=False),),
            fixed=True,
        ),
        name="anchor",
    )
    model = builder.finalize()
    closure = PointClosure(InteractionPoint(handle, "end"), InteractionPoint(anchor, "body"))
    control = model.control()
    control.set_joint_targets(handle, feedforward=[1, 0])
    return model, control, (closure,)


def _contact(tmp_path, *, separated=False):
    builder = sim.ModelBuilder(world_key=17, gravity=(0, 0, 0))
    path = _urdf(tmp_path, collision=True)
    gap = 0.4 if separated else 0.149  # .001 m penetration in each sphere-box pair.
    left = builder.add_urdf(path, name="left", base_position=(-gap, 0.02, 0))
    right = builder.add_urdf(path, name="right", base_position=(gap, -0.015, 0))
    for handle in (left, right):
        builder.set_drive(handle, kp=0, kd=0, effort_limit=2)
    box = builder.add_body(
        sim.RigidBody(
            (sim.Shape("box", sim.Box((0.2, 0.2, 0.2))),),
            mass=sim.ShapeMass(density=125),  # 1 kg, uniform box inertia.
        ),
        name="payload",
    )
    model = builder.finalize()
    control = model.control()
    control.set_joint_targets(left, feedforward=[0.5])
    control.set_joint_targets(right, feedforward=[-0.25])
    return model, control, left, right, box


def _oracle(binding):
    import mujoco as mj

    model = binding.compilation.fresh_native_model()
    data = mj.MjData(model)
    data.qpos[:] = binding.initial.q
    data.qvel[:] = binding.initial.v
    mj.mj_forward(model, data)
    return mj, model, data


def _run_oracle(solver, control, steps, *, qtol=1e-12, vtol=1e-11):
    mj, model, data = _oracle(solver.binding)
    ctrl = solver.binding.control(control).ctrl
    frames = []
    for tick in range(1, steps + 1):
        data.ctrl[:] = ctrl
        mj.mj_step(model, data)
        receipt = solver.advance(control)
        assert receipt.accepted == (True,), receipt.reason
        frame = solver.observe()
        assert frame.stamp.tick == tick and frame.stamp.world_key == 17
        np.testing.assert_allclose(frame.qpos, data.qpos, rtol=0, atol=qtol)
        np.testing.assert_allclose(frame.qvel, data.qvel, rtol=0, atol=vtol)
        frames.append(frame)
    return mj, model, frames


def test_floating_reaction_internal_force_has_no_net_com_impulse(tmp_path):
    pytest.importorskip("mujoco")
    model, handle, control = _reaction(tmp_path)
    (tmp_path / "physical.urdf").unlink()  # Frozen source must not be reopened.
    with SolverInteractionModel(model, profile=PROFILE, contacts="none", mode="cpu") as solver:
        _, _, frames = _run_oracle(solver, control, 64)
        for step, frame in enumerate(frames, 1):
            # 2 kg root and 1 kg slider: root a=-.5; relative a=1.5 m/s².
            q, v = frame.qpos, frame.qvel
            scale = H * H * step * (step + 1) / 2
            np.testing.assert_allclose(
                [q[0], q[7]], [-0.5 * scale, 1.5 * scale], rtol=0, atol=1e-10
            )
            np.testing.assert_allclose(
                [v[0], v[6]], [-0.5 * H * step, 1.5 * H * step], rtol=0, atol=1e-10
            )
            assert abs(q[0] + q[7] / 3) <= 1e-10
            assert abs(3 * v[0] + v[6]) <= 1e-10
        assert frames[-1].qpos[0] < 0 < frames[-1].qpos[7]
        assert solver.binding.bodies[handle, "base"] != solver.binding.bodies[handle, "tip"]


def test_loaded_closed_chain_retains_equality_and_geometric_closure(tmp_path):
    pytest.importorskip("mujoco")
    model, control, closures = _closure(tmp_path)
    with SolverInteractionModel(
        model, profile=PROFILE, contacts="none", mode="cpu", closures=closures
    ) as solver:
        mj, native, frames = _run_oracle(solver, control, 128)
        assert native.neq == 1 and native.nv == 2
        diagnostic = mj.MjData(native)
        maximum = 0.0
        for frame in frames:
            diagnostic.qpos[:] = frame.qpos
            diagnostic.qvel[:] = frame.qvel
            mj.mj_forward(native, diagnostic)  # Independent endpoint geometry, not a step.
            first, second = solver.binding.closure_sites[0]
            maximum = max(
                maximum, np.linalg.norm(diagnostic.site_xpos[first] - diagnostic.site_xpos[second])
            )
            assert diagnostic.nefc >= 3
        assert maximum <= 5e-4, f"closure residual {maximum:.17g} m"
        assert max(np.linalg.norm(f.native.last_step.qfrc_constraint) for f in frames) > 0.1
        print(f"H09_CLOSURE max_error_m={maximum:.17g}")


def test_same_world_two_urdfs_and_moving_box_have_real_joint_contacts(tmp_path):
    pytest.importorskip("mujoco")
    model, control, left, right, box = _contact(tmp_path)
    with SolverInteractionModel(
        model, profile=PROFILE, contacts="cross-instance", mode="cpu"
    ) as solver:
        mj, native, frames = _run_oracle(solver, control, 128)
        assert tuple(solver._runtime.world_keys) == (17,)
        assert native.nq == 9 and native.nv == 8
        body_ids = [
            solver.binding.bodies[left, "tip"],
            solver.binding.bodies[right, "tip"],
            solver.binding.bodies[box, "body"],
        ]
        np.testing.assert_allclose(native.body_mass[body_ids], [1, 1, 1], rtol=0, atol=1e-14)
        owners = {gid: owner for gid, owner, _ in solver.binding.geometries}
        pairs = set()
        maximum_balance = 0.0
        # Check complete native contact wrench mapped to both owning bodies at
        # one common point. Independently compare summed generalized contact
        # force to the native constraint channel; it is not merely f + (-f).
        entry = mj.MjData(native)
        previous_q, previous_v = solver.binding.initial.q, solver.binding.initial.v
        for frame in frames:
            receipt = frame.native.last_step
            entry.qpos[:], entry.qvel[:] = previous_q, previous_v
            mj.mj_forward(native, entry)
            generalized = np.zeros(native.nv)
            for contact in receipt.contacts:
                if contact.constraint_address < 0:
                    continue
                a, b = (owners[g] for g in contact.geometry_ids)
                pairs.add(frozenset((a, b)))
                force = contact.frame.T @ contact.wrench_contact_frame[:3]
                torque = contact.frame.T @ contact.wrench_contact_frame[3:]
                for sign, geom in ((-1, contact.geometry_ids[0]), (1, contact.geometry_ids[1])):
                    body = native.geom_bodyid[geom]
                    jp, jr = np.zeros((3, native.nv)), np.zeros((3, native.nv))
                    mj.mj_jac(native, entry, jp, jr, contact.position, body)
                    generalized += sign * (jp.T @ force + jr.T @ torque)
            balance = np.max(np.abs(generalized - receipt.qfrc_constraint))
            maximum_balance = max(maximum_balance, balance)
            previous_q, previous_v = frame.qpos, frame.qvel
        assert frozenset((left, box)) in pairs and frozenset((right, box)) in pairs
        assert maximum_balance <= 1e-10, f"generalized action/reaction error={maximum_balance:.17g}"
        payload = solver.binding.bodies[box, "body"]
        dof = int(native.jnt_dofadr[native.body_jntadr[payload]])
        assert (
            max(
                np.linalg.norm(f.native.last_step.qfrc_constraint[dof + 3 : dof + 6])
                for f in frames
            )
            > 1e-6
        )
        x = frames[-1].native.body_positions[payload, 0]
        assert x > 1e-5, f"loaded payload displacement={x:.17g} m"
        print(f"H09_CONTACT payload_x_m={x:.17g} action_reaction_error={maximum_balance:.17g}")
    separated, command, *_ = _contact(tmp_path, separated=True)
    with SolverInteractionModel(
        separated, profile=PROFILE, contacts="cross-instance", mode="cpu"
    ) as solver:
        assert solver.advance(command).accepted == (True,)
        assert not solver.observe().native.last_step.contacts


def _contact_active(contact):
    # Native record types intentionally retain their actual schemas. No
    # fabricated efc address and no attribute fallback that hides a new type.
    from phymeo.backends._mujoco_tyx_runtime import MuJoCoTyxContact, MuJoCoTyxNormalContact
    from phymeo.backends.mujoco_runtime import MuJoCoContact

    if type(contact) is MuJoCoContact:
        return contact.constraint_address >= 0
    if type(contact) in (MuJoCoTyxContact, MuJoCoTyxNormalContact):
        assert type(contact.active) is bool
        return contact.active
    raise TypeError(f"unverified native contact schema: {type(contact).__name__}")


def _check_tyx_contact_loads(mj, native, receipt):
    """Independent same-entry geometry plus the exact published wrench contract.

    FP32 geometric/J/generalized-force budgets are the existing ones in
    tests/mj_compat/test_mujoco_tyx_normal_contacts.py::_assert_receipt (not fitted here).
    Exact opposing forces and rounded-lever publication algebra retain 1e-10.
    This diagnostic mj_forward is outside the product's device advance.
    """
    from phymeo.backends._mujoco_tyx_runtime import MuJoCoTyxContact, MuJoCoTyxNormalContact

    entry = mj.MjData(native)
    entry.qpos[:], entry.qvel[:] = receipt.input_q, receipt.input_v
    mj.mj_forward(native, entry)
    generalized = np.zeros(native.nv)
    for contact in receipt.contacts:
        active = _contact_active(contact)
        assert contact.dimension == 1
        assert (
            np.isfinite(contact.position).all() and np.isfinite(contact.wrench_contact_frame).all()
        )
        assert contact.wrench_contact_frame[0] >= 0
        if not active:
            np.testing.assert_array_equal(contact.wrench_contact_frame, np.zeros(6))
        candidates = [
            entry.contact[i]
            for i in range(entry.ncon)
            if set(entry.contact[i].geom) == set(contact.geometry_ids)
        ]
        assert candidates, "reported device contact lacks an independent same-entry geometric pair"
        match = min(candidates, key=lambda c: np.linalg.norm(c.pos - contact.position))
        sign = 1 if tuple(match.geom) == tuple(contact.geometry_ids) else -1
        np.testing.assert_allclose(contact.position, match.pos, rtol=3e-5, atol=4e-5)
        assert contact.distance == pytest.approx(match.dist, rel=3e-5, abs=4e-5)
        np.testing.assert_allclose(contact.frame[0], sign * match.frame[:3], rtol=0, atol=1e-4)
        force = contact.frame.T @ contact.wrench_contact_frame[:3]
        couple = contact.frame.T @ contact.wrench_contact_frame[3:]
        body_ids = tuple(int(native.geom_bodyid[geom]) for geom in contact.geometry_ids)
        point_jac, angular_jac = [], []
        for side, body in enumerate(body_ids):
            jp, jr = np.zeros((3, native.nv)), np.zeros((3, native.nv))
            mj.mj_jac(native, entry, jp, jr, contact.position, body)
            point_jac.append(jp)
            angular_jac.append(jr)
            generalized += (-1 if side == 0 else 1) * (jp.T @ force + jr.T @ couple)
        if type(contact) is MuJoCoTyxContact:
            assert contact.schema == "mujoco-tyx-plane-sphere-normal-v1"
            assert native.geom_type[contact.geometry_ids[0]] == mj.mjtGeom.mjGEOM_PLANE
            assert native.geom_type[contact.geometry_ids[1]] == mj.mjtGeom.mjGEOM_SPHERE
            np.testing.assert_allclose(contact.force_on_sphere_world, force, rtol=0, atol=1e-10)
            np.testing.assert_allclose(contact.static_reaction_world, -force, rtol=0, atol=1e-10)
            # A normal sphere-plane load acts through the sphere centre. The
            # independent generalized projection also checks zero root torque.
            np.testing.assert_allclose(
                np.cross(contact.position - entry.xipos[body_ids[1]], force),
                np.zeros(3),
                rtol=0,
                atol=1e-10,
            )
        else:
            assert type(contact) is MuJoCoTyxNormalContact
            assert tuple(contact.body_ids) == body_ids and receipt.dynamics is not None
            np.testing.assert_allclose(contact.force_on_geometry1_world, -force, rtol=0, atol=1e-10)
            np.testing.assert_allclose(contact.force_on_geometry2_world, force, rtol=0, atol=1e-10)
            for side, body in enumerate(body_ids, 1):
                direction = -1 if side == 1 else 1
                # The publication code subtracts downloaded FP32 point/COM
                # before its FP64 cross product; reproduce that stated rounding,
                # then separately compare to independent FP64 entry geometry.
                lever = np.subtract(
                    contact.position.astype(np.float32),
                    receipt.dynamics.body_com[body].astype(np.float32),
                    dtype=np.float32,
                ).astype(np.float64)
                expected = np.r_[
                    direction * force, direction * couple + np.cross(lever, direction * force)
                ]
                reported = getattr(contact, f"wrench_on_body{side}_world")
                np.testing.assert_allclose(reported, expected, rtol=0, atol=1e-10)
                geometric = np.r_[
                    direction * force,
                    direction * couple
                    + np.cross(contact.position - entry.xipos[body], direction * force),
                ]
                np.testing.assert_allclose(reported, geometric, rtol=2e-5, atol=2e-5)
            if contact.schema == "mujoco-tyx-primitive-normal-v1":
                independent_jac = contact.frame[0] @ (point_jac[1] - point_jac[0])
            else:
                assert contact.schema == "mujoco-tyx-pyramidal-contact-v1"
                independent_jac = np.vstack(
                    (
                        contact.frame @ (point_jac[1] - point_jac[0]),
                        contact.frame @ (angular_jac[1] - angular_jac[0]),
                    )
                )
            assert np.asarray(contact.jacobian).shape == independent_jac.shape
            np.testing.assert_allclose(contact.jacobian, independent_jac, rtol=2e-4, atol=5e-5)
    np.testing.assert_allclose(generalized, receipt.qfrc_constraint, rtol=3e-5, atol=3e-5)


def _ground():
    builder = sim.ModelBuilder(world_key=17, gravity=(0, 0, -9.81))
    builder.add_body(
        sim.RigidBody((sim.Shape("floor", sim.Plane(), mass=False),), fixed=True), name="floor"
    )
    ball = builder.add_body(
        sim.RigidBody(
            (sim.Shape("ball", sim.Sphere(0.05)),),
            mass=sim.ShapeMass(density=1000),
        ),
        name="ball",
        base_position=(0, 0, 0.06),
    )
    return builder.finalize(), ball


@pytest.mark.parametrize(
    "mode",
    [
        "cpu",
        pytest.param("interpret", marks=pytest.mark.tyx),
        pytest.param("cuda", marks=(pytest.mark.tyx, pytest.mark.cuda)),
    ],
)
def test_ground_contact_transitions_from_absent_to_true_native_response(mode):
    pytest.importorskip("mujoco")
    model, _ = _ground()
    with SolverInteractionModel(
        model, profile=PROFILE, contacts="cross-instance", mode=mode
    ) as solver:
        mj, native, oracle = _oracle(solver.binding)
        seen = []
        max_penetration = 0.0
        for _ in range(128):
            oracle.ctrl[:] = solver.binding.control(model.control()).ctrl
            mj.mj_step(native, oracle)
            receipt = solver.advance(model.control())
            assert receipt.accepted == (True,), receipt.reason
            frame = solver.observe()
            qtol, vtol = (1e-12, 1e-11) if mode == "cpu" else (1e-4, 1e-3)
            np.testing.assert_allclose(frame.qpos, oracle.qpos, atol=qtol, rtol=0)
            np.testing.assert_allclose(frame.qvel, oracle.qvel, atol=vtol, rtol=0)
            loads = frame.native.last_step
            active = [c for c in loads.contacts if _contact_active(c)]
            if mode != "cpu":
                _check_tyx_contact_loads(mj, native, loads)
            seen.append(any(c.wrench_contact_frame[0] > 0 for c in active))
            max_penetration = max(max_penetration, max((-c.distance for c in active), default=0.0))
        assert not seen[0] and any(seen[1:]), "need an actual absent-to-loaded ground contact"
        # Native soft contact is allowed finite compliance; no hard nonpenetration claim.
        assert max_penetration < 0.01, f"native soft penetration={max_penetration:.17g} m"
        assert frame.backend == ("mujoco-cpu" if mode == "cpu" else f"mujoco-tyx-{mode}")


@pytest.mark.tyx
@pytest.mark.parametrize("mode", DEVICE_MODES)
def test_device_floating_reaction_uses_same_frozen_model_without_cpu_step(
    tmp_path, mode, monkeypatch
):
    pytest.importorskip("mujoco")
    model, _, control = _reaction(tmp_path)
    with SolverInteractionModel(model, profile=PROFILE, contacts="none", mode=mode) as solver:
        # No CPU dynamics is permitted inside the device advance. The smooth
        # case has the independent closed-form oracle fixed above.
        import mujoco as mj

        def forbidden(*args, **kwargs):
            pytest.fail("device interaction called CPU mj_step")

        monkeypatch.setattr(mj, "mj_step", forbidden)
        for step in range(1, 65):
            receipt = solver.advance(control)
            assert receipt.accepted == (True,), receipt.reason
            q, v = solver.observe().qpos, solver.observe().qvel
            scale = H * H * step * (step + 1) / 2
            np.testing.assert_allclose([q[0], q[7]], [-0.5 * scale, 1.5 * scale], rtol=0, atol=1e-4)
            np.testing.assert_allclose(
                [v[0], v[6]], [-0.5 * H * step, 1.5 * H * step], rtol=0, atol=1e-3
            )


@pytest.mark.tyx
@pytest.mark.parametrize("mode", DEVICE_MODES)
def test_device_same_world_two_urdfs_box_keeps_true_contact_composition(tmp_path, mode):
    pytest.importorskip("mujoco")
    model, control, left, right, box = _contact(tmp_path)
    with SolverInteractionModel(
        model, profile=PROFILE, contacts="cross-instance", mode=mode
    ) as solver:
        mj, native, frames = _run_oracle(solver, control, 128, qtol=1e-4, vtol=1e-3)
        for frame in frames:
            _check_tyx_contact_loads(mj, native, frame.native.last_step)
        owner = {gid: handle for gid, handle, _ in solver.binding.geometries}
        pairs = {
            frozenset(owner[g] for g in contact.geometry_ids)
            for frame in frames
            for contact in frame.native.last_step.contacts
            if _contact_active(contact) and contact.wrench_contact_frame[0] > 0
        }
        assert frozenset((left, box)) in pairs and frozenset((right, box)) in pairs


@pytest.mark.tyx
@pytest.mark.parametrize("mode", DEVICE_MODES)
def test_device_closure_is_explicitly_unsupported_without_dropping_constraint(tmp_path, mode):
    pytest.importorskip("mujoco")
    from phymeo.backends._mujoco_tyx_runtime import MuJoCoTyxUnsupported

    model, control, closures = _closure(tmp_path)
    binding = compile_interaction_model(model, profile=PROFILE, contacts="none", closures=closures)
    assert binding.compilation.mj_model.neq == 1
    with pytest.raises(MuJoCoTyxUnsupported, match="equality"):
        SolverInteractionModel(
            model, profile=PROFILE, contacts="none", closures=closures, mode=mode
        )


def test_world_model_control_and_closure_preflight_are_strict(tmp_path):
    pytest.importorskip("mujoco")
    builder = sim.ModelBuilder(world_keys=(17, 4096), gravity=(0, 0, 0))
    path = _urdf(tmp_path)
    first = builder.add_urdf(path, world=17)
    second = builder.add_urdf(path, world=4096)
    model = builder.finalize()
    with pytest.raises(ValueError, match="world="):
        compile_interaction_model(model, profile=PROFILE, contacts="none")
    with pytest.raises(ValueError, match="world"):
        compile_interaction_model(model, profile=PROFILE, contacts="none", world=1)
    cross = PointClosure(InteractionPoint(first, "tip"), InteractionPoint(second, "tip"))
    with pytest.raises(ValueError, match="another world"):
        compile_interaction_model(
            model, profile=PROFILE, contacts="none", closures=(cross,), world=17
        )
    _, _, foreign = _reaction(tmp_path)
    with SolverInteractionModel(
        model, profile=PROFILE, contacts="none", world=17, mode="cpu"
    ) as solver:
        before = solver.observe()
        with pytest.raises(ValueError, match="Model"):
            solver.advance(foreign)
        packet = model.control().freeze()
        values = packet.feedforward.copy()
        values[0] = np.nan
        with pytest.raises(ValueError, match="finite"):
            solver.advance(replace(packet, _effort=values.tobytes()))
        assert solver.observe() is before
        assert tuple(solver._runtime.world_keys) == (17,)


def test_real_unpublished_candidate_failure_and_unknown_after_commit(tmp_path, monkeypatch):
    mj = pytest.importorskip("mujoco")
    model, _, control = _reaction(tmp_path)
    with SolverInteractionModel(model, profile=PROFILE, contacts="none", mode="cpu") as solver:
        original = mj.mj_step
        before = solver.observe()

        def damaged_candidate(native, data):
            original(native, data)  # Real physics, then fault in its unpublished candidate.
            data.qpos[0] = np.nan

        with monkeypatch.context() as patch:
            patch.setattr(mj, "mj_step", damaged_candidate)
            receipt = solver.advance(control)
        assert receipt.progress[0].status is sim.WorldStatus.REJECTED
        assert solver.observe() is before and not solver.needs_reset
        assert solver.advance(control).accepted == (True,)
        before = solver.observe()
        step = solver._runtime.step

        def after_commit(h):
            step(h)
            raise RuntimeError("injected after real complete-world commit")

        with monkeypatch.context() as patch:
            patch.setattr(solver._runtime, "step", after_commit)
            receipt = solver.advance(control)
        assert receipt.progress[0].status is sim.WorldStatus.UNKNOWN
        assert solver.observe() is before and solver.needs_reset
        with pytest.raises(RuntimeError, match="reset"):
            solver.advance(control)
        frame = solver.reset()
        assert frame.stamp.generation == 1 and frame.stamp.tick == 0
        assert solver.advance(control).accepted == (True,)


@pytest.mark.parametrize(
    "authored, selected, restitution",
    [
        (0.4, 0.0, 0.0),
        (0.4, 0.2, 0.0),
        (0.0, 0.2, 0.0),
        (0.4, 0.4, 0.1),
    ],
)
def test_authored_material_mismatch_is_rejected_before_any_native_compilation(
    tmp_path,
    monkeypatch,
    authored,
    selected,
    restitution,
):
    from phymeo.sim import _interaction_model as lowering

    builder = sim.ModelBuilder(world_key=17, gravity=(0, 0, 0))
    builder.add_urdf(_urdf(tmp_path), name="robot_first")
    material = sim.ContactMaterial(friction=authored, restitution=restitution)
    builder.add_body(
        sim.RigidBody(
            (sim.Shape("solid", sim.Sphere(0.05), material=material),),
            mass=sim.ShapeMass(density=1000),
        )
    )
    model = builder.finalize()
    profile = MuJoCoWorldProfile(H, (selected, 0, 0), False, contact_dim=3)

    def forbidden(*args, **kwargs):
        pytest.fail("incompatible authored material reached native compilation")

    monkeypatch.setattr(lowering, "compile_mujoco_world", forbidden)
    monkeypatch.setattr(lowering, "compile_mujoco_xml", forbidden)
    with pytest.raises(ValueError, match="friction|restitution"):
        compile_interaction_model(model, profile=profile, contacts="cross-instance")


def test_matching_authored_sliding_friction_survives_native_geometry():
    pytest.importorskip("mujoco")
    builder = sim.ModelBuilder(world_key=17, gravity=(0, 0, 0))
    body = builder.add_body(
        sim.RigidBody(
            (sim.Shape("solid", sim.Sphere(0.05), material=sim.ContactMaterial(friction=0.4)),),
            mass=sim.ShapeMass(density=1000),
        )
    )
    model = builder.finalize()
    profile = MuJoCoWorldProfile(H, (0.4, 0.01, 0.002), False, contact_dim=6)
    binding = compile_interaction_model(model, profile=profile, contacts="cross-instance")
    native = binding.compilation.fresh_native_model()
    assert binding.geometries[0][1] == body
    np.testing.assert_array_equal(native.geom_friction[binding.geometries[0][0]], profile.friction)
    assert native.geom_condim[binding.geometries[0][0]] == 6
    assert model.instance(body).record.asset.shapes[0].material.friction == 0.4


def test_frame_stamp_keeps_one_issuer_and_reset_generation(tmp_path):
    pytest.importorskip("mujoco")
    model, _, control = _reaction(tmp_path)
    with (
        SolverInteractionModel(model, profile=PROFILE, contacts="none", mode="cpu") as first,
        SolverInteractionModel(model, profile=PROFILE, contacts="none", mode="cpu") as second,
    ):
        start = first.observe()
        assert start.model_id == model.model_id
        assert start.source_sha256 == first.binding.compilation.source.model_sha256
        assert start.stamp.world_key == 17
        assert (start.stamp.generation, start.stamp.epoch, start.stamp.tick) == (0, 0, 0)
        assert start.stamp.runtime_id != second.observe().stamp.runtime_id
        receipt = first.advance(control)
        frame = first.observe()
        assert frame.stamp == receipt.progress[0].stamp
        assert frame.stamp.runtime_id == start.stamp.runtime_id
        assert (frame.stamp.generation, frame.stamp.epoch, frame.stamp.tick) == (0, 1, 1)
        with pytest.raises(AttributeError):
            frame.stamp = start.stamp
        with pytest.raises(ValueError):
            frame.qpos.flags.writeable = True
        reset = first.reset()
        assert reset.stamp.runtime_id == frame.stamp.runtime_id
        assert (reset.stamp.generation, reset.stamp.epoch, reset.stamp.tick) == (1, 0, 0)
        assert frame.stamp.tick == 1 and start.stamp.tick == 0
        assert second.observe().stamp.tick == 0


@pytest.mark.parametrize(
    "storage, property_name",
    [
        ("_q", "target_q"),
        ("_qd", "target_qd"),
        ("_effort", "feedforward"),
        ("_limit", "effort_limit"),
    ],
)
def test_each_nonfinite_control_channel_and_foreign_world_reject_before_step(
    tmp_path,
    monkeypatch,
    storage,
    property_name,
):
    pytest.importorskip("mujoco")
    model, _, control = _reaction(tmp_path)
    with SolverInteractionModel(model, profile=PROFILE, contacts="none", mode="cpu") as solver:
        before = solver.observe()

        def forbidden(*args, **kwargs):
            pytest.fail("invalid control reached physical step")

        monkeypatch.setattr(solver._runtime, "step", forbidden)
        packet = control.freeze()
        values = getattr(packet, property_name).copy()
        values[0] = np.nan
        with pytest.raises(ValueError, match="finite"):
            solver.advance(replace(packet, **{storage: values.tobytes()}))
        with pytest.raises(ValueError, match="Model/layout"):
            solver.advance(replace(packet, world_keys=(4096,)))
        assert solver.observe() is before and not solver.needs_reset


@pytest.mark.parametrize(
    "corruption", ["world", "tick_bool", "float32", "nonfinite", "coordinates", "mask_int"]
)
def test_corrupt_native_identity_or_frame_never_gets_a_committed_stamp(
    tmp_path, monkeypatch, corruption
):
    pytest.importorskip("mujoco")
    model, _, control = _reaction(tmp_path)
    with SolverInteractionModel(model, profile=PROFILE, contacts="none", mode="cpu") as solver:
        before = solver.observe()
        read, step = solver._runtime.snapshot, solver._runtime.step

        def damaged(keys):
            result = read(keys)
            raw = result[17]
            if raw.tick == 0:
                return result
            if corruption == "world":
                raw = replace(raw, world=4096)
            elif corruption == "tick_bool":
                raw = replace(raw, tick=True)
            elif corruption == "coordinates":
                raw = replace(raw, coordinate_system="foreign-layout")
            else:
                q = raw.q.astype(np.float32) if corruption == "float32" else raw.q.copy()
                if corruption == "nonfinite":
                    q[0] = np.nan
                raw = replace(raw, q=q)
            return {17: raw}

        def bad_mask(h):
            step(h)
            return {17: 1}  # Numeric truth is not a native boolean publication receipt.

        if corruption == "mask_int":
            monkeypatch.setattr(solver._runtime, "step", bad_mask)
        else:
            monkeypatch.setattr(solver._runtime, "snapshot", damaged)
        receipt = solver.advance(control)
        assert receipt.progress[0].status is sim.WorldStatus.UNKNOWN
        assert receipt.progress[0].stamp == before.stamp
        assert solver.observe() is before and solver.needs_reset
        assert read((17,))[17].tick == 1  # Real commit is retained, never secretly rolled back.
