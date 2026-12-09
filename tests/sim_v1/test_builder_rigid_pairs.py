"""Use public authoring handles all the way to a real external contact impulse."""

import numpy as np
import pytest

from phymeo import sim


def test_public_builder_freezes_routing_and_emits_one_contact_response():
    b = sim.ModelBuilder(world_key=17, gravity=(0, 0, -10))
    radius = 0.1
    ball = b.add_body(sim.RigidBody((sim.Shape("ball", sim.Sphere(radius)),),
                                    sim.ShapeMass(3 / (4*np.pi*radius**3))),
                      name="ball", base_position=(0, 0, 0.1001))
    floor = b.add_body(sim.RigidBody((sim.Shape("floor", sim.Plane(), mass=False),), fixed=True),
                       name="ground")
    original = b.finalize()
    a, g = b.lookup(ball, "collider", "ball"), b.lookup(floor, "collider", "floor")
    b.add_pair(a, g, mode="external")
    with pytest.raises(ValueError, match="duplicate"):
        b.add_pair(g, a)
    model = b.finalize()
    assert model.build_key != original.build_key and not original.rigid_pairs
    assert model.lookup(ball, "collider", "ball") == a
    solver = sim.RigidHostSolver(model)
    try:
        state, out, control = model.state(), model.state(), model.control()
        contacts = solver.detect_contacts(state, control, 0.01)
        used = solver.step(state, out, control, dt=0.01, contacts=contacts)
        assert used.accepted == (True,)
        assert out.contact_effort[2] > 0 and out.joint_qd[2] == pytest.approx(0)
        assert solver.step(out, state, control, dt=0.01, contacts=contacts).accepted == (False,)
    finally:
        solver.close()
