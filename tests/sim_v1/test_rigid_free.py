"""Eccentric body-frame coordinates retain the existing physical COM evolution."""

import numpy as np

from phymeo.core.rigid import RigidBodyInputs, RigidBodyModel, RigidBodyState
from phymeo.dynamics.rotation import matrix_quaternion, quaternion_matrix
from phymeo.sim import ModelBuilder
from phymeo.sim._rigid import Box, ExplicitMass, RigidBody, Shape
from phymeo.sim._rigid_runtime import RigidHostSolver
from phymeo.solvers.rigid_semi_implicit import RigidSemiImplicitSolver


def test_eccentric_off_diagonal_inertia_matches_existing_free_rigid_engine():
    angle = .37
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0.],
                         [np.sin(angle), np.cos(angle), 0.], [0., 0., 1.]])
    tensor = rotation @ np.diag([.4, .5, .6]) @ rotation.T
    tensor = .5 * tensor + .5 * tensor.T
    com = np.array([.2, -.1, .05])
    body = RigidBody((Shape("shape", Box((.2, .3, .4))),), ExplicitMass(2., com, tensor))
    builder = ModelBuilder(world_key=17, gravity=(0, 0, -9.81))
    handle = builder.add_body(body, base_position=(1., 2., 3.),
                              linear_velocity=(.1, -.2, .3), angular_velocity=(.4, -.5, .6))
    model = builder.finalize()
    # Independent old-engine state in the physical principal frame, not the authoring origin.
    moments, axes = np.linalg.eigh(tensor)
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    old_model = RigidBodyModel(np.array([.5]), moments[None], np.array([0., 0., -9.81]))
    old_state = RigidBodyState((np.array([1., 2., 3.]) + com)[None],
                               matrix_quaternion(axes)[None], np.array([[.1, -.2, .3]]),
                               np.array([[.4, -.5, .6]]))
    expected = RigidSemiImplicitSolver().step(old_model, old_state, RigidBodyInputs.zeros(1), .001)
    assert expected.report.accepted
    with RigidHostSolver(model) as solver:
        a, b = model.state(), model.state()
        assert solver.step(a, b, model.control(), .001).accepted == (True,)
        q, v = b.joint_q[model.q_slice(handle)], b.joint_qd[model.v_slice(handle)]
        published_rotation = quaternion_matrix(q[None, 3:])[0]
        np.testing.assert_allclose(q[:3] + published_rotation @ com,
                                   expected.state.position[0], rtol=0, atol=2e-15)
        np.testing.assert_allclose(published_rotation,
                                   quaternion_matrix(expected.state.orientation)[0] @ axes.T,
                                   rtol=0, atol=2e-15)
        np.testing.assert_array_equal(v[:3], expected.state.velocity[0])
        np.testing.assert_array_equal(v[3:], expected.state.angular_velocity[0])
        np.testing.assert_array_equal(b.contact_effort, np.zeros(6))
