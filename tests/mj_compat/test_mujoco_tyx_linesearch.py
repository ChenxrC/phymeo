"""FP32 line search must resolve small changes on top of large absolute costs."""

import numpy as np
import pytest

from phymeo import sim

pytestmark = pytest.mark.tyx
tyx = pytest.importorskip("tyx")
from tyx.compat import warp as wp  # noqa: E402

from mujoco_tyx._src import solver, types  # noqa: E402


@wp.kernel
def _changes(points: wp.array2d[float], out: wp.array2d[float]):
    i = wp.tid()
    x = points[i, 0]
    dx = points[i, 1]
    out[i, 0] = solver._eval_limit(x, dx, 2.0, 1.0)[0]
    out[i, 1] = solver._eval_frictionloss_pt(x, dx, 2.0, 2.0, 1.0, 1.0)[0]
    # Circular cone with mu=1 and unit tangent, varying normal coordinate.
    quad = wp.vec3(x * x + 1.0, 2.0 * x * dx, dx * dx)
    out[i, 2] = solver._eval_elliptic(
        1.0, types.vec5(1.0), quad, wp.vec3(x, dx, 1.0), wp.vec3(0.0, 0.0, 1.0), 1.0
    )[0]


@pytest.fixture(params=["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
def device(request):
    if request.param != "cpu" and not tyx.cuda.is_available():
        pytest.skip("CUDA device required")
    with wp.use_cpu_mode("cpu_llvm"):
        yield request.param


def test_cost_change_on_both_sides_of_piecewise_bounds(device):
    def costs(x):
        unilateral = np.minimum(x, 0.0) ** 2
        friction = np.where(abs(x) <= 1, x**2, 2 * abs(x) - 1)
        cone = np.where(x <= -1, x**2 + 1, 0.5 * np.minimum(x - 1, 0.0) ** 2)
        return np.stack([unilateral, friction, cone], axis=1)

    endpoints = [-2, -1, -.5, 0, .5, 1, 2]
    points = np.array([(x, y - x) for x in endpoints for y in endpoints]
                      + [(-256, 2**-20), (-.5, 2**-28), (2, -2**-26)], dtype=np.float32)
    x, dx = points.astype(np.float64).T
    data = wp.array(points, dtype=float, device=device)
    out = wp.empty((len(x), 3), dtype=float, device=device)
    wp.launch(_changes, dim=len(x), inputs=[data], outputs=[out], device=device)
    np.testing.assert_allclose(out.numpy(), costs(x + dx) - costs(x), rtol=2e-6, atol=1e-12)


@pytest.mark.parametrize("inertia,dt,steps,reference", [
    (.002, .002, 25, [2.106896e-4, 3.771808e-4, -.99949402]),
    (.04, .0005, 47, [4.032591e-4, 7.478577e-4, -1.10450470]),
])
def test_point_limit_keeps_small_warm_start_correction(tmp_path, device, inertia, dt, steps, reference):
    # Newton 1.9.0 / MuJoCo Warp 4.1.0. Default CPU uses parallel search,
    # default CUDA uses iterative search. Keep the original warm start.
    path = tmp_path / "rotor.urdf"
    path.write_text(f"""<robot name="probe"><link name="base"/><link name="tip">
        <inertial><mass value="1"/><inertia ixx="{inertia}" iyy="{inertia}" izz="{inertia}"
        ixy="0" ixz="0" iyz="0"/></inertial></link><joint name="axis" type="revolute">
        <parent link="base"/><child link="tip"/><axis xyz="1 0 0"/>
        <limit lower="0" upper="0" effort="10" velocity="5"/>
        <dynamics damping=".05"/></joint></robot>""")
    builder = sim.ModelBuilder(gravity=(0, 0, 0))
    robot = builder.add_urdf(path, name="probe", articulation=sim.ArticulationOptions(
        joint_defaults=(("kp", 0.), ("kd", 0.), ("frictionloss", 0.), ("armature", 0.), ("limit_kd", 10.))))
    model = builder.finalize(device=device)
    state, out, control = model.state(), model.state(), model.control()
    control.set_external_joint_effort(model.lookup(robot, "joint", "axis"), 1.)
    with sim.solvers.SolverPhyCore(model, timestep=dt, use_mujoco_tyx=True) as engine:
        for _ in range(steps):
            receipt = engine.step(state, out, control, dt=dt)
            assert receipt.status == sim.StepStatus.ACCEPTED, receipt.reason
            state, out = out, state
        moment = engine.observe_constraints(state).generalized_force
        actual = np.concatenate([state.joint_q, state.joint_qd, moment])
        for value, expected, tol in zip(actual, reference, (2e-6, 2e-5, 2e-4), strict=True):
            np.testing.assert_allclose(value, expected, rtol=5e-5, atol=tol)
