"""Exercise the existing viewer publication path on the exact frames used by training."""

from contextlib import ExitStack
from pathlib import Path

import numpy as np
from phymeo_rendering.live_viewer import LiveSceneViewer
from phymeo_rendering.scene import VisualScene
from phymeo_rendering.sim_frame import scene_frame_from_sim

from phymeo import sim
from phymeo.sim import arm_host


def run(view):
    builder = sim.ModelBuilder(world_key=17)
    arm = builder.add_urdf(Path(arm_host.__file__).with_name("arm.urdf"))
    builder.set_drive(arm, kp=10, kd=1, effort_limit=[12, 8])
    model = builder.finalize()
    tool = model.lookup(arm, "link", "tool")
    control = model.control()
    control.set_joint_targets(arm, feedforward=[1, 2])
    a, b = model.state(), model.state()
    scene = VisualScene("arm-observation", (), (), ())
    trace = []
    with ExitStack() as stack:
        solver = stack.enter_context(sim.solvers.SolverArticulation(model))
        viewer = None
        if view:
            viewer = stack.enter_context(LiveSceneViewer(
                scene, cameras={"tool": lambda _: None}, renderer_factory=lambda: None))
        training, sensor, display = (sim.FrameReader(model, solver) for _ in range(3))

        def consume():
            train, sensed = training.read(), sensor.read()
            assert train.stamps == sensed.stamps
            measured, _ = sim.link_pose(model, sensed, tool)
            if viewer:
                snapshot = display.read()
                visible = scene_frame_from_sim(scene, model, snapshot, {"tool": tool})
                viewer.publish(visible)
                assert visible.key.tick == train.stamps[0].tick
                assert visible.key.epoch == train.stamps[0].generation
                assert visible.key.world_id.endswith("/17")
                assert visible.time_s == train.time[0]
                np.testing.assert_array_equal(visible.nodes[0].world_pose.position_m, measured)
            trace.append((train.stamps[0].generation, train.stamps[0].tick, *train.time,
                          *train.joint_q, *train.joint_qd, *measured))
            train.joint_q[:] = -100  # A consumer owns its sample.
            assert training.read() is None

        consume()
        for _ in range(593):
            receipt = solver.step(a, b, control, dt=.001)
            if not receipt.accepted[0]:
                assert training.read() is None and sensor.read() is None
                if view:
                    assert display.read() is None
                break
            a, b = b, a
            consume()
        assert solver.observe().stamps[0].tick == 592
        solver.reset()
        consume()
    return trace


def test_viewer_on_and_off_leave_identical_physical_and_sensor_traces():
    enabled, disabled = run(True), run(False)
    assert len(enabled) == 594
    assert enabled == disabled
    assert enabled[-1][:3] == (1, 0, 0.0)
