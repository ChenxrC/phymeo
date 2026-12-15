"""Bind one fixed-base scalar tree to the reduced-coordinate TYX XPBD kernels."""

import numpy as np

from ..actuation.controllers import pd_effort
from ..actuation.limits import limit_effort
from ..core.robot import RobotState
from ..core.validation import finite_real
from ..dynamics.robot_dynamics import robot_dynamics_terms
from ._buffers import Control, State
from ._host_common import prepare_host
from ._model import _integer
from ._publication import FramePublisher, HostFrame, KnownRejection


class JointWorldXPBD:
    def __init__(self, model, iterations, tolerance, compliance, cache_root):
        iterations = _integer(iterations, "iterations")
        tolerance = finite_real(tolerance, "tolerance")
        if iterations == 0 or tolerance < 0:
            raise ValueError("joint XPBD needs positive iterations and nonnegative tolerance")
        mode = "cpu_llvm" if model.device == "cpu" else "cuda"
        self.spec = prepare_host(model, target=model.device)
        self.bounds = np.column_stack((self.spec.asset.lower, self.spec.asset.upper))
        self.publisher = FramePublisher(model)
        self.publisher.bind_initial(HostFrame(model.initial_q, model.initial_qd, 0.0, 0))

        from ..backends.tyx_joint_xpbd import JointXPBD

        self.backend = JointXPBD(mode, iterations, tolerance, compliance, cache_root)

    def step(self, a, out, control, dt):
        if (
            not isinstance(a, State)
            or not isinstance(out, State)
            or not isinstance(control, Control)
        ):
            raise TypeError("joint XPBD requires model-owned joint states and control")

        def advance(packet, dt):
            q, v = a.joint_q, a.joint_qd
            cmd = self.spec.command(packet)
            requested = pd_effort(
                q, v, cmd.target_q, cmd.target_velocity, self.spec.kp, self.spec.kd, cmd.feedforward,
            )
            drive = limit_effort(requested, cmd.effort_limit)
            _, _, _, mass, bias = robot_dynamics_terms(self.spec.asset.model, RobotState(q, v))
            result = self.backend.solve(mass, drive - bias, v, self.bounds - q[:, None], dt)
            if result is None:
                raise KnownRejection("joint XPBD stop projection did not converge")
            displacement, reaction = result
            return HostFrame(
                q + displacement,
                displacement / dt,
                a.time[0] + dt,
                a.stamps[0].tick + 1,
                drive,
                reaction,
            )

        return self.publisher.apply(a, out, control, dt, advance)
