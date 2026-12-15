"""Bounded native-joint diagnostic controls; no physical integration or state writes.

MuJoCo scratch is used only for kinematics, point Jacobians and the bias force.
Returned references and efforts are commands for the actual physical owner,
never replacement robot/object states. This is a HOST diagnostic, not a policy.
"""

from dataclasses import dataclass

import numpy as np

from ..actuation.controllers.native_pd import (
    NativeJointPD as NativeJointPD,
)
from ..actuation.controllers.native_pd import (
    NativePDDiagnostic as NativePDDiagnostic,
)
from ..actuation.controllers.native_pd import (
    _configuration,
    _joints,
    _readonly,
    _require,
    _vector,
)


@dataclass(frozen=True)
class NativePointIKResult:
    configuration: np.ndarray
    robot_configuration: np.ndarray
    position: np.ndarray
    error_m: float
    iterations: int
    status: str

    @property
    def converged(self):
        return self.status == "converged"


def solve_native_point_ik(
    model,
    target,
    q_seed,
    joint_names,
    *,
    body_name="tool",
    local_point=(0, 0, -0.14),
    damping=1e-3,
    max_step=0.15,
    tolerance_m=5e-4,
    max_iterations=100,
):
    """Bounded local position IK, with no claim of global infeasibility on stall.

    Only selected scalar ancestor joints may change in the returned reference.
    The selected seed/reference is projected to original joint ranges; the
    supplied q_seed, model and every other native coordinate remain untouched.
    At most eight line-search trials are made per bounded DLS iteration.
    """
    import mujoco as mj

    _, joints, qa, va, lower, upper = _joints(mj, model, joint_names)
    _require(type(body_name) is str and body_name, "body_name must be nonempty")
    body = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, body_name))
    _require(body > 0, "unknown or world IK body")
    ancestors, current = set(), body
    while current:
        ancestors.add(current)
        current = int(model.body_parentid[current])
    _require(
        all(int(model.jnt_bodyid[joint]) in ancestors for joint in joints),
        "selected IK joints must be target-body ancestors",
    )
    target = _vector(target, 3, "target")
    point = _vector(local_point, 3, "local_point")
    q = _configuration(mj, model, q_seed)
    for name, value in (("damping", damping), ("max_step", max_step), ("tolerance_m", tolerance_m)):
        _require(
            type(value) in (float, int) and np.isfinite(value) and value > 0,
            name + " must be finite and positive",
        )
    _require(
        type(max_iterations) is int and 1 <= max_iterations <= 10000,
        "max_iterations must be a bounded positive integer",
    )
    qadr, vadr = list(qa), list(va)
    q[qadr] = np.clip(q[qadr], lower, upper)
    data = mj.MjData(model)
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))

    def evaluate(configuration):
        data.qpos[:] = configuration
        mj.mj_kinematics(model, data)
        mj.mj_comPos(model, data)
        position = data.xpos[body] + data.xmat[body].reshape(3, 3) @ point
        error = target - position
        _require(np.isfinite(position).all() and np.isfinite(error).all(), "nonfinite IK geometry")
        return position.copy(), error, float(np.linalg.norm(error))

    position, error, norm = evaluate(q)
    status, iterations = "iteration-limit", 0
    for iteration in range(max_iterations + 1):
        iterations = iteration
        if norm <= tolerance_m:
            status = "converged"
            break
        if iteration == max_iterations:
            break
        mj.mj_jac(model, data, jacp, jacr, position, body)
        jacobian = jacp[:, vadr]
        _require(np.isfinite(jacobian).all(), "nonfinite IK Jacobian")
        with np.errstate(over="raise", invalid="raise"):
            delta = jacobian.T @ np.linalg.solve(
                jacobian @ jacobian.T + float(damping) ** 2 * np.eye(3), error
            )
        _require(np.isfinite(delta).all(), "nonfinite IK increment")
        size = float(np.linalg.norm(delta))
        if size > max_step:
            delta *= max_step / size
        accepted = False
        for trial in range(8):
            candidate = q.copy()
            candidate[qadr] = np.clip(q[qadr] + delta * (0.5**trial), lower, upper)
            next_position, next_error, next_norm = evaluate(candidate)
            if next_norm < norm:
                q, position, error, norm = candidate, next_position, next_error, next_norm
                accepted = True
                break
        if not accepted:
            status = "stalled"
            break
    return NativePointIKResult(
        _readonly(q),
        _readonly(q[qadr]),
        _readonly(position),
        norm,
        iterations,
        status,
    )
