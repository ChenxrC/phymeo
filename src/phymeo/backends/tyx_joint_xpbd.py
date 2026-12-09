"""TYX CPU/CUDA reduced-coordinate XPBD for bounded scalar joints."""

from contextlib import ExitStack

import numpy as np
import tyx as tx

from ..core.capabilities import ProblemSignature, SolverCapabilities


@tx.kernel
def predict_displacement(
    count: tx.i32,
    dt: tx.f64,
    inverse_mass: tx.ndarray(tx.f64, 2),
    load: tx.ndarray(tx.f64, 1),
    velocity: tx.ndarray(tx.f64, 1),
    displacement: tx.ndarray(tx.f64, 1),
):
    for i in tx.range(count):
        acceleration = tx.f64(0.0)
        for j in range(count):
            acceleration += inverse_mass[i, j] * load[j]
        displacement[i] = dt * (velocity[i] + dt * acceleration)


@tx.kernel
def project_joint_stops(
    count: tx.i32,
    alpha: tx.f64,
    inverse_mass: tx.ndarray(tx.f64, 2),
    bounds: tx.ndarray(tx.f64, 2),
    displacement: tx.ndarray(tx.f64, 1),
    multipliers: tx.ndarray(tx.f64, 2),
):
    # Each constraint couples every coordinate through one column of M^-1.
    # One serial sweep preserves the Gauss-Seidel ordering.
    for _ in tx.range(1):
        for i in range(count):
            for side in tx.static_range(2):
                direction = tx.f64(1.0 - 2.0 * side)
                gap = direction * (displacement[i] - bounds[i, side])
                previous = multipliers[i, side]
                correction = -(gap + alpha * previous) / (inverse_mass[i, i] + alpha)
                current = previous + correction
                if current < tx.f64(0.0):
                    current = tx.f64(0.0)
                multipliers[i, side] = current
                for j in range(count):
                    displacement[j] += inverse_mass[j, i] * direction * (current - previous)


class JointXPBD:
    """Solve in generalized coordinates. Revolute and prismatic axes are exact by construction."""

    def __init__(self, mode, iterations, tolerance, compliance, cache_root):
        self.mode = mode
        self.capabilities = SolverCapabilities(
            backend=f"tyx:{mode}",
            dtypes=frozenset({"float64"}),
            state_kind="articulation",
            features=frozenset({"scalar_joints", "joint_limits"}),
        )
        self.iterations = iterations
        self.tolerance = tolerance
        self.compliance = compliance
        self.runtime = tx.Runtime(
            backend="cuda" if mode == "cuda" else "cpu", cache_root=cache_root
        )

    def problem_signature(self):
        return ProblemSignature(
            semantics=f"reduced-joint-xpbd-v1:stop-compliance={self.compliance.hex()}"
        )

    def solve(self, mass, load, v, bounds, dt):
        count = len(v)
        inverse_mass = np.linalg.solve(mass, np.eye(count))
        displacement = np.empty_like(v)
        multipliers = np.zeros((count, 2))
        alpha = self.compliance / dt / dt
        with tx.use_runtime(self.runtime), ExitStack() as resources:

            def upload(host):
                array = tx.cuda_array(np.ascontiguousarray(host))
                resources.callback(array.free)
                return array

            metric, effort, velocity, stops = inverse_mass, load, v, bounds
            delta, lambdas = displacement, multipliers
            if self.mode == "cuda":
                metric, effort, velocity, stops = map(upload, (inverse_mass, load, v, bounds))
                delta = tx.cuda_empty(displacement.shape, np.float64)
                resources.callback(delta.free)
                lambdas = upload(multipliers)
            predict_displacement(count, dt, metric, effort, velocity, delta, mode=self.mode)
            for _ in range(self.iterations):
                project_joint_stops(count, alpha, metric, stops, delta, lambdas, mode=self.mode)
                if self.mode == "cuda":
                    delta.copy_to_host(displacement)
                    lambdas.copy_to_host(multipliers)
                gaps = np.column_stack((displacement - bounds[:, 0], bounds[:, 1] - displacement))
                effective = gaps + alpha * multipliers
                residual = np.where(multipliers > 0, np.abs(effective), np.maximum(-effective, 0))
                if np.all(np.isfinite(displacement)) and np.max(residual) <= self.tolerance:
                    reaction = (multipliers[:, 0] - multipliers[:, 1]) / dt / dt
                    if np.all(np.isfinite(reaction)):
                        return displacement, reaction
                    return None
        return None

    def close(self):
        self.runtime.close()
