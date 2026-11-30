# Constraint residual precision candidate

The saved moving M16 state exposes two distinct rounding losses: centering and
residual buffers discard their low lanes, and the elliptic cone calculation
subtracts nearly equal rounded quantities. This candidate retains compensated
FP32 pairs through centering, residuals and the contact constitutive law.

For positive `mu`, let `t = norm(friction * residual_t)` and
`delta = residual_n - t`. The middle-cone normal force is equivalently
`-D_n / (1 + mu**2) * delta`; cancelling the positive factors of `mu` avoids
another near-equal subtraction. Cost, Hessian and line-search slope use this
same law. Scalar friction-loss saturation compares both product lanes, including
when the high product is exactly at the loss boundary.

The GPU path remains TYX CUDA. The public residual convenience interface accepts
an optional `residual_low` array with the same shape/dtype/device as the high
array. Omitting it ignores any previous low buffer. Invalid tails invalidate the
response. Public force/cost/Hessian remain FP32. This is compensated arithmetic,
not hardware FP64 or a CPU physics fallback.

Owned device memory increases by `12 * contact_count` bytes for the standalone
response workspace, and by `36 * worlds * capacity + 4 * worlds * scalar_capacity`
bytes for the dynamics workspace. Existing allocation limits include these bytes.
Physics, material values, iteration limits and numerical acceptance thresholds
are unchanged.

## Validation status: incomplete

Eight retained real cone cases failed on the parent implementation and passed
on CUDA with this candidate. The affected CUDA test run reached 20 passes before
an isolated NVRTC child raised a first-chance access violation while compiling
`tyx_newton` for the saved high-acceleration case. That kernel never executed;
the next test was refused by the poisoned compiler campaign. The exception,
context, generated source and requested full user-memory dump were preserved.
The compiler fault is not a demonstrated numerical or GPU execution failure,
and its root cause is unresolved.

After that stop, 13 additional tests passed in the CPU interpreter, covering
low-lane cone boundaries, invalid inputs, stale-result invalidation, centering,
residual retention, row permutation and scalar saturation. These tests include
a subsequent scalar boundary fix that has **not** been requalified on CUDA.
The row-permutation check is constitutive only; the full coupled M16 permutation
and force-balance checks remain pending.

This branch is an unqualified development candidate. It does not authorize
integration, an engine switch, PPO or training. Do not delete the compiler fatal
marker or automatically retry the failed source. Resolve the compiler diagnostic
gate, then complete the affected CUDA tests and the original saved-state
geometry/force-balance/acceleration checks before bounded moving validation.
