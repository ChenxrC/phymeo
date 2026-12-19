# MuJoCo-TYX device control input

## Public API

runtime.set_controls_from_device(ctrl, *, qfrc_applied=None, xfrc_applied=None,
expected_revision, producer_stream=None) -> MuJoCoTyxDeviceControlReceipt.

The method submits the complete runtime.world_keys ordered batch. Public shapes are
[W, nu], [W, nv], [W, nbody, 6], all native FP32. CUDA accepts live same-device TYX arrays;
interpret accepts contiguous numpy arrays and takes owned copies. qfrc follows original
native generalized coordinates; body wrench is world force then torque at body COM.
For nu=0 ctrl must be None; internal one-column padding is zero. Omitted forces are newly
zeroed, never inherited. Native actuator control/force clipping remains in the existing kernels.

Raw arrays carry no semantic row labels. A correctly shaped permutation cannot be detected
automatically: the receipt records the caller-declared runtime order, and tests explicitly
check permutation covariance. The internal packet additionally binds actual runtime/device
owner, source/archive/model SHA256, backend/device, native layout, world order and epoch.
Wrong-owner, superseded or invalidated internal packets cannot supply the step.

MuJoCoTyxDeviceControlReceipt is a frozen dataclass with binding, source_revision,
revision, epoch and immutable controls. Its controls mapping has its own dictionary so
runtime.close cannot clear a previously returned receipt. Values own immutable bytes.

## Copy, validation and publication

The runtime lock covers preflight, producer completion, copying, audit, pack and CAS.
All three inputs and producer stream are preflighted before any output writes: dtype,
dimensions, device, liveness, contiguity, overlap among channels and physical/action aliases.
The caller must finish enqueueing producer writes and must not modify/free inputs during
the call. A supplied producer stream is synchronized; None is the explicitly synchronous
default-stream contract, not automatic discovery of hidden asynchronous producers.

A fresh packet borrows its physical owner's live TYX runtime/cache and owns a
separate stream and native copies. CUDA copy_from_device
preserves raw bits. The single required HOST audit reads these copies before arithmetic:
uint32 exponent and mantissa reject NaN/Inf and nonzero positive/negative subnormal values.
Signed zero is accepted unchanged. No clipping, normalization or flush-to-zero repair occurs.
The new TYX pack kernel only copies qfrc into the existing padded width, zeros that padding,
and checks finite fields. ctrl and xfrc remain the exact owned native copies.
Status is checked before immutable canonical MuJoCoControl mirrors and receipt are prepared.

All allocations, transfer/readback, numeric validation, canonical mirrors, receipt, next
revision, counter dictionary and retirement list are prepared before CAS. Publication replaces
held controls and the packet together and increments the existing revision exactly once.
A pre-commit failure preserves previous held action, packet, physics, clock/tick, last
successful physics receipt and revision. Staged owners have reserved cleanup ownership.
Original failure paths and source bytes are retained; no failure was observed by executing
this authoring-only lane.

Old packets are retired after commit. Their cleanup cannot escape as a false atomic
submission rejection. Failures remain owned for retry and appear in control_cleanup_errors.
Packet cleanup synchronizes its stream and attempts all resources. Runtime close attempts
all action owners and all physical owners, retains each failed owner and supports retry.

## Step, reset, checkpoint and caller lifetime

The existing step(h) obtains the trusted packet and the original complete physics checks.
Common TyxDevice._put adds D2D copying; all five device advance implementations and every
physics kernel remain unchanged. Submitted actions stay held across accepted physical steps.
Only a new submission compares expected_revision; successful held actions do not expire
because the next physical step advances the revision.

Action submission and physics step are two transactions. If the action commits and physics
then fails, the new held action remains, but accepted physical state/clock/tick stays old.
An explicit retry uses the same packet. There is no implied combined action+step rollback.

HOST set_controls, partial reset, successful restore and close invalidate the transport cache.
Partial reset preserves untouched worlds' controls. Failed restore leaves the old packet
usable. A1 already captures canonical controls; it serializes no device pointer, stream or
pending transfer. After restore the ordinary HOST load reconstructs exact FP32 controls.
The new transport counter keys are initialized on every fresh device owner so A1's existing
counter transfer has matching keys. Policy memory, action history and policy clock remain
caller-owned; this does not provide a generic ENV/policy clone or automatic reset transition.

Caller buffers may be changed or freed after submission returns. Accepted packets are
independent copies and never alias physical banks or caller arrays.

## Counters and HOST boundary

The runtime publishes:
- device_control_submissions and device_control_refusals;
- control_copy_d2d_bytes for input-copy traffic;
- control_audit_downloaded_bytes for the exact channel audit;
- control_status_downloaded_bytes, control_initial_uploaded_bytes and control_pack_kernels.

The common device exposes device_control_d2d_bytes for loading held controls and
control_host_uploaded_bytes for the ordinary HOST load, including cache rebuild after restore.
Existing uploaded_bytes/downloaded_bytes remain their original HOST transfer accounting.
Failed staged work contributes completed copy/audit/status counts, while refusal counts remain
operational diagnostics rather than accepted simulated state.

The three-channel audit is still HOST, once per device submission. Complete physical state,
body dynamics, contacts/EFC, KKT and clock diagnostics still return to HOST and are validated.
CPU compilation and detached observers remain. C2 workspace itself does not dispatch actions;
its frozen first-slice metadata is not an end-to-end training claim. This new explicit runtime
API supplies the opt-in action direction. No CUDA Torch input, GPU PPO or speedup is claimed.
