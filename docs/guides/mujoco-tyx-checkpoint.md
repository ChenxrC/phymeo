# MuJoCo-TYX accepted-state checkpoints

## Public contract

For an admitted public `MuJoCoRuntime(compilation, mode="interpret"|"cuda")`:

```python
from phymeo.backends.mujoco_checkpoint import MuJoCoTyxCheckpoint

checkpoint = runtime.checkpoint()
saved_bytes = checkpoint.to_bytes()
loaded = MuJoCoTyxCheckpoint.from_bytes(saved_bytes)

# The caller deliberately authorizes replacing the current destination state.
revision = runtime.checkpoint_revision
runtime.restore(loaded, expected_revision=revision)
```

The whole batch is one transaction, including sparse world IDs and their order.
This version does not select, merge or remap worlds. It does not restore a CPU
MuJoCo or Warp runtime, nor migrate between interpret and CUDA.

`checkpoint_revision` increases after every successful control replacement,
accepted physical step, nonempty reset or checkpoint restore. It is independent
of the rewindable per-world physical tick. A stale destination revision rejects
without changing accepted q/v/time/ticks/controls/receipts/reset declarations.
A historical capsule is intentionally restorable using the current revision.

The source revision is available as `checkpoint.source_revision`; it identifies
the captured source transaction, not a requirement that the destination already
be at the same point. `checkpoint.sha256` is the digest of the complete serialized
capsule. `checkpoint.binding` is detached, immutable metadata.

### Forwarding a heterogeneous checkpoint

A fresh compatible heterogeneous scene can restore a later checkpoint and save it again before taking a physical step. Each restore advances the destination's local revision by one. The last-step receipt keeps the source owner's joint states, applied controls, world identities and original aggregate and bucket revisions. Replacing the held control changes the next input while retaining that historical receipt.

The heterogeneous writer uses `PHYMEOTYXHET2` when the saved publication came from a restore. Its `source_checkpoint` records the revision and SHA-256 of the original capsule that supplied the publication, including across successive transfers. The envelope exposes the current writer's revision. A new local physical step produces a local publication and the writer returns to `PHYMEOTYXHET1`. Current readers accept both formats. To read a forwarded historical publication, the receiving installation needs the v2-capable reader.

## Complete state boundary

The capsule retains:

- The **accepted** device bank's full FP32 q/v buffers, including padding, and
  both compensated clock words. It never reads `download()`'s unaccepted
  candidate bank. No quaternion normalization or q/v conversion is performed
  during restore.
- Held original FP64 control packets, independently of the control applied in
  the most recent receipt. The next device step performs its normal FP32 packing.
- Every world's logical tick and original reset declaration.
- The original CPU mirror's `mjSTATE_INTEGRATION` state, including native
  observer warmstart/user state; qacc and published actuator/constraint/applied
  force channels are retained explicitly as well. The native state size comes
  from the already-bound model, not serialized dimensions.
- The complete immutable `last_step`: original/stored control, input q/v/time,
  dynamics, all device contact wrenches and mixed constraint rows, raw EFC/J/
  geometry fields, diagnostics and source/backend labels. Thus the first
  restored observation can inspect the same actual last-step force history.

TYX's admitted Euler dynamics has no persistent solver warmstart or contact
slip/work accumulator: the constraint solve starts with a feasible zero force
on every step, and all geometry/mechanics/solver work buffers are rebuilt.
The accepted bank and held controls therefore cover the engine state consumed
by the next physical step. This statement applies to the current admitted
stateless actuator/passive-force domain; a future history-dependent backend
must extend the schema before claiming this protocol.

Operational allocation, transfer, synchronization and launch counters are not
simulation state and do not rewind. Successful replacement adds the new
device's resource counters to the old owner's counters. Counter values are not
a trajectory equality assertion.

The CPU mirror remains a **detached observer**. Restore uses native get/set
state to retain observer inputs, and forward on prepared copies to check the
observer before publication. Neither CPU forward nor CPU step supplies TYX's
q/v, forces or integration. There is no CPU physical step in this path.

## Binding, bounds and failure behavior

Binding covers original XML/archive/MJB byte digests, native MuJoCo version,
TYX mode and model domain/kind, exact source timestep, native dimensions,
trusted native observer-state width, world IDs/order, contact/constraint
capacities, q/v/clock layouts, and schema/precision/history labels.

Format v1 is owned immutable bytes: a fixed header, SHA256 and canonical JSON.
Arrays use explicit whitelisted numeric dtype, shape and exact base64 bytes.
Records are reconstructed from an explicit local dataclass whitelist. There
is no pickle, eval, executable object or name-driven import.

The overall serialized cap is 128 MiB; checkpoint batches are capped at 256
worlds; each array has at most four dimensions and 1,048,576 items; recursive
decode depth is capped at 32. Binding is compared before decoding state arrays.
Shape products, element widths and encoded lengths are checked before array
allocation. Duplicate JSON keys, unknown record fields, nonfinite values,
wrong accepted-bank shape, incompatible mirror/clock and receipt world/tick/
backend bindings reject. These are artifact validation limits, not enlarged
physics or solver capacities.

A SHA256 detects accidental corruption; it is not authentication and does not
prove that a deliberately re-signed fabricated artifact came from a genuine
accepted execution. The portable format is for trusted application storage.
There is no cross-version/hardware determinism promise beyond the bound
backend and current schema contract.

Restore prepares all host records and a separate device owner, loads the exact
saved bank, reads it back byte-for-byte, and checks detached observers before
the publication under the runtime lock. A failed validation/upload/readback/
observer leaves the existing accepted owner in place. A cleanup error after
successful publication does not falsely report rollback; the old owner is
retained for public close to retry. Public close attempts every retired owner and the current owner independently,
retains only actual failures, and raises an ExceptionGroup containing all their
original errors. Physics access is then closed, while a subsequent public
close retries the retained resources; a successful owner is never retried.

## Controller and environment composition

The physics capsule intentionally does **not** clone an arbitrary policy,
ONNX session, RNG, Env episode, reward accumulator or PolicyRunner private
state. Current PolicyRunner snapshots are observations, not a generic restore
protocol. Controllers must own and restore their explicit history/clock/held
action, binding that application snapshot to `checkpoint.sha256`.

The authored composition test uses a nontrivial recurrent observation history,
two-step control decimation, a held action and a controller tick. It snapshots
these separately alongside the physics digest, then checks identical actions
and complete observations after both owners restore. This demonstrates the
composition boundary without pretending to recover opaque ONNX hidden state
or claiming a complete ResidentVectorEnv clone.

Existing `clone()` retains its prior contract. This change does not silently
reinterpret clone as exact cross-backend or full application-state recovery.
