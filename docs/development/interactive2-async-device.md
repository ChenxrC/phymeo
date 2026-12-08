# H05: CUDA resident submit/wait and field leases

This bounded entry is `phymeo.sim.AsyncDeviceTyx`. It selects the existing TYX
ordinary fixed R/P tree law from one frozen CPU-authoring `Model`; execution is
real CUDA FP32. It supports the original named drive mapping, passive/reordered
channels and fixed placement through the shared robot lowering. The current
entry requires one world and one robot, `joint_limits="metadata_only"`,
`contact_mode="none"`, JIT, and `precision="float32"`. Joint stops, active contact,
MUSA, AOT, multi-world submission and CUDA Graph replay are not this contract.
Unsupported requests fail before runtime allocation where statically knowable.

```python
from phymeo import sim
import tyx as tx

# model and control come from the ordinary ModelBuilder/Model.control API.
with sim.AsyncDeviceTyx(model, timestep=0.001,
                       joint_limits="metadata_only") as device:
    ticket = device.submit(control)
    # Application HOST work may overlap the queued CUDA kernels here.
    receipt = device.wait(ticket)
    if receipt.accepted:
        consumer = tx.cuda_stream(device=device.device_ordinal)
        try:
            with device.read_fields(("q", "qd"), copy_to_host=False,
                                    stream=consumer) as fields:
                q_interface = fields["q"].__cuda_array_interface__
                # An interop consumer must honor readonly=True and enqueue its
                # reads on consumer. q/qd have a 28-byte stride, not contiguous
                # arrays in a multi-joint tree. No HOST state has been fetched.
                assert q_interface["data"][1] is True
        finally:
            consumer.destroy()
    frame = device.snapshot()  # explicit full-state checkpoint D2H
```

`submit` uploads validated controls, launches the same complete resident
candidate kernel sequence on an explicit CUDA stream, and records a CUDA event.
It does not wait, read acceptance/state, or change the accepted bank. First-use
JIT compilation and synchronous small control H2D may still take HOST time;
there is no claim that every submit returns within a fixed latency.

`wait(ticket)` synchronizes that event, reads the small acceptance vector and
tree status matrix (20 bytes for this one-world profile), validates them using
the original `check_advance`, and performs the same bank publication/diagnostic
commit as synchronous `TyxWorldBatch.step`. It does not download q, qd, applied
effort, history, FK or the full checkpoint. It returns an `AsyncStepReceipt`,
not an invented HOST state. Numerical rejection is `accepted=False` and retains
the previous physical tick/time. The latest completed ticket can be waited
again without any second execution. Copied, foreign, stale and reset-generation
tickets do not grant publication authority.

Time uses the effective normal FP32 step accumulated in an FP64 HOST clock.
Both `requested_dt_s` and `effective_dt_s` are exposed; 0.001 is supported with
that explicit rounding. State, controls and physical coefficients use the
existing resident FP32 validation/mapping. The authoring Model remains FP64;
an FP64 NumPy authoring array does not make the device dynamics FP64.

`read_fields(fields, copy_to_host=False, stream=...)` returns a scoped device
lease supporting `q`, `qd`, `drive_effort` and `generalized_applied`. The CUDA
Array Interface contains only fresh metadata and a read-only address of the
confirmed bank, plus the lease exposes immutable runtime/model/world/generation/
tick/time metadata. The supported consumer stream is a same-device TYX
`CudaStream`, including TYX's supported external-stream wrapper. All consumer
reads must be queued on it before closing the lease. Closing records and waits
for a consumer event before making the bank reusable. The read-only protocol
does not sandbox a malicious raw-pointer writer or permit saved-pointer use
after the lease ends. Failed consumer completion retains the lease and blocks
reuse; drain may be retried. Unknown native release retains its dependency chain.

`read_fields(..., copy_to_host=True)` explicitly takes a full original
checkpoint and returns selected immutable HOST fields with fresh ndarray headers
per access. It does not claim a selected-byte download. `snapshot()` likewise
explicitly reads the full checkpoint and returns an owned immutable `DeviceFrame`.
Construction/reset retain the existing constructor's full reset-baseline read;
the zero-full-state-D2H assertion applies to submit/wait and device leases.

There is one pending submission at most. Submit/reset/close/snapshot are busy
while a submission or read lease is outstanding. Wait first, then close leases,
then reset/close the owner. Locks serialize callers, and one owner cannot admit
two concurrent steps. An unknown launch/event/status/readback fault sets
`needs_reset`; no new state reads or steps are permitted until reconstruction.
Cleanup drains outstanding CUDA work before freeing the stream/state. Native
release errors use the existing retryable/quarantine ledger. Reset creates a
new generation; it is not an implicit checkpoint restore or an accepted step.

## Focused verification (parent runs serially)

```powershell
python -m pytest tests/sim_v1/test_async_device.py --tyx-mode=cuda --require-tyx -q
```

The focused suite compares actual CUDA physical q/qd/drive/generalized outputs
and effective time against the existing direct resident path, checks that only
status D2H happens at wait, uses a real CUDA consumer-stream copy through a lease,
checks generation/ownership/busy/immutability, performs a genuine numerical
rejection/retry, and injects launch/event/status/reader failures. Those injection
tests exercise lifecycle recovery; they do not replace the real physics case.
On an RTX 4060 Laptop GPU, 23 different cases passed across three runs. The final two cases recorded a caller-owned external stream surviving owner shutdown and a failed completion-event allocation releasing its already allocated stream and batch. Explicit HOST snapshots remain a separate transfer. The 20-byte wait status per single-world step comprises the four-byte global acceptance flag and four int32 tree status fields.
