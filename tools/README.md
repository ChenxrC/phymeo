# Opt-in native-boundary diagnostics

These tools are independent of the `phymeo` package import. Load them by file in a
dedicated diagnostic process before importing an engine. They are not enabled by
default and do not qualify a physics backend or a training run.

`native_observer.py` writes a bounded, fsync-per-event hash-chain journal. It records
nested calls, opaque argument/return descriptors, weak owner references, declared
release state, and default Windows heap checks before and after calls. Return is
recorded before the second heap probe, so a probe failure is distinguishable from
a call that never returned. It never repairs a torn journal or retries a call.
Calls are confined to the creating thread. Native-created thread internals are
outside this coverage. Weak references do not retain otherwise-dead owners.

`observe_calls` temporarily wraps explicitly named functions on one module/object;
arguments and return objects are forwarded unchanged, with no added CUDA sync.
Do not nest installations: one active hook installation is supported. Foreign
replacement of a hook is preserved and raises an error. Native pointers are opaque
unless their Python/ctypes owner is explicitly supplied.

`prepared_ownership.py` accepts the pinned TYX `PreparedCudaLaunch` Python layout,
checks retained ctypes parameter storage addresses, and registers weak references
to retained array signatures. It does not read device memory or establish whether
a device allocation is valid. Resolved per-call replacement arguments need a
separate adapter; these descriptors describe the retained template. This helper
has CPU fixture coverage only, not a real CUDA launch qualification.

`observe_process_tree.py` runs around a caller-supplied, pinned
`windows_compiler_tree` module and first-chance capture callback in a dedicated
supervisor. It adds durable CREATE/EXIT/exception records, complete FILETIME,
bounded Job membership observations, and a 2 GiB maximum per-process commit cap.
Exit-time image query errors are retained; fallback requires an exact matching
CREATE-event `(PID, FILETIME)`. Unidentified cumulative Job entries never pass.
The original compiler supervisor and its success predicate remain unchanged.
An observed intentional crash may have complete observation while target success
is false; callers must distinguish those fields.

HeapValidate covers the default Windows heap here, not third-party private heaps,
CUDA allocations or general memory safety. The probes and durable writes change
timing significantly; use a separately bounded diagnostic case, not the training
hot path. No system/global page-heap settings are changed.

CPU tests, with `TEMP`/`TMP` already set to a task-local output directory:

```powershell
python -I -S -B tools/test_native_observer.py
```

Microsoft API scope: [HeapValidate](https://learn.microsoft.com/en-us/windows/win32/api/heapapi/nf-heapapi-heapvalidate)
and [process heap restrictions](https://learn.microsoft.com/en-us/windows/win32/memory/getting-process-heaps).
