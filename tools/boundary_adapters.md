# Opt-in native boundary adapters

These tools support bounded, supervised diagnostics; they are not installed in
the simulation or training hot path. `boundary_adapters.py` imports only the
standard library. A caller must supply an explicit execution plan and process
supervisor before using it with a real native library.

`atomic_hooks` resolves all callable slots before installation, rolls back a
partially installed set, and restores only wrappers it still owns. It refuses
duplicate or concurrent hook sets and preserves foreign replacements. The
lock coordinates this adapter, not other threads executing the target library.
Callers must arrange a single-threaded, quiescent installation boundary.

`DriverBudget` charges before an admitted API call and records its status after
return. Its default allowlist deliberately excludes module loading, compilation,
graphs and kernel launches. Failed allocation attempts retain their charge.
Counts cover calls routed through the installed Python hooks, not native
library internals or calls made after hooks are restored. A process may own
resources not represented by this table.

`copy_owners` records weak owners of the actual host/device buffers without
copying data. `current_prepared_owners` checks the owned ctypes parameter storage
and actual replacement arrays; it does not dereference arbitrary pointers or
read device memory. CPU fixtures cover replacement/lifetime handling. These
checks have not yet qualified a real observed kernel launch.

`FileBoundaries` keeps the pinned resolve/read/hash semantics and writes the
content digest as `content_sha256`. `Journal.sha256` belongs exclusively to the
record chain. Reserved payload fields now poison and reject a write before any
record is appended. Old records written with a conflicting `sha256` payload
are not repaired or accepted as self-contained valid journals. External evidence
may explain their lost preimage, with that limitation explicitly reported.

`caused_by` recognizes one exact registered stop exception through explicit
`__cause__` links, with cycle and depth bounds. TYX wraps compiler exceptions;
matching message text or catching only the unwrapped exception is insufficient.

The 2026-11-30 one-world prefix stopped on a source-stage mismatch: its first
source was `initialize` (7,967 bytes), whereas the earlier fault was during the
identity check for `assemble` (14,243 bytes), after four kernel submissions.
That prefix performed no kernel launches or compilation and did not reach the
historical dependency scan. Its 369 bracketed CUDA calls must not be interpreted
as all calls during process teardown: the error path restored hooks with 47
allocations still present in the observed table. Only process closure was proven.

A future entry must retain observation through explicit resource cleanup while
the observer is healthy. On a failed/poisoned observer it must persist its last
state and stop under supervision without running unobserved Python finalizers.
It must separately register the exact four-launch prefix and artifact identities;
the zero-launch entry is spent and must not be reused. Neither this tool nor the
absence of an AV in the earlier prefix establishes that the native fault is fixed.
