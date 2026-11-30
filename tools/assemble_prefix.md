# Four-launch assemble boundary diagnostic

`assemble_prefix.py` is an opt-in diagnostic adapter, not a training backend.
It imports only standard-library and adjacent observer helpers. The caller
provides a frozen five-stage plan, an observer, and the original read-only
`OfflineCompiler._request` and `_load` methods. It never calls that compiler's
constructor, `compile`, or `_compile_owned`, takes an old claim, or writes its cache.

Stages are exactly `initialize`, `center`, `residuals`, `evaluate`, then
`assemble`. Each generated source must match its pinned SHA and the original
`sm_120` options. Four artifacts retain their original request, compiler tree,
receipt, environment, dependencies, cubin and manifest checks. The original full
toolchain check runs before all five stages and again in each of the four
original `_load` calls. A worker can restrict verbose per-file recording to
the final identity scan without skipping the earlier scans themselves.

`FourLaunchBudget` adds a separate allowance for exactly four known module
loads and kernel submissions. It validates module bytes, function symbols,
submission order and the actual current prepared argument-table address and
launch dimensions. The caller must install `current_prepared_owners` around
the prepared launch and set `active_launch` only for that call. Other launch,
graph, compiler and unlisted APIs remain disallowed. The counts measure the
hooked driver boundary, not private calls inside CUDA libraries.

The `assemble` boundary raises one registered exception after its identity
check, before a request/key or fifth cubin is consumed. `solve_to_boundary`
recognizes only that exact exception through explicit causes, inside the
outer observer call. A normal return from the full solve is an error for this
diagnostic. A successful stop keeps the observer healthy for explicit cleanup.

The worker must call `durable_exit` **inside** its installed hook scope.
Successful cleanup must empty both device-allocation and module tables first.
Failure saves its last state without falsely reporting resources freed.
`os._exit` then skips Python `atexit`, finalizers and hook restoration; this is
appropriate only for a dedicated, externally supervised disposable process.
Any inability to persist/close changes the exit code. The supervisor remains
responsible for first-chance fault capture, deadline, full process identities
and closure. Retained primary-context teardown is separate from explicit
allocation/module release.

The 2026-11-30 observed attempt completed this boundary once: four launches,
543 bracketed driver calls, 47 explicit allocation/free pairs, four module
loads/unloads and all 6,978 detailed final identity entries matched. The main
and file journals independently replayed with valid hashes, and the process
tree exited normally. This does not reconstruct the earlier process history,
prove that its AV is fixed, complete the scalar solve, or qualify training.
Default Windows heap probes do not validate all native/private or device memory.
