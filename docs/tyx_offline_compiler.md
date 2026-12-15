# Explicit offline CUDA compilation

`OfflineCompiler` is an opt-in source-to-cubin implementation.
Call `compiler.compile(source, arch, options)` directly. The [TYX qualification harness](development/tyx-isolated-nvrtc-2026-11-30.md) accepts an explicitly supplied, pinned runtime. It does not replace the default backend or alter
physics, generated CUDA, integration or learning state. It supports only the
registered `sm_120` option set; unknown options and fast-math are rejected.
The explicit mode is C++17, fmad=true, ftz=false, prec-div=true, prec-sqrt=true.
Matching NVRTC flags is not a promise of identical floating-point output.

The caller pins CUDA and host compilers, include search roots, libdevice,
capture support, supervisor sources and a filtered environment. Each immutable
attempt contains original source, argv/environment/cwd, process-tree evidence,
observed executable/DLL hashes and cubin/receipt hashes. A missing, changed or
failed artifact is rejected without rebuilding it. Lifetime attempt limits
survive adapter reconstruction. An exclusive campaign claim prevents two
processes from spending the same remaining allowance; interrupted claims are
not reclaimed. This namespace is distinct from NVRTC and cannot clear its fatal
marker. No implicit compiler fallback or toolkit upgrade is performed.

The filtered environment must already contain the configured MSVC PATH/INCLUDE.
`--use-local-env` skips nvcc's redundant vcvars batch discovery, which otherwise
spawns registry probes and changes the effective environment. It does not bypass
host-compiler compatibility checks or change numerical flags. See the pinned
[CUDA 12.8 option documentation](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-compiler-driver-nvcc/index.html#use-local-env-use-local-env).

The Windows supervisor uses DEBUG_PROCESS plus a kill-on-close job. The initial
CREATE_PROCESS_DEBUG_EVENT prevents user-mode execution until the debugger
continues it, so the root is assigned to the job before continuing any event.
An additional CREATE_SUSPENDED count is not used. This follows the documented
[Windows debugging event lifecycle](https://learn.microsoft.com/en-us/windows/win32/debug/debugging-events).
Retained duplicate process handles and full GetProcessTimes creation identity
are used to confirm exit; PID alone is not an identity.

Descendants are observed even after the root exits. Every compiler descendant must exit
zero, have matching handle/event status, and the job must become empty before
success. One explicit optional exception is a pinned MSVC `vctip.exe` telemetry
image: it is stopped at its creation event before user-mode entry, recorded with
the distinct `0xE0560004` exit and `suppressed_at_creation`, and still must close.
It is never represented as a natural successful exit. The policy matches exact
path and SHA, cannot suppress the root or any other image, and is included in the
compiler identity and result validation. No installation/registry/global setting
is modified and no pre-existing process is attached or terminated. Microsoft's
[BuildXL MSVC integration](https://github.com/microsoft/BuildXL/blob/main/Public/Sdk/Experimental/Msvc/VisualCpp/visualCpp.dsc)
identifies vctip as a surviving telemetry uploader. Here it remains accounted for
instead of being allowed to escape the job.

Job accounting is checked between events because its final transition
can lag the last exit notification. System-created console hosts are counted.
The job bounds concurrent processes; a separate lifetime admission check rejects
the first over-limit creation event before it is continued, then stops the tree.
Observed count includes that rejected process and is never reported as within
the lifetime admission bound.
After exit events are continued, retained handles have one shared five-second
closure wait budget, avoiding a zero-time poll falsely reporting incomplete exit.

First access violation/illegal instruction, other unhandled exceptions,
supervision errors and deadlines stop the tree. The caller's first-chance
capture callback runs while the faulting process is stopped and must keep its
dump helper bounded to at most 600 seconds. Dump failure still stops the tree.
Ordinary compiler syntax rejection is preserved separately from native failure;
it never grants an executable artifact or retries the same attempt.

The initial qualification covers software process trees and independently
authored small CUDA sources, ELF64/CUDA containers and kernel symbols. It does
not load/execute cubins, prove the historical NVRTC fault fixed, qualify the
constraint precision candidate, or admit long training. CUDA numerical checks,
the retained M16 state and subsequent bounded motion remain separate gates.
