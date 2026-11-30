# Offline CUDA qualification status (2026-11-30)

`test_scalar_loss_boundary_uses_tail` now follows the selected TYX backend.
The CUDA path uploads the existing inputs, executes the same kernel, synchronizes,
reads its output, and frees every device allocation. Its independent oracle and
tolerances are unchanged. Both the CPU check and its CUDA-required execution passed.

The offline compiler's two independently checked smoke cubins also executed on
compute capability 12.0: 256 elements each, zero maximum absolute error. Ten new
generated-kernel cubins were compiled successfully with the supervised process
tree and unchanged numerical flags. These results do not qualify the complete
solver or training entry point.

The selected affected suite contains 41 cases, including explicit host schema
checks. Its first attempt passed 24 cases and stopped before the next driver call
when the external qualification harness could not replace an actively readable
counter file (`WinError 5`). The harness retained that failed reservation and
switched to a bounded, exclusive append ledger; five dedicated CPU checks passed.
Only the 17 unfinished cases were then selected. The first resumed case was
interrupted by a first-chance access violation, before any new passing result.

The new dump locates the worker in `OfflineCompiler._compile_owned` ->
`check_identity` -> `file_identity` -> `Path.resolve` -> `ntpath.realpath`, checking
the pinned Windows SDK `Routprot.h`. The native stack reaches Windows path/file
and heap routines. This call had not reached a new compiler launch. The reported
read of `0xffffffffffffffff` is not explained by the captured `ntdll.dll` instruction
boundary and registers; root cause remains unknown. This is neither proof of a
CUDA numerical defect nor proof that Windows, hardware, the compiler, or the
capture mechanism caused the fault. Earlier GPU activity remains a possible
contributor not excluded by the snapshot.

No further GPU run followed. Both interrupted ownership claims, original failure
records, and the new 849,028,029-byte dump were preserved. The remaining suite,
original fixed-state mechanics, coupled contact-order check, continuous dynamics,
and learning are **not admitted** by this partial result. No original-scene
integration, policy sample, or PPO update was added.

Local evidence: `D:/cxr/alphanist-online-20261026/phymeo_nvcc_gpu_20261130/`.
The preceding compiler delivery is `d70f82e028edc635b8ee75f4d50d374ca24a739c8c37488c834dd0f177826994`.
The next investigation must distinguish the new host-side path/heap failure from
earlier GPU work without retrying the failed campaign or removing its claims.
