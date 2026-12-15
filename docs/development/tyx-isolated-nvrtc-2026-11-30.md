# Supervised NVRTC compilation for TYX

`phymeo.backends.nvrtc_isolation` is an explicit experimental adapter for the pinned Windows/NVIDIA TYX runtime. It changes compilation ownership and artifact reuse, not CUDA source, compiler options, kernels, numerical tolerances, or physics. It is not installed on import and is not a training admission.

The historical runtime used for this experiment did not release its NVRTC program on success or ordinary failure. Recheck that behavior against any newer runtime. The adapter owns one program per fresh compiler child and destroys it in `finally`. A CPU native fault cannot be recovered by Python `finally`: the supplied debugger stops the target at first AV/illegal instruction, captures its original context and full-memory dump request, then closes that child. This resource-lifetime defect is concrete; it does not prove the cause of the previous illegal instruction.

## Explicit integration

1. Supply a first-chance debugger `supervise(command, output, timeout=...)`. Its persisted `result.json` must attest debug-only-this-process, closure, success, no fault, and zero exit. The task uses the identity-bound V55 debugger and bounded dump helper; no old simulation entry point is called.
2. Call `identify_compiler` in a fresh output directory with explicit NVRTC and builtins DLL paths. Discovery itself is supervised. It records the actually loaded paths, DLL hashes, NVRTC version, Python executable, and CUDA binding files.
3. Construct `compiler = IsolatedCompiler(shared_root, identity, supervise, timeout=120, max_builds=512)`. The installed package exposes `compiler.compile(source, arch, options)` directly. Pass the exact CUDA source, architecture and ordered options.
4. For the historical TYX experiment only, use [the source-only qualification harness](../../tools/tyx_compiler_hook.py) from a dedicated process. The caller supplies the qualified runtime object and its independently recorded SHA-256. The hook previously lived in `phymeo.backends.nvrtc_isolation`. It now lives outside the wheel because the runtime has no public compiler-installation API. The harness checks the file hash and NVIDIA platform, rejects nested installs, and restores the prior builder on exit.

   ```python
   from tools.tyx_compiler_hook import install_tyx_compiler

   with install_tyx_compiler(compiler, runtime=runtime, expected_runtime_sha256=pinned_hash):
       run_qualification()
   ```

5. Use existing TYX APIs normally in the qualification function. TYX still owns frontend metadata, generated sources, module loading and all CUDA execution. The adapter operates only when TYX needs a cubin build.

The inner immutable key includes exact source bytes, ordered compiler options, architecture, compiler identity and adapter identity. Each unique key has an exclusive attempt directory containing source, request, supervision, lifecycle log, output and receipt. A successful cache read checks source, request, manifest, cubin and receipt hashes and supervision outcome. Repeated keys across different temporary TYX cache directories reuse the validated bytes. An incomplete/failed key is never reclaimed or retried; a native fault poisons the campaign. Cross-process simultaneous attempts fail closed rather than deleting locks. This is a trusted local artifact cache, not a cryptographic signature against a hostile filesystem writer.

All directories must be chosen by the caller under the task output root. Dependency files must remain immutable during the adapter context. Compiler identity is rehashed when a compiler context opens and in each fresh worker; cubin/source identity is checked at each cache hit. Historical artifacts without the required compiler identity are not automatically imported. A different fresh cubin hash from the historical artifact is reported rather than asserted equivalent; actual affected CUDA regressions remain required.

The parent geometry validation, original physical thresholds and consumed training state remain unchanged. Compilation evidence alone does not qualify a moving state, long rollout, PPO update or training run.
