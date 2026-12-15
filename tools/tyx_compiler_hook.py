"""Source-only qualification adapter for a caller-supplied, pinned CUDA runtime.

The application package and worker never import this module. Use a dedicated,
single-purpose process. Its owner supplies the runtime, runs the supervised
compiler, and ensures no unrelated JIT activity occurs during the experiment.
"""

import hashlib
import threading
from contextlib import contextmanager
from pathlib import Path

_HOOK_LOCK = threading.Lock()


@contextmanager
def install_tyx_compiler(compiler, *, runtime, expected_runtime_sha256):
    """Temporarily intercept a qualified runtime's cubin builder for diagnostics."""
    if not _HOOK_LOCK.acquire(blocking=False):
        raise RuntimeError("Another compiler adapter is installed")
    try:
        runtime_hash = hashlib.sha256(Path(runtime.__file__).read_bytes()).hexdigest()
        if runtime_hash != expected_runtime_sha256:
            raise RuntimeError("Unqualified TYX compilation interface")
        if runtime.cuda_platform() != "nvidia":
            raise RuntimeError("Only the pinned NVIDIA interface is qualified")
        original = runtime._compile_to_cubin
        compile_options = runtime._cuda_source_compile_options

        def compile_source(source, arch, *, fast_math=False, **options):
            # Keep runtime-specific precision options (including fuse_fp)
            # intact. Unsupported options must fail before artifact creation.
            ordered = compile_options(source, arch, fast_math=fast_math, **options)
            return compiler.compile(source, arch, ordered)

        runtime._compile_to_cubin = compile_source
        try:
            yield compiler
        finally:
            runtime._compile_to_cubin = original
    finally:
        _HOOK_LOCK.release()
