"""Compiler ownership and immutable-cache proofs without loading CUDA."""

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

from phymeo.backends.nvrtc_isolation import (
    IsolatedCompiler,
    canonical,
    compile_program,
    digest,
    publish,
    read_json,
)


def test_destroy_even_when_its_log_write_fails():
    api = FakeAPI()

    def event(kind, **kw):
        if kind == "destroy_enter":
            raise OSError("disk full")

    with pytest.raises(OSError):
        compile_program(api, b"cuda", [], event)
    assert api.destroyed == 1


def test_explicit_hook_restores_and_rejects_nested_or_wrong_runtime(tmp_path):
    path = Path(__file__).resolve().parents[1] / "tools" / "tyx_compiler_hook.py"
    spec = importlib.util.spec_from_file_location("tyx_compiler_hook", path)
    hook = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hook)

    runtime_file = tmp_path / "runtime.py"
    runtime_file.write_bytes(b"pinned")
    runtime = ModuleType("qualified_cuda_runtime")
    runtime.__file__ = str(runtime_file)

    def original(*args, **kw):
        return b"original"

    runtime._compile_to_cubin = original
    runtime.cuda_platform = lambda: "nvidia"
    runtime._cuda_source_compile_options = lambda source, arch, fast_math: [
        f"--gpu-architecture={arch}"
    ]
    c = compiler(tmp_path / "cache")

    def install(expected=digest(b"pinned")):
        return hook.install_tyx_compiler(c, runtime=runtime, expected_runtime_sha256=expected)

    with pytest.raises(RuntimeError, match="Unqualified"), install("wrong"):
        pass
    assert runtime._compile_to_cubin is original
    runtime.cuda_platform = lambda: "other"
    with pytest.raises(RuntimeError, match="NVIDIA"), install():
        pass
    assert runtime._compile_to_cubin is original
    runtime.cuda_platform = lambda: "nvidia"
    with pytest.raises(ValueError, match="caller"), install():
        assert runtime._compile_to_cubin("x", "sm_120") == b"compiled"
        with pytest.raises(RuntimeError, match="Another"), install():
            pass
        raise ValueError("caller")
    assert runtime._compile_to_cubin is original

    # Newer runtimes also control FMA contraction. Verify exact option order
    # and cache-key separation without importing TYX or touching a GPU.
    def options(source, arch, *, fast_math, fuse_fp=True):
        assert source == "x" and fast_math
        flags = (f"--gpu-architecture={arch}", "--use_fast_math")
        return flags if fuse_fp else (*flags, "--fmad=false")

    runtime._cuda_source_compile_options = options
    with install():
        for fuse_fp in (True, False, True):
            cubin = runtime._compile_to_cubin("x", "sm_120", fast_math=True, fuse_fp=fuse_fp)
            assert cubin == b"compiled"
        with pytest.raises(TypeError):
            runtime._compile_to_cubin("x", "sm_120", unknown=True)
    assert runtime._compile_to_cubin is original
    assert (c.builds, c.hits) == (3, 1)
    assert {tuple(read_json(p)["options"]) for p in c.root.glob("*/request.json")} == {
        ("--gpu-architecture=sm_120",),
        ("--gpu-architecture=sm_120", "--use_fast_math"),
        ("--gpu-architecture=sm_120", "--use_fast_math", "--fmad=false"),
    }


class FakeAPI:
    def __init__(self, fail=None):
        self.fail = fail
        self.destroyed = 0

    def nvrtcCreateProgram(self, *args):
        return (1, None) if self.fail == "create" else (0, 7)

    def nvrtcCompileProgram(self, *args):
        if self.fail == "exception":
            raise ValueError("compile exception")
        return (1 if self.fail == "compile" else 0,)

    def nvrtcGetProgramLogSize(self, *args):
        return (0, 4)

    def nvrtcGetProgramLog(self, program, output):
        output[:] = b"bad!"
        return (0,)

    def nvrtcGetCUBINSize(self, *args):
        return (0, 0 if self.fail == "empty" else 4)

    def nvrtcGetCUBIN(self, program, output):
        output[:] = b"test"
        return (1 if self.fail == "get" else 0,)

    def nvrtcDestroyProgram(self, program):
        assert program == 7
        self.destroyed += 1
        return (1 if self.fail == "destroy" else 0,)


@pytest.mark.parametrize(
    "fail", [None, "create", "compile", "exception", "empty", "get", "destroy", "event"]
)
def test_program_release_on_every_exit(fail):
    api = FakeAPI(fail)
    events = []

    def event(kind, **fields):
        events.append(kind)
        if fail == "event" and kind == "created":
            raise OSError("disk error")

    if fail is None:
        assert compile_program(api, b"cuda", [], event) == b"test"
    else:
        with pytest.raises((RuntimeError, ValueError, OSError)):
            compile_program(api, b"cuda", [], event)
    assert api.destroyed == (0 if fail == "create" else 1)
    if fail not in ("create", "destroy"):
        assert events[-1] == "destroy_return"


def fake_supervisor(command, capture, **kwargs):
    folder = Path(command[-1])
    request = read_json(folder / "request.json")
    capture.mkdir()
    result = dict(
        debug_only_this_process=True,
        target_closed=True,
        target_success=True,
        target_exit=0,
        fault=None,
        error=None,
    )
    publish(capture / "result.json", result)
    (folder / "kernel.cubin").write_bytes(b"compiled")
    publish(
        folder / "receipt.json",
        dict(
            request_sha256=digest(canonical(request)),
            cubin_sha256=digest(b"compiled"),
            compiler=request["compiler"],
            destroyed=True,
        ),
    )
    return result


def compiler(tmp_path, **kw):
    return IsolatedCompiler(tmp_path, {"files": [], "version": 1}, fake_supervisor, **kw)


def test_shared_hit_and_key_separation(tmp_path):
    c = compiler(tmp_path)
    for source, arch, opts in [
        ("x", "sm_120", []),
        ("y", "sm_120", []),
        ("x", "sm_90", []),
        ("x", "sm_120", ["--use_fast_math"]),
    ]:
        options = [f"--gpu-architecture={arch}", *opts]
        assert c.compile(source, arch, options) == b"compiled"
        assert c.compile(source, arch, options) == b"compiled"
    assert (c.builds, c.hits) == (4, 4)
    other = compiler(tmp_path)
    other.compile("x", "sm_120", ["--gpu-architecture=sm_120"])
    assert (other.builds, other.hits) == (0, 1)
    other.identity["version"] = 2
    other.compile("x", "sm_120", ["--gpu-architecture=sm_120"])
    assert other.builds == 1


@pytest.mark.parametrize(
    "file",
    [
        "source.cu",
        "request.json",
        "manifest.json",
        "receipt.json",
        "kernel.cubin",
        "capture/result.json",
    ],
)
def test_tamper_rejected_without_rebuild(tmp_path, file):
    c = compiler(tmp_path)
    c.compile("x", "sm_120", ["--gpu-architecture=sm_120"])
    attempt = next(tmp_path.iterdir())
    (attempt / file).write_bytes(b"corrupt")
    with pytest.raises((ValueError, RuntimeError)):
        c.compile("x", "sm_120", ["--gpu-architecture=sm_120"])
    assert c.builds == 1


@pytest.mark.parametrize("native_fault", [False, True])
def test_failed_attempt_never_retried(tmp_path, native_fault):
    calls = []

    def fail(command, capture, **kw):
        calls.append(command)
        capture.mkdir()
        result = dict(
            target_closed=True,
            target_success=False,
            target_exit=1,
            fault={"code": "0xc000001d"} if native_fault else None,
        )
        publish(capture / "result.json", result)
        return result

    c = IsolatedCompiler(tmp_path, {"files": []}, fail)
    for _ in range(2):
        with pytest.raises(RuntimeError):
            c.compile("x", "sm_120", ["--gpu-architecture=sm_120"])
    assert len(calls) == 1
    if native_fault:
        with pytest.raises(RuntimeError, match="campaign stopped"):
            c.compile("other", "sm_120", ["--gpu-architecture=sm_120"])


def test_build_limit_and_incomplete_attempt(tmp_path):
    c = compiler(tmp_path, max_builds=1)
    c.compile("x", "sm_120", ["--gpu-architecture=sm_120"])
    with pytest.raises(RuntimeError, match="limit"):
        c.compile("y", "sm_120", ["--gpu-architecture=sm_120"])
    (next(tmp_path.iterdir()) / "manifest.json").unlink()
    with pytest.raises(FileNotFoundError):
        c.compile("x", "sm_120", ["--gpu-architecture=sm_120"])
    assert c.builds == 1


@pytest.mark.parametrize(
    "bad",
    [
        dict(target_closed=False),
        dict(target_exit=3),
        dict(debug_only_this_process=False),
        dict(error="timeout"),
    ],
)
def test_supervisor_evidence_cannot_claim_success(bad):
    result = dict(
        debug_only_this_process=True,
        target_closed=True,
        target_success=True,
        target_exit=0,
        fault=None,
        error=None,
    )
    result.update(bad)
    with pytest.raises(RuntimeError):
        IsolatedCompiler._validate_supervision(result)
