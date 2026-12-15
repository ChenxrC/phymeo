"""Software-only contracts; these tests do not invoke any CUDA compiler."""

import struct
from pathlib import Path

import pytest

from phymeo.backends.nvcc_offline import OfflineCompiler, validate_tree
from phymeo.backends.nvrtc_isolation import file_identity, publish, read_json


def fake_cubin():
    data = bytearray(64)
    data[:7] = b"\x7fELF\x02\x01\x01"
    struct.pack_into("<H", data, 18, 190)
    return bytes(data)


def result_for(command):
    return dict(
        schema="phymeo-compiler-tree-v1",
        debug_process_tree=True,
        job_before_resume=True,
        root_pid=99,
        root_exit=0,
        job_active=0,
        job_total=1,
        observed_processes=1,
        processes=[
            dict(
                pid=99,
                created=123,
                closed=True,
                event_exit=True,
                exit_code=0,
                handle_exit=0,
                image=file_identity(command[0]),
            )
        ],
        modules=[],
        target_closed=True,
        target_success=True,
        fault=None,
        error=None,
    )


def fake_supervise(command, out, **kwargs):
    out.mkdir()
    result = result_for(command)
    publish(out / "result.json", result)
    Path(command[command.index("--output-file") + 1]).write_bytes(fake_cubin())
    return result


def setup(tmp_path, supervise=fake_supervise, **kwargs):
    tools = tmp_path / "tool dir with spaces"
    tools.mkdir(exist_ok=True)
    for name in ("nvcc.exe", "cl.exe"):
        if not (tools / name).exists():
            (tools / name).write_bytes(b"fake, never executed")
    identity = dict(files=[file_identity(tools / name) for name in ("nvcc.exe", "cl.exe")])
    return OfflineCompiler(
        tmp_path / "cache with spaces",
        identity,
        supervise,
        nvcc=tools / "nvcc.exe",
        host_bin=tools,
        environment={"PATH": str(tools), "INCLUDE": str(tools)},
        **kwargs,
    )


def call(c, source="source"):
    return c.compile(source, "sm_120", ["--gpu-architecture=sm_120"])


def attempt(c):
    return next(p for p in c.root.iterdir() if len(p.name) == 64)


def test_exact_argv_source_environment_cache_and_persistent_cap(tmp_path):
    c = setup(tmp_path, max_builds=1)
    assert call(c) == fake_cubin()
    receipt = read_json(attempt(c) / "receipt.json")
    assert receipt["command"][0] == c.nvcc
    assert receipt["command"][-1] == str(attempt(c) / "source.cu")
    assert receipt["environment"]["TEMP"] == str(attempt(c) / "tmp")
    assert "--fmad=true" in receipt["command"]
    assert "--use-local-env" in receipt["command"]
    assert "--use_fast_math" not in receipt["command"]
    assert call(c) == fake_cubin() and (c.builds, c.hits) == (1, 1)
    other = setup(tmp_path, max_builds=1)
    assert call(other) == fake_cubin() and other.builds == 0
    with pytest.raises(RuntimeError, match="limit"):
        call(other, "second")


@pytest.mark.parametrize(
    "bad",
    [
        "source.cu",
        "request.json",
        "receipt.json",
        "capture/result.json",
        "kernel.cubin",
        "manifest.json",
    ],
)
def test_corruption_never_rebuilds(tmp_path, bad):
    c = setup(tmp_path)
    call(c)
    (attempt(c) / bad).write_bytes(b"corrupt")
    with pytest.raises((ValueError, RuntimeError)):
        call(c)
    assert c.builds == 1


def test_changed_dependency_rejected(tmp_path):
    c = setup(tmp_path)
    call(c)
    Path(c.nvcc).write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="changed"):
        call(c)
    assert c.builds == 1


@pytest.mark.parametrize(
    "arch,options",
    [
        ("sm_90", ["--gpu-architecture=sm_90"]),
        ("sm_120", []),
        ("sm_120", ["--gpu-architecture=sm_120", "--use_fast_math"]),
    ],
)
def test_options_not_silently_translated(tmp_path, arch, options):
    c = setup(tmp_path)
    with pytest.raises(ValueError):
        c.compile("x", arch, options)
    assert c.builds == 0


@pytest.mark.parametrize(
    "change",
    [
        dict(debug_process_tree=False),
        dict(job_active=1),
        dict(job_total=2),
        dict(error="deadline"),
        dict(fault={"code": "0xc0000005"}),
        dict(root_exit=7),
        dict(target_success=False),
    ],
)
def test_incomplete_tree_not_accepted(change):
    r = dict(
        schema="phymeo-compiler-tree-v1",
        debug_process_tree=True,
        job_before_resume=True,
        root_pid=1,
        root_exit=0,
        job_active=0,
        job_total=1,
        observed_processes=1,
        processes=[
            dict(
                pid=1,
                created=1,
                closed=True,
                event_exit=True,
                exit_code=0,
                handle_exit=0,
                image={"path": "fake"},
            )
        ],
        modules=[],
        target_closed=True,
        target_success=True,
        fault=None,
        error=None,
    )
    r.update(change)
    with pytest.raises(RuntimeError):
        validate_tree(r)


def test_child_nonzero_not_hidden_by_root_success(tmp_path):
    c = setup(tmp_path)
    r = result_for([c.nvcc])
    r["processes"].append({**r["processes"][0], "pid": 100, "exit_code": 7, "handle_exit": 7})
    r.update(job_total=2, observed_processes=2)
    validate_tree(r, require_success=False)
    with pytest.raises(RuntimeError, match="nonzero"):
        validate_tree(r)


def test_exception_fatal_and_no_retry(tmp_path):
    calls = []

    def fail(command, out, **kw):
        calls.append(command)
        raise RuntimeError("supervisor error")

    c = setup(tmp_path, fail)
    with pytest.raises(RuntimeError):
        call(c)
    with pytest.raises(RuntimeError, match="stopped"):
        call(c, "different")
    assert len(calls) == 1 and (c.root / "fatal.json").exists()


def test_ordinary_rejection_preserved_without_retry(tmp_path):
    calls = []

    def reject(command, out, **kw):
        calls.append(command)
        out.mkdir()
        r = result_for(command)
        r.update(root_exit=1, target_success=False)
        r["processes"][0].update(exit_code=1, handle_exit=1)
        publish(out / "result.json", r)
        return r

    c = setup(tmp_path, reject)
    with pytest.raises(RuntimeError, match="nonzero"):
        call(c)
    with pytest.raises(RuntimeError, match="nonzero"):
        call(c)
    assert len(calls) == 1 and not (c.root / "fatal.json").exists()


def test_owner_not_reclaimed_and_configuration_not_reset(tmp_path):
    c = setup(tmp_path, max_builds=1)
    publish(c.root / "active_claim.json", dict(pid=123, token="unrelated"))
    with pytest.raises(FileExistsError):
        call(c)
    assert read_json(c.root / "active_claim.json")["token"] == "unrelated"
    with pytest.raises(RuntimeError, match="configuration"):
        setup(tmp_path, max_builds=2)


def test_unregistered_environment_rejected(tmp_path):
    c = setup(tmp_path)
    with pytest.raises(ValueError, match="environment"):
        OfflineCompiler(
            tmp_path / "other",
            c.identity,
            fake_supervise,
            nvcc=c.nvcc,
            host_bin=c.host_bin,
            environment={"NVCC_PREPEND_FLAGS": "--use_fast_math"},
        )


@pytest.mark.parametrize("tamper", [None, "hash", "exit", "gate", "root"])
def test_telemetry_suppression_requires_exact_registered_creation(tmp_path, tamper):
    c = setup(tmp_path)
    fake = tmp_path / "vctip.exe"
    fake.write_bytes(b"software identity, never executed")
    identity = file_identity(fake)
    r = result_for([c.nvcc])
    aux = dict(
        pid=100,
        created=124,
        closed=True,
        event_exit=True,
        exit_code=0xE0560004,
        handle_exit=0xE0560004,
        image=identity.copy(),
        suppressed_telemetry=True,
        suppressed_at_creation=True,
    )
    r["processes"].append(aux)
    r.update(job_total=2, observed_processes=2, suppressed_telemetry_policy=[identity])
    if tamper == "hash":
        aux["image"]["sha256"] = "wrong"
    if tamper == "exit":
        aux.update(exit_code=1, handle_exit=1)
    if tamper == "gate":
        aux["suppressed_at_creation"] = False
    if tamper == "root":
        aux["pid"] = 99
    if tamper is None:
        validate_tree(r, suppressed_telemetry=[identity])
        with pytest.raises(RuntimeError):
            validate_tree(r)
    else:
        with pytest.raises(RuntimeError):
            validate_tree(r, suppressed_telemetry=[identity])
