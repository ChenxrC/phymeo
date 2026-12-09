"""H08: bundle admission is CPU-only and never reaches a device/compiler."""

import hashlib
import json

import pytest

from phymeo.sim._aot import ModelBundle


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_bundle(path):
    path.mkdir()
    buffers = []
    for name, dtype, shape in (
        ("state0", "<f4", [1, 1, 7]),
        ("state1", "<f4", [1, 1, 7]),
        ("tick0", "<i4", [1]),
        ("tick1", "<i4", [1]),
        ("commands", "<f4", [1, 1, 10]),
        ("status", "<i4", [1]),
        ("info", "<i4", [1, 4]),
    ):
        count = 1
        for size in shape:
            count *= size
        data = bytes(count * 4)
        filename = name + ".bin"
        (path / filename).write_bytes(data)
        buffers.append(
            dict(
                name=name,
                dtype=dtype,
                shape=shape,
                path=filename,
                nbytes=len(data),
                sha256=sha(data),
            )
        )
    cubin = b"\x7fELF" + bytes(60)  # Format fixture only; never executed.
    (path / "kernel.cubin").write_bytes(cubin)
    kernel = dict(
        name="fixture",
        path="kernel.cubin",
        sha256=sha(cubin),
        nbytes=len(cubin),
        symbol="fixture",
        block=1,
        grid=1,
        shared=0,
        arguments=[
            dict(type="i32", value=1),
            dict(type="f32", dynamic="dt"),
            dict(type="pointer", buffer="state0"),
        ],
    )
    manifest = dict(
        schema="phymeo-fixed-tree-aot-v1",
        profile="ordinary-fixed-tree-single-world",
        target="sm_89",
        precision="float32",
        algorithm="legacy-fixed-tree-six-kernel-v1",
        joint_limits="metadata_only",
        physics_fingerprint="a" * 64,
        build_key="b" * 64,
        world=17,
        n=1,
        producer=dict(tyx_version="0.1.0a0", tyx_commit="99f6df7c0fd8fdeef77f97df83914da27b64b7ee"),
        buffers=buffers,
        kernels=[kernel],
        steps=[[0] * 6, [0] * 6],
        bindings=dict(
            states=["state0", "state1"],
            ticks=["tick0", "tick1"],
            commands="commands",
            status="status",
            info="info",
        ),
    )
    save_manifest(path, manifest)
    return manifest


def save_manifest(path, value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    (path / "manifest.json").write_bytes(raw)
    (path / "manifest.sha256").write_text(sha(raw) + "\n", encoding="ascii")


def test_load_is_owned_and_hash_bound(tmp_path):
    root = tmp_path / "bundle"
    write_bundle(root)
    digest = sha((root / "manifest.json").read_bytes())
    bundle = ModelBundle.load(root, expected_sha256=digest)
    assert bundle.sha256 == digest and bundle.target == "sm_89"
    view = bundle.manifest
    view["bindings"]["states"][0] = "bad"
    assert bundle.manifest["bindings"]["states"][0] == "state0"
    (root / "state0.bin").write_bytes(b"changed after verified load")
    assert bundle.buffer_bytes("state0") == bytes(28)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda m: m.update(schema="future"),
        lambda m: m.update(target="sm_999999"),
        lambda m: m.update(precision="float64"),
        lambda m: m.update(n=True),
        lambda m: m["buffers"][0].update(shape=[2**30, 2**30]),
        lambda m: m["buffers"][0].update(path="../outside.bin"),
        lambda m: m["buffers"][0].update(dtype="O"),
        lambda m: m["kernels"][0]["arguments"][0].update(type="object"),
        lambda m: m["kernels"][0]["arguments"][1].update(dynamic="unknown"),
        lambda m: m["kernels"][0]["arguments"][2].update(buffer="missing"),
        lambda m: m["steps"][0].pop(),
        lambda m: m["bindings"]["states"].reverse(),
    ],
)
def test_bad_manifest_rejected_before_device(tmp_path, mutation):
    root = tmp_path / "bundle"
    value = write_bundle(root)
    mutation(value)
    save_manifest(root, value)
    with pytest.raises((TypeError, ValueError)):
        ModelBundle.load(root)


def test_wrong_trusted_digest_and_artifact_corruption_fail_closed(tmp_path):
    root = tmp_path / "bundle"
    write_bundle(root)
    with pytest.raises(ValueError, match="SHA|hash"):
        ModelBundle.load(root, expected_sha256="0" * 64)
    (root / "kernel.cubin").write_bytes(b"\x7fELF" + b"x" * 60)
    with pytest.raises(ValueError, match="SHA|hash"):
        ModelBundle.load(root)


def test_missing_artifact_is_not_a_cache_miss(tmp_path):
    root = tmp_path / "bundle"
    write_bundle(root)
    (root / "kernel.cubin").unlink()
    with pytest.raises(ValueError, match="missing|artifact"):
        ModelBundle.load(root)


def test_partial_driver_close_retains_handles_and_can_retry():
    """Pure failure injection at Driver boundary; no CUDA library/device is opened."""
    import ctypes as ct

    from phymeo.sim._aot_driver import Driver

    d = Driver.__new__(Driver)
    d.closed = False
    d._retained = True
    d.context, d.device = ct.c_void_p(1), ct.c_int(0)
    d.buffers = {"buffer": (123, 16)}
    d.modules = [ct.c_void_p(456)]
    d.allocated_bytes, d.freed_bytes, d.syncs = 16, 0, 0
    failures = {"cuMemFree_v2": 1, "cuModuleUnload": 1}
    calls = []

    def call(name, *args):
        calls.append(name)
        if failures.get(name, 0):
            failures[name] -= 1
            raise RuntimeError("injected cleanup failure")

    d.call = call
    with pytest.raises(RuntimeError, match="retry"):
        d.close()
    assert d.buffers == {"buffer": (123, 16)} and len(d.modules) == 1
    assert d._retained and not d.closed
    assert "cuDevicePrimaryCtxRelease_v2" not in calls
    d.close()
    assert d.closed and not d._retained and not d.buffers and not d.modules
    assert d.freed_bytes == d.allocated_bytes
    assert calls.count("cuMemFree_v2") == calls.count("cuModuleUnload") == 2
    assert calls.count("cuDevicePrimaryCtxRelease_v2") == 1


def test_bundle_target_and_model_mismatch_precede_resource_allocation(tmp_path, monkeypatch):
    from dataclasses import replace

    from phymeo.sim import _aot_driver
    from phymeo.sim._aot import AotDevice
    from phymeo.sim._aot_smoke import inputs

    root = tmp_path / "bundle"
    write_bundle(root)
    bundle = ModelBundle.load(root)
    model, _ = inputs()

    def forbidden(*args, **kwargs):
        pytest.fail("invalid bundle/model reached CUDA allocation")

    monkeypatch.setattr(_aot_driver, "Driver", forbidden)
    with pytest.raises(ValueError, match="fingerprint|layout"):
        AotDevice(model, bundle, joint_limits="metadata_only")
    with pytest.raises(ValueError, match="SHA256"):
        AotDevice(model, replace(bundle, sha256="0" * 64), joint_limits="metadata_only")


def test_duplicate_manifest_keys_are_rejected(tmp_path):
    root = tmp_path / "bundle"
    write_bundle(root)
    raw = (root / "manifest.json").read_bytes()
    raw = raw[:-1] + b',"target":"sm_89"}'
    (root / "manifest.json").write_bytes(raw)
    (root / "manifest.sha256").write_text(sha(raw), encoding="ascii")
    with pytest.raises(ValueError, match="duplicate"):
        ModelBundle.load(root)


SLIDER = """<robot name="portable"><link name="base"/><link name="mass">
<inertial><mass value="2"/><inertia ixx=".25" iyy=".25" izz=".25"
ixy="0" ixz="0" iyz="0"/></inertial></link>
<joint name="slide" type="prismatic"><parent link="base"/><child link="mass"/>
<axis xyz="0 0 1"/><limit lower="-2" upper="2" effort="100" velocity="20"/>
</joint></robot>"""


def portable_bundle(tmp_path):
    from phymeo.sim import ModelBuilder
    from phymeo.sim._aot_model import snapshot_model

    original = tmp_path / "original.urdf"
    original.write_text(SLIDER, encoding="utf-8")
    builder = ModelBuilder(world_key=17, gravity=(0, 0, 0))
    arm = builder.add_urdf(original, name="arm")
    builder.set_drive(arm, kp=[3], kd=[0.5], effort_limit=[100])
    model = builder.finalize()
    root = tmp_path / "built"
    m = write_bundle(root)
    a, data = snapshot_model(model)
    m.update(
        schema="phymeo-fixed-tree-aot-v2",
        authoring=a,
        physics_fingerprint=model.physical_fingerprint,
        build_key=model.build_key,
    )
    (root / "source.urdf").write_bytes(data)
    save_manifest(root, m)
    return root, original, model, m


def test_portable_model_survives_bundle_move_and_original_source_removal(tmp_path):
    root, original, model, _ = portable_bundle(tmp_path)
    moved = tmp_path / "new-location"
    root.rename(moved)
    original.unlink()
    bundle = ModelBundle.load(moved)
    rebuilt = bundle.build_model()
    assert rebuilt.model_id != model.model_id
    assert rebuilt.physical_fingerprint == model.physical_fingerprint
    assert rebuilt.build_key == model.build_key
    assert rebuilt.instances[0].record.identity == model.instances[0].record.identity
    assert rebuilt.instances[0].record.source == model.instances[0].record.source


def test_same_named_rehashed_source_with_different_mass_cannot_rebuild_old_model(tmp_path):
    root, _, _, m = portable_bundle(tmp_path)
    data = (root / "source.urdf").read_bytes().replace(b'mass value="2"', b'mass value="3"')
    (root / "source.urdf").write_bytes(data)
    m["authoring"]["file"].update(sha256=sha(data), nbytes=len(data))
    save_manifest(root, m)
    with pytest.raises(ValueError, match="identity|fingerprint"):
        ModelBundle.load(root).build_model()


def test_rehashed_different_drive_configuration_cannot_rebuild_old_model(tmp_path):
    root, _, _, m = portable_bundle(tmp_path)
    m["authoring"]["kp"][0] += 1
    save_manifest(root, m)
    with pytest.raises(ValueError, match="fingerprint|build key"):
        ModelBundle.load(root).build_model()
