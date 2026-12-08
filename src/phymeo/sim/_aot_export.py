"""Build-time adapter: export the actual pinned TYX fixed-tree kernel program.

Only this module creates DeviceTyx and calls public KernelFunction.prepare_cuda.
Consumer modules neither import this file nor use an artifact cache.
"""

import importlib.metadata
import json
from pathlib import Path

import numpy as np

from ._aot_bundle import (
    ALGORITHM,
    PROFILE,
    SCHEMA,
    TYX_COMMIT,
    ModelBundle,
    canonical,
    digest,
    require,
)


def export_model_bundle(model, output_dir, *, target, joint_limits="enforce", cache_root=None):
    from ._aot import validate_model
    from ._aot_driver import Driver
    from ._device_tyx import DeviceTyx

    validate_model(model, joint_limits=joint_limits)
    from ._aot_model import snapshot_model

    authoring, source_bytes = snapshot_model(model)
    path = Path(output_dir)
    require(not path.exists(), "output directory must be new")
    distribution = importlib.metadata.distribution("tyx-compute")
    direct = json.loads(distribution.read_text("direct_url.json") or "{}")
    require(
        distribution.version == "0.1.0a0"
        and direct.get("vcs_info", {}).get("commit_id") == TYX_COMMIT,
        "export requires the pinned TYX 99f6df7 build API",
    )
    probe = Driver(0, target)
    probe.close()
    arrays = {}
    names = {}
    records = []
    blobs = {"source.urdf": source_bytes}
    steps = []
    with DeviceTyx(model, mode="cuda", joint_limits=joint_limits, cache_root=cache_root) as owner:
        batch = owner._scene._raw
        tree = batch._trees
        require(
            tree is not None
            and batch._count == tree.count == 1
            and batch._affine_trees is None
            and batch._floating_trees is None
            and batch._floating_affine_trees is None
            and batch._rotor_kernels is None
            and batch._plane_kernels is None,
            "export profile changed",
        )
        require(
            tree.specs[owner._spec.world].delay == 0, "delayed profile is not exported by ABI v1"
        )
        for name, array in (
            ("state0", tree.states[0]),
            ("state1", tree.states[1]),
            ("tick0", batch._ticks[0]),
            ("tick1", batch._ticks[1]),
            ("commands", tree.commands),
            ("status", batch._status),
            ("info", tree.info),
        ):
            names[id(array)] = name
            arrays[name] = array

        def buffer_name(array):
            key = id(array)
            if key not in names:
                name = "buffer_" + str(len(arrays))
                names[key] = name
                arrays[name] = array
            return names[key]

        def record(kernel, *arguments):
            launch = kernel.prepare_cuda(*arguments)
            compiled = launch.kernel
            slots = []
            for slot in compiled.abi_layout.slots:
                source = slot.source_name or slot.name
                value = launch.args[source]
                if slot.shape_axis is not None:
                    slots.append(dict(type="i32", value=int(value.shape[slot.shape_axis])))
                elif hasattr(value, "device_ptr"):
                    slots.append(dict(type="pointer", buffer=buffer_name(value)))
                else:
                    typ = getattr(slot.typ, "name", None)
                    require(typ in ("i32", "f32"), "unsupported actual kernel scalar ABI")
                    if source == "h":
                        require(typ == "f32", "step dt ABI changed")
                        slots.append(dict(type="f32", dynamic="dt"))
                    else:
                        slots.append(
                            dict(type=typ, value=int(value) if typ == "i32" else float(value))
                        )
            data = bytes(compiled.cubin_bytes)
            require(data.startswith(b"\x7fELF"), "compiler did not produce native CUBIN")
            filename = f"kernel_{len(records):02d}.cubin"
            blobs[filename] = data
            records.append(
                dict(
                    name=kernel.name,
                    symbol=compiled.symbol,
                    path=filename,
                    nbytes=len(data),
                    sha256=digest(data),
                    block=compiled.effective_block_dim,
                    grid=launch.grid_dim,
                    shared=compiled.shared_mem_bytes,
                    arguments=slots,
                )
            )

        original = batch._launch
        try:
            batch._launch = record
            with batch._device():
                for src in (0, 1):
                    start = len(records)
                    batch._stage_step_candidate(np.float32(1 / 1024), src, 1 - src)
                    require(
                        len(records) - start == 6,
                        "legacy fixed-tree step no longer has six kernels",
                    )
                    steps.append(list(range(start, len(records))))
        finally:
            batch._launch = original
        buffer_records = []
        persistent = {
            id(value)
            for value in (
                batch._kind,
                batch._props,
                batch._commands,
                batch._states[0],
                batch._ticks[0],
                tree.meta,
                tree.parents,
                tree.kinds,
                tree.static,
                tree.zero,
                tree.gravity,
                tree.commands,
                *tree.states,
                *tree.fk,
                *tree.energy,
            )
        }
        # The global inactive header/tick and status are uninitialized in the
        # original allocator. Do not serialize unrelated allocation contents.
        substitutions = {
            id(batch._states[1]): batch._states[0].to_numpy().tobytes(),
            id(batch._ticks[1]): bytes(4),
            id(batch._status): bytes(4),
        }
        for name, array in arrays.items():
            dtype = np.dtype(array.host_dtype).str
            require(dtype in ("<f4", "<i4"), "unsupported actual buffer dtype")
            data = substitutions.get(id(array))
            if data is None:
                data = (
                    array.to_numpy().tobytes(order="C")
                    if id(array) in persistent
                    else bytes(array.nbytes)
                )
            filename = name + ".bin"
            blobs[filename] = data
            buffer_records.append(
                dict(
                    name=name,
                    dtype=dtype,
                    shape=list(array.shape),
                    path=filename,
                    nbytes=len(data),
                    sha256=digest(data),
                )
            )
        manifest = dict(
            schema=SCHEMA,
            profile=PROFILE,
            algorithm=ALGORITHM,
            target=target,
            precision="float32",
            joint_limits="metadata_only",
            world=owner._spec.world,
            n=model.nv,
            physics_fingerprint=model.physical_fingerprint,
            build_key=model.build_key,
            producer=dict(tyx_version=distribution.version, tyx_commit=TYX_COMMIT),
            buffers=buffer_records,
            kernels=records,
            steps=steps,
            authoring=authoring,
            bindings=dict(
                states=["state0", "state1"],
                ticks=["tick0", "tick1"],
                commands="commands",
                status="status",
                info="info",
            ),
        )
    path.mkdir(parents=True, exist_ok=False)
    for filename, data in blobs.items():
        with (path / filename).open("xb") as stream:
            stream.write(data)
    raw = canonical(manifest)
    with (path / "manifest.json").open("xb") as stream:
        stream.write(raw)
    with (path / "manifest.sha256").open("x", encoding="ascii") as stream:
        stream.write(digest(raw) + "\n")
    return ModelBundle.load(path, expected_sha256=digest(raw))
