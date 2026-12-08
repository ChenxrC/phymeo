"""Portable source-bound reconstruction for the AOT self-contained URDF profile."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

from ._aot_bundle import canonical, digest, require


def snapshot_model(model):
    """Read source once at build time and bind it to the already frozen record."""
    row = model.instances[0]
    record = row.record
    require(not record.dependencies, "portable AOT currently requires a self-contained URDF")
    path = Path(record.source)
    require(
        path.is_file() and 0 < path.stat().st_size <= 16 * 1024 * 1024,
        "portable AOT requires the frozen URDF source at build time",
    )
    with path.open("rb") as stream:
        data = stream.read(16 * 1024 * 1024 + 1)
    require(0 < len(data) <= 16 * 1024 * 1024, "portable source exceeds size bound")
    require(digest(data) == record.source_sha256, "frozen URDF source bytes changed before export")
    require(
        ElementTree.fromstring(data).tag == "robot", "portable AOT currently supports URDF only"
    )
    info = dict(
        schema="phymeo-aot-authoring-urdf-v1",
        source=record.source,
        file=dict(path="source.urdf", nbytes=len(data), sha256=record.source_sha256),
        record_identity=record.identity,
        options=dict(record.options),
        drive_q_indices=list(record.drive_q_indices),
        drive_v_indices=list(record.drive_v_indices),
        instance_name=row.handle.name,
        gravity=list(model.gravity),
        base_position=row.base_position.tolist(),
        base_orientation=row.base_orientation.tolist(),
        q=row.q.tolist(),
        qd=row.qd.tolist(),
        kp=row.kp.tolist(),
        kd=row.kd.tolist(),
        effort_limit=row.effort_limit.tolist(),
    )
    canonical(info)  # Explicit JSON data only, no pickle or arbitrary Python reconstruction.
    return info, data


def build_model(bundle):
    """Reparse owned source bytes, restore proven provenance, then freeze normally.

    The original path is metadata only: it is never opened in the consumer.
    Physical values, resource hashes and importer settings are not rewritten.
    """
    from ._builder import ModelBuilder
    from ._importers import read_urdf

    manifest = bundle.manifest
    info = manifest.get("authoring")
    require(
        info is not None and bundle._author_source is not None,
        "legacy bundle has no portable authoring snapshot",
    )
    require(digest(bundle._manifest_bytes) == bundle.sha256, "bundle manifest SHA256 changed")
    data = bundle._author_source
    require(
        type(data) is bytes
        and len(data) == info["file"]["nbytes"]
        and digest(data) == info["file"]["sha256"],
        "portable source SHA256 mismatch",
    )
    with TemporaryDirectory(prefix="phymeo-aot-model-") as temporary:
        source = Path(temporary) / "source.urdf"
        source.write_bytes(data)
        record = read_urdf(source, gravity=tuple(info["gravity"]), options=info["options"])
    require(
        not record.dependencies and record.source_sha256 == info["file"]["sha256"],
        "portable source changed or introduced external dependencies",
    )
    record = replace(
        record,
        source=info["source"],
        drive_q_indices=tuple(info["drive_q_indices"]),
        drive_v_indices=tuple(info["drive_v_indices"]),
    )
    require(
        record.identity == info["record_identity"],
        "reparsed asset identity differs from frozen source",
    )
    builder = ModelBuilder(world_key=manifest["world"], gravity=tuple(info["gravity"]))
    arm = builder.add_asset(
        record,
        name=info["instance_name"],
        base_position=info["base_position"],
        base_orientation=info["base_orientation"],
    )
    builder.set_initial_state(arm, q=info["q"], qd=info["qd"])
    builder.set_drive(arm, kp=info["kp"], kd=info["kd"], effort_limit=info["effort_limit"])
    model = builder.finalize()
    require(
        model.physical_fingerprint == manifest["physics_fingerprint"]
        and model.build_key == manifest["build_key"]
        and model.nv == manifest["n"],
        "portable model differs from frozen physical fingerprint/build key",
    )
    return model
