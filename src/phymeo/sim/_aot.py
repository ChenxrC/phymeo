"""Explicit fixed-tree AOT build/load API, separate from DeviceTyx JIT/cache.

AotDevice executes the original six-kernel FP32 physics program from native
CUBINs. Loading never imports TYX, NVRTC, a compiler, or an artifact cache.
The model must be the same frozen single-world, fixed-base scalar R/P model;
joint stops are metadata only, and contact/delayed/floating profiles are absent.
"""

from threading import RLock
from uuid import uuid4

import numpy as np

from ..core.validation import finite_real
from ._aot_bundle import ModelBundle, _validate, digest, require
from ._device_tyx import DeviceFrame
from ._host_common import prepare_host
from ._publication import KnownRejection


def validate_model(model, *, joint_limits):
    require(joint_limits == "metadata_only", "explicit joint_limits='metadata_only' is required")
    spec = prepare_host(model, resident=True)
    require(
        not model.rigid_pairs and not model.coupled_pairs, "contact declarations are unsupported"
    )
    require(
        1 <= model.nv <= 32 and model.nq == model.nv, "ordinary fixed-tree scalar profile required"
    )
    return spec


def export_model_bundle(model, output_dir, *, target, joint_limits="enforce", cache_root=None):
    """Build-time only. Requires pinned TYX and a real CUDA device matching target."""
    from ._aot_export import export_model_bundle as export

    return export(
        model, output_dir, target=target, joint_limits=joint_limits, cache_root=cache_root
    )


class AotDevice:
    """Strict synchronous CUDA owner. No JIT fallback, and no borrowed device pointers.

    Every accepted advance publishes all four native FP32 fields. Known physical
    rejection leaves the last confirmed frame intact; uncertain Driver/readback
    failures require reset. Reset restores the complete captured initial device
    buffers, not merely q/v. Source content is never compiled in this consumer.
    """

    def __init__(self, model, bundle, *, device_index=0, joint_limits="enforce"):
        spec = validate_model(model, joint_limits=joint_limits)
        require(type(bundle) is ModelBundle, "load a verified ModelBundle first")
        manifest = bundle.manifest
        _validate(manifest)
        require(digest(bundle._manifest_bytes) == bundle.sha256, "bundle manifest SHA256 changed")
        require(
            manifest["physics_fingerprint"] == model.physical_fingerprint
            and manifest["build_key"] == model.build_key
            and manifest["world"] == spec.world
            and manifest["n"] == model.nv,
            "bundle/model physical fingerprint or layout mismatch",
        )
        require(
            set(bundle._buffers) == {b["name"] for b in manifest["buffers"]},
            "bundle buffer set changed",
        )
        for b in manifest["buffers"]:
            data = bundle.buffer_bytes(b["name"])
            require(
                type(data) is bytes and len(data) == b["nbytes"] and digest(data) == b["sha256"],
                "bundle buffer SHA256 changed",
            )
        require(len(bundle._cubins) == len(manifest["kernels"]), "bundle kernels changed")
        for data, k in zip(bundle._cubins, manifest["kernels"], strict=True):
            require(
                type(data) is bytes
                and data.startswith(b"\x7fELF")
                and len(data) == k["nbytes"]
                and digest(data) == k["sha256"],
                "CUBIN SHA256 changed",
            )
        initial = np.frombuffer(bundle.buffer_bytes("state0"), dtype="<f4").reshape(model.nv, 7)
        require(
            np.isfinite(initial).all()
            and np.array_equal(initial[:, 0], model.initial_q.astype(np.float32))
            and np.array_equal(initial[:, 1], model.initial_qd.astype(np.float32)),
            "bundle initial state differs from model",
        )
        self._model, self._spec, self._bundle, self._manifest = model, spec, bundle, manifest
        self._runtime_id = uuid4().hex
        self._lock = RLock()
        self._closed = self._needs_reset = self._cleanup_pending = False
        self._generation = self._bank = self._accepted = self._rejected = 0
        self._driver = None
        from ._aot_driver import Driver

        try:
            self._driver = Driver(device_index, manifest["target"])
            with self._driver.current():
                for b in manifest["buffers"]:
                    self._driver.allocate(b["name"], bundle.buffer_bytes(b["name"]))
                self._functions = [
                    self._driver.load(data, k["symbol"])
                    for data, k in zip(bundle._cubins, manifest["kernels"], strict=True)
                ]
                self._driver.sync()
                self._confirmed = self._read(0, 0, None, None)
                require(self._confirmed.tick == 0, "bundle initial tick is not zero")
        except BaseException as error:
            if self._driver is not None:
                try:
                    self._driver.close()
                except Exception as cleanup:
                    error.add_note("AOT construction cleanup: " + str(cleanup))
                    error.aot_cleanup_owner = self._driver
            raise

    def _check(self, *, ready=False):
        if self._closed:
            raise RuntimeError("AOT device is closed")
        if self._cleanup_pending:
            raise RuntimeError("AOT device cleanup is pending; retry close()")
        if ready and self._needs_reset:
            raise RuntimeError("AOT device requires reset")

    @property
    def needs_reset(self):
        return self._needs_reset

    def _state(self, bank):
        return np.frombuffer(self._driver.read(f"state{bank}"), dtype="<f4").reshape(
            self._model.nv, 7
        )

    def _read(self, bank, time_s, requested, effective):
        state = self._state(bank)
        tick = int(np.frombuffer(self._driver.read(f"tick{bank}"), dtype="<i4")[0])
        require(np.isfinite(state).all() and tick >= 0, "invalid physical readback")
        return DeviceFrame(
            self._runtime_id,
            self._model.model_id,
            self._spec.world,
            self._generation,
            tick,
            time_s,
            requested,
            effective,
            *(state[:, i].tobytes() for i in range(4)),
        )

    def read_frame(self):
        with self._lock:
            self._check()
            return self._confirmed

    def advance(self, control_packet, dt):
        with self._lock:
            self._check(ready=True)
            command = self._spec.command(control_packet)
            require(
                np.array_equal(command.effort_limit, self._spec.effort_limit),
                "per-command effort cap unsupported",
            )
            requested = finite_real(dt, "dt")
            with np.errstate(over="ignore", invalid="ignore"):
                effective = float(np.float32(requested))
                values = np.zeros((1, self._model.nv, 10), np.float32)
                values[0, :, 0] = command.target_q
                values[0, :, 1] = command.target_velocity
                values[0, :, 2] = command.feedforward
            require(np.isfinite(values).all(), "control exceeds FP32 range")
            before = self._confirmed
            end = before.time_s + effective
            require(
                requested > 0
                and np.isfinite(effective)
                and effective > 0
                and np.isfinite(end)
                and end > before.time_s,
                "invalid positive FP32 dt",
            )
            dst = 1 - self._bank
            try:
                with self._driver.current():
                    self._driver.upload("commands", values.tobytes())
                    for index in self._manifest["steps"][self._bank]:
                        self._driver.launch(
                            self._functions[index], self._manifest["kernels"][index], effective
                        )
                    self._driver.sync()
                    status = int(np.frombuffer(self._driver.read("status"), dtype="<i4")[0])
                    info = np.frombuffer(self._driver.read("info"), dtype="<i4")
                    code = int(info[2])
                    require(
                        status in (0, 1) and 0 <= code <= 7 and bool(status) == (code == 0),
                        "native status and physical solver code disagree",
                    )
                    if not status:
                        candidate = self._read(
                            dst, before.time_s, before.requested_dt_s, before.effective_dt_s
                        )
                        require(
                            candidate == before
                            and self._state(dst).tobytes() == self._state(self._bank).tobytes(),
                            "rejected step changed the complete confirmed physical state",
                        )
                        self._rejected += 1
                        raise KnownRejection(
                            f"AOT native fixed-tree solver rejected candidate (status {code})"
                        )
                    candidate = self._read(dst, end, requested, effective)
                    require(
                        candidate.tick == before.tick + 1,
                        "candidate tick is not the next physical step",
                    )
                self._bank = dst
                self._confirmed = candidate
                self._accepted += 1
                return candidate
            except KnownRejection:
                raise
            except BaseException:
                self._needs_reset = True
                raise

    def reset(self):
        with self._lock:
            self._check()
            old_generation = self._generation
            try:
                with self._driver.current():
                    self._driver.sync()
                    for b in self._manifest["buffers"]:
                        self._driver.upload(b["name"], self._bundle.buffer_bytes(b["name"]))
                    self._driver.sync()
                    self._generation = old_generation + 1
                    initial = self._read(0, 0, None, None)
                    require(initial.tick == 0, "reset did not restore initial tick")
                self._confirmed, self._bank, self._needs_reset = initial, 0, False
                return initial
            except BaseException:
                self._generation = old_generation
                self._needs_reset = True
                raise

    def diagnostics(self):
        with self._lock:
            d = self._driver
            return dict(
                schema="phymeo-fixed-tree-aot-runtime-v1",
                target=self._manifest["target"],
                manifest_sha256=self._bundle.sha256,
                mode="cuda-aot",
                jit_fallback=False,
                compiler_imports_required=False,
                runtime_compilations=0,
                accepted_steps=self._accepted,
                rejected_steps=self._rejected,
                submitted_kernels=d.launches,
                synchronizations=d.syncs,
                uploaded_bytes=d.uploaded_bytes,
                downloaded_bytes=d.downloaded_bytes,
                allocated_bytes=d.allocated_bytes,
                freed_bytes=d.freed_bytes,
                owned_device_bytes=sum(v[1] for v in d.buffers.values()),
                loaded_modules=len(d.modules),
                closed=self._closed,
            )

    def close(self):
        with self._lock:
            if not self._closed:
                try:
                    self._driver.close()
                except BaseException:
                    self._cleanup_pending = self._needs_reset = True
                    raise
                self._closed = True
                self._cleanup_pending = False

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, exc_type, error, traceback):
        try:
            self.close()
        except Exception as cleanup:
            if error is None:
                raise
            error.add_note("AOT exit cleanup incomplete; retry owner.close(): " + str(cleanup))
