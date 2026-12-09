"""Owned native initialization, separate from structural qpos0 and motor caps."""

from dataclasses import dataclass

import numpy as np

INTEGRATION_FIELDS = (
    "time",
    "qpos",
    "qvel",
    "act",
    "qacc_warmstart",
    "ctrl",
    "qfrc_applied",
    "xfrc_applied",
    "eq_active",
    "mocap_pos",
    "mocap_quat",
)


def initial_body_wrench_array(rows, *, nworld, nbody, lifetime):
    """Prepare world-frame COM commands before initialization captures reset."""
    if rows is None:
        return None
    if not isinstance(rows, dict) or lifetime != "persistent":
        raise ValueError("Initial body wrenches require persistent commands keyed by native body id")
    result = np.zeros((nworld, nbody, 6), dtype=np.float32)
    for body, components in rows.items():
        if type(body) is not int or not 0 < body < nbody:
            raise ValueError(f"Invalid native body id for an initial wrench: {body!r}")
        with np.errstate(over="ignore", invalid="ignore"):
            value = np.asarray(components, dtype=np.float32)
        if value.shape != (6,) or not np.isfinite(value).all():
            raise ValueError("An initial body wrench requires six finite FP32 components")
        result[:, body] = value
    return result.ravel()


def update_authored_body_wrench(runtime, env_id, body_id, *, force=None, torque=None):
    """Publish a persistent command and its selected reset baseline together."""
    runtime._require_idle()
    stream = runtime._stream
    if runtime.body_wrench_lifetime != "persistent":
        raise ValueError("Authored body wrench updates require persistent commands")
    if stream is not None and stream.is_capturing:
        raise RuntimeError("Authored body wrench updates are unavailable during capture")
    if type(env_id) is not int or not 0 <= env_id < runtime.nworld:
        raise ValueError("Invalid world for an authored body wrench")
    nbody = runtime._model.nbody
    if type(body_id) is not int or not 0 < body_id < nbody:
        raise ValueError("Invalid native body for an authored body wrench")
    patches = []
    for start, vector in ((0, force), (3, torque)):
        if vector is None:
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            values = np.asarray(vector, dtype=np.float32)
        if values.shape != (3,) or not np.isfinite(values).all():
            raise ValueError("Authored body force and torque require three finite FP32 components")
        patches.append((slice(start, start + 3), values))
    if not patches:
        raise ValueError("An authored body wrench requires force or torque")
    start = (env_id * nbody + body_id) * 6
    columns = slice(start, start + 6)
    banks = tuple(bank.xfrc_applied.view(runtime._tx.f32).flatten()[columns] for bank in runtime._banks)
    baseline = runtime._reset.initial_fields["xfrc_applied"][columns]
    old_baseline = baseline.numpy(stream=stream).copy()
    updated = banks[runtime.active_bank].numpy(stream=stream).copy()
    for indices, values in patches:
        updated[indices] = values
    baseline_touched = False
    try:
        with runtime._synchronous_execution() as ticket:
            banks[ticket[1]].assign(updated, stream=stream)
            runtime.enqueue_update(ticket)
            baseline_touched = True
            baseline.assign(updated, stream=stream)
    except Exception:
        if baseline_touched:
            try:
                baseline.assign(old_baseline, stream=stream)
                if stream is not None:
                    runtime._complete()
            except Exception as rollback:
                runtime._closing = True
                raise RuntimeError("Body wrench update failed and reset rollback also failed; close required") from rollback
        raise


@dataclass(frozen=True)
class NativeInitialState:
    """Full MuJoCo integration input snapshot tied to the compiled MJB identity.

    Uses native q/DOF indices and WXYZ quaternion order. qfrc_applied is an
    independent external generalized force, never an actuator feedforward.
    Derived acceleration/contact buffers are deliberately not stored here.
    """

    model_sha256: str
    fields: tuple[tuple[str, np.ndarray], ...]
    quaternion_contract: str = "strict_v1"

    def __post_init__(self):
        if self.quaternion_contract not in {"strict_v1", "mujoco_cuda_fp32_v1"}:
            raise ValueError("unknown initial quaternion contract")
        if tuple(name for name, _ in self.fields) != INTEGRATION_FIELDS:
            raise ValueError("initial state must contain every integration field in schema order")
        owned = []
        for name, value in self.fields:
            a = np.asarray(value)
            if a.dtype.kind not in "fbiu" or not np.isfinite(a).all():
                raise ValueError(f"initial {name} must be finite numeric data")
            owned.append((name, np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)))
        object.__setattr__(self, "fields", tuple(owned))

    @classmethod
    def from_data(cls, compilation, data, *, quaternion_contract="strict_v1"):
        """Capture caller-owned CPU data; validate against a fresh model at use."""
        return cls(
            compilation.source.model_sha256,
            tuple((name, np.asarray(getattr(data, name))) for name in INTEGRATION_FIELDS),
            quaternion_contract,
        )

    def apply(self, compilation, data):
        if self.model_sha256 != compilation.source.model_sha256:
            raise ValueError("initial state belongs to another compiled model")
        # Complete validation precedes any writes, including FP32 representability.
        for name, value in self.fields:
            target = np.asarray(getattr(data, name))
            with np.errstate(over="ignore", invalid="ignore"):
                finite = np.isfinite(value.astype(np.float32)).all()
            if value.shape != target.shape or not finite:
                raise ValueError(f"initial {name} shape or float32 representation is invalid")
            if name == "eq_active" and not np.isin(value, [0, 1]).all():
                raise ValueError("initial eq_active requires boolean values")
        fields = dict(self.fields)
        model = data.model
        quaternions = list(fields["mocap_quat"])
        # MuJoCo enum free=0, ball=1. This module stays free of eager MuJoCo imports.
        for kind, address in zip(model.jnt_type, model.jnt_qposadr, strict=True):
            if kind in (0, 1):
                start = int(address) + (3 if kind == 0 else 0)
                quaternions.append(fields["qpos"][start : start + 4])
        # Explicit source contract from the delivered FP32 native adapter; no normalization.
        tolerance = 1e-5 if self.quaternion_contract == "mujoco_cuda_fp32_v1" else 1e-10
        if any(abs(float(np.linalg.norm(q)) - 1.0) > tolerance for q in quaternions):
            raise ValueError("initial native quaternion must be unit WXYZ")
        for name, value in self.fields:
            if name == "time":
                data.time = float(value)
            else:
                getattr(data, name)[:] = value



def _equality_rows(compilation, parameters, enabled, site_positions):
    """Format explicit observations from the shared Model and active Data bank."""
    bindings = [(name, "joint_equality", None)
                for name in getattr(compilation, "joint_equality_names", ())]
    for kind in ("weld", "connect"):
        for name, row in zip(getattr(compilation, f"{kind}_names", ()),
                             getattr(compilation, f"{kind}_rows", ()), strict=True):
            site = row[int(kind == "weld")] if row[4] else None
            bindings.append((name, kind, site))
    bindings.extend((name, "tendon_equality", None)
                    for name in getattr(compilation, "tendon_equality_names", ()))
    # Imported URDF mimic rows precede the publicly named equality rows.
    start = len(getattr(compilation, "mimic", ()))
    rows = []
    for world, flags in enumerate(enabled):
        for (name, kind, site), data, active in zip(bindings, parameters[start:], flags[start:], strict=True):
            result = dict(name=name, env_id=world, enabled=bool(active))
            if kind in {"joint_equality", "tendon_equality"}:
                result["polynomial"] = data[:5].tolist()
            else:
                result["anchor"] = (data[:3] if site is None else site_positions[site]).tolist()
                if kind == "weld":
                    result["torque_scale"] = float(data[10])
            rows.append(result)
    return tuple(rows)
