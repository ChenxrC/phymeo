"""Owned generalized-coordinate snapshots; no solver/runtime dependency."""

from dataclasses import dataclass, fields
from numbers import Integral

import numpy as np

from .validation import finite_real


@dataclass(frozen=True)
class ArticulationModel:
    """Metadata for one prepared, immutable solver model and a batch of worlds."""

    key: str
    nworld: int
    nq: int
    nv: int
    na: int
    nu: int
    nbody: int
    neq: int
    nmocap: int
    timestep: float
    quaternion_starts: tuple[int, ...] = ()

    def __post_init__(self):
        if not isinstance(self.key, str) or not self.key:
            raise ValueError("model key must be non-empty")
        for name in ("nworld", "nq", "nv", "na", "nu", "nbody", "neq", "nmocap"):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.nworld == 0 or self.nbody == 0:
            raise ValueError("nworld and nbody must be positive")
        h = finite_real(self.timestep, "timestep")
        if h <= 0 or not np.isfinite(np.float32(h)) or np.float32(h) == 0:
            raise ValueError("timestep must be positive and representable in FP32")
        starts = tuple(self.quaternion_starts)
        if any(not isinstance(i, Integral) or i < 0 or i + 4 > self.nq for i in starts):
            raise ValueError("invalid generalized quaternion range")
        object.__setattr__(self, "timestep", h)
        object.__setattr__(self, "quaternion_starts", starts)


def _own_arrays(obj, boolean_fields=()):
    for field in fields(obj):
        if field.name == "model_key":
            continue
        value = np.asarray(getattr(obj, field.name))
        expected = np.dtype(bool if field.name in boolean_fields else np.float32)
        if value.dtype != expected:
            raise ValueError(f"{field.name} must have dtype {expected}")
        if not np.isfinite(value).all():
            raise ValueError(f"{field.name} must be finite")
        object.__setattr__(obj, field.name, np.array(value, copy=True, order="C"))


def _copy_as(cls, obj):
    # Reconstruct the declared family; do not trust subclass copy overrides.
    return cls(**{f.name: getattr(obj, f.name) for f in fields(cls)})


@dataclass(frozen=True)
class ArticulationState:
    """Generalized coordinates retain backend ordering (MuJoCo quaternions: wxyz)."""

    model_key: str
    time: np.ndarray
    qpos: np.ndarray
    qvel: np.ndarray
    act: np.ndarray
    qacc_warmstart: np.ndarray

    def __post_init__(self):
        _own_arrays(self)

    def copy(self):
        return _copy_as(ArticulationState, self)


@dataclass(frozen=True)
class ArticulationInputs:
    """Per-world controls and applied forces, equality switches and mocap targets."""

    model_key: str
    ctrl: np.ndarray
    qfrc_applied: np.ndarray
    xfrc_applied: np.ndarray
    eq_active: np.ndarray
    mocap_pos: np.ndarray
    mocap_quat: np.ndarray

    def __post_init__(self):
        _own_arrays(self, ("eq_active",))

    def copy(self):
        return _copy_as(ArticulationInputs, self)


def validate_articulation(model, state, inputs, dt):
    for name, value, cls in (
        ("model", model, ArticulationModel),
        ("state", state, ArticulationState),
        ("inputs", inputs, ArticulationInputs),
    ):
        if not isinstance(value, cls):
            raise TypeError(f"{name} must be {cls.__name__}")
    if state.model_key != model.key or inputs.model_key != model.key:
        raise ValueError("state/inputs belong to a different prepared model")
    h = finite_real(dt, "dt")
    if h != model.timestep:
        raise ValueError("dt must equal the prepared model timestep; rebuild to change it")
    w = model.nworld
    shapes = {
        "time": (w,), "qpos": (w, model.nq), "qvel": (w, model.nv),
        "act": (w, model.na), "qacc_warmstart": (w, model.nv),
        "ctrl": (w, model.nu), "qfrc_applied": (w, model.nv),
        "xfrc_applied": (w, model.nbody, 6), "eq_active": (w, model.neq),
        "mocap_pos": (w, model.nmocap, 3), "mocap_quat": (w, model.nmocap, 4),
    }
    state = _copy_as(ArticulationState, state)
    inputs = _copy_as(ArticulationInputs, inputs)
    for obj in (state, inputs):
        for field in fields(obj):
            if field.name in shapes and getattr(obj, field.name).shape != shapes[field.name]:
                raise ValueError(f"{field.name} has incorrect shape")
    for start in model.quaternion_starts:
        _validate_quaternions(state.qpos[:, start:start + 4], "qpos")
    _validate_quaternions(inputs.mocap_quat, "mocap_quat")
    return state, inputs, h


def _validate_quaternions(value, name):
    if not np.allclose(np.linalg.norm(value.astype(np.float64), axis=-1), 1, atol=1e-5, rtol=0):
        raise ValueError(f"{name} quaternion must have unit length")
