"""Prepare joint solver parameters after reference inertia is available."""
from dataclasses import dataclass
from math import isfinite, sqrt

import numpy as np

DEFAULT_REF = (0.02, 1.)
DEFAULT_IMP = (0.9, 0.95, 0.001, 0.5, 2.)
# D0.7 design, scope and compatibility settings: docs/architecture/multibody-compatibility.md
DEFAULT_LIMIT_DAMPING_RATIO = 0.7


@dataclass(frozen=True)
class JointConstraint:
    """Keep authored MuJoCo parameters distinct from physical limit gains."""

    gains: tuple[float, float | None] | None = None
    limit_ref: tuple | None = None
    limit_imp: tuple = DEFAULT_IMP
    friction_ref: tuple = DEFAULT_REF
    friction_imp: tuple = DEFAULT_IMP

    @classmethod
    def from_gains(cls, ke=None, kd=None, *, native_default=False, **parameters):
        if native_default and ke is None and kd is None:
            return cls(**parameters)
        # Keep an omitted kd distinct from an explicit 10, including on inertia edits.
        # Native MJCF with a stiffness-only override retains its previous fallback.
        gains = (1.e4 if ke is None else ke, 10. if native_default and kd is None else kd)
        if any(isinstance(x, (bool, np.bool_)) or not isfinite(x) or abs(x) > float(np.finfo(np.float32).max)
               for x in gains if x is not None):
            raise ValueError("joint limit gains require finite FP32 values")
        return cls((float(gains[0]), None if gains[1] is None else float(gains[1])), **parameters)

    def reference(self, inverse_weight):
        if self.limit_ref is not None:
            return self.limit_ref
        if self.gains is None:
            return DEFAULT_REF
        ke, kd = self.gains
        if ke <= 0. or (kd is not None and kd <= 0.):
            return DEFAULT_REF
        # Compensate constraint regularization in force space. The solver
        # applies its own impedance and timestep safety to the positive pair.
        w, dmax = float(inverse_weight), float(self.limit_imp[1])
        scale = w * (1. - dmax) if w > 0. and dmax < 1. else 1.
        eps = np.finfo(np.float64).eps
        k = max(ke * scale, eps)
        b = 2. * DEFAULT_LIMIT_DAMPING_RATIO * sqrt(k) if kd is None else max(kd * scale, eps)
        result = (2. / b, b / (2. * sqrt(k)))
        if any(not 0. < x <= float(np.finfo(np.float32).max) or np.float32(x) == 0. for x in result):
            raise ValueError("joint limit solref must be positive and representable in FP32")
        return result


def tree_constraints(joints):
    """One record per joint, including legacy Stage axes with raw solref."""
    for row in joints:
        value = row[7][0] if row[7] else None
        yield value if isinstance(value, JointConstraint) else JointConstraint(limit_ref=value)


def compile_constraints(model, constraints):
    """Limit rows are indexed by joint, friction rows by DOF (including ball/free)."""
    n, nv = model["njnt"], model["nv"]
    refs = np.empty((n, 2))
    imps = np.empty((n, 5))
    friction_refs = np.empty((nv, 2))
    friction_imps = np.empty((nv, 5))
    starts = np.asarray(model["jnt_dofadr"], dtype=np.intp)
    for joint, spec in zip(range(n), constraints, strict=True):
        start = starts[joint]
        end = starts[joint + 1] if joint + 1 < n else nv
        refs[joint] = spec.reference(model["dof_invweight0"][start])
        imps[joint] = spec.limit_imp
        friction_refs[start:end] = spec.friction_ref
        friction_imps[start:end] = spec.friction_imp
    model.update(jnt_solref=refs, jnt_solimp=imps, dof_solref=friction_refs, dof_solimp=friction_imps)
