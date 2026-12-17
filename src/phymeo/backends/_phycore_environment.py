"""Bind and access compiled PhyCore environment arrays on their owning device."""

import numpy as np

from ..builders.phycore_options import _FLOAT_OPTIONS, _VECTOR_OPTIONS


def bind_world_gravity(model, compilation, nworld):
    import tyx as tx

    rows = compilation.world_gravity
    if rows and len(rows) != nworld:
        raise ValueError("world gravity rows must match nworld")
    owner = model.opt.gravity
    values = np.asarray(rows, dtype=np.float32) if rows else np.tile(compilation.gravity, (nworld, 1))
    model.opt.gravity = tx.Array(values.astype(np.float32, copy=False), dtype=owner.dtype,
                                device=owner.device)


def access_gravity(model, indices, rows, *, stream, mark_rollback_failed):
    owner = model.opt.gravity
    current = owner.numpy(stream=stream).reshape(-1, 3)
    if not indices:
        return current
    target = current.copy()
    target[indices] = rows
    if not np.isfinite(target).all():
        raise ValueError("world gravity requires finite float32 values")
    try:
        owner.assign(target, stream=stream)
        return owner.numpy(stream=stream).reshape(-1, 3)
    except Exception as error:
        try:
            owner.assign(current, stream=stream)
            owner.numpy(stream=stream)
        except Exception as rollback_error:
            mark_rollback_failed()
            error.add_note(f"Gravity rollback failed: {rollback_error}")
        raise


def _bind_array_option(opt, name, value, nworld):
    import tyx as tx

    values = np.atleast_1d(value)
    if name in _VECTOR_OPTIONS:
        values = values.reshape(-1, 3)
    if len(values) not in (1, nworld):
        raise ValueError(f"{name} rows must broadcast or match nworld")
    field = "impratio_invsqrt" if name == "impratio" else name
    if name == "impratio":
        values = 1. / np.sqrt(values)
    owner = getattr(opt, field)
    setattr(opt, field, tx.Array(values.astype(np.float32), dtype=owner.dtype, device=owner.device))


def bind_solver_options(model, options, *, cpu=False):
    from mujoco_tyx._src.types import ConeType, DisableBit, SolverType

    if cpu:
        model.opt.solver = int(SolverType.CG)
        model.opt.ls_parallel = True

    opt = model.opt
    for name, value in options:
        if name == "solver":
            opt.solver = int(SolverType[value.upper()])
        elif name == "cone":
            opt.cone = int(ConeType[value.upper()])
        elif name == "jacobian":
            if type(model).__module__ == "phymeo._multibody._src.types":
                from .._multibody import primitive
            else:
                from phycore_tyx import primitive

            coupled = getattr(model, "_cross_branch_armature", None) is not None
            requires_dense = coupled and getattr(primitive, "SPARSE_TENDON_ARMATURE_INPUT_CONTRACT", None) != 1
            if requires_dense and value == "sparse":
                raise ValueError("cross-branch tendon armature requires a dense Jacobian")
            sparse = value == "sparse" or (value == "auto" and model.nv > 32 and not requires_dense)
            if sparse and getattr(primitive, "SPARSE_JACOBIAN_INPUT_CONTRACT", None) != 1:
                raise NotImplementedError("PhyCore sparse Jacobian input contract v1 is required")
            model.is_sparse = sparse
        elif name == "disable_contacts":
            bit = int(DisableBit.CONTACT)
            opt.disableflags = (opt.disableflags | bit) if value else (opt.disableflags & ~bit)
        elif name == "enable_multiccd":
            bit = int(DisableBit.MULTICCD)
            opt.disableflags = (opt.disableflags & ~bit) if value else (opt.disableflags | bit)
        elif name in _FLOAT_OPTIONS or name in _VECTOR_OPTIONS:
            _bind_array_option(opt, name, value, opt.gravity.shape[0])
        else:
            setattr(opt, name, value)
    if opt.ls_parallel and opt.ls_iterations == 0:
        raise ValueError("parallel line search requires positive ls_iterations")
    if any(name in {"density", "viscosity"} and np.any(value) for name, value in options):
        model.has_fluid = True


def jacobian_layout(model):
    return "sparse" if model.is_sparse else "dense"


def solver_options_readback(model, options, *, stream=None):
    from mujoco_tyx._src.types import ConeType, DisableBit, SolverType

    opt = model.opt
    # Jacobian storage is selected during compilation even when the option is omitted.
    result = {"jacobian": jacobian_layout(model)}
    for name, requested in options:
        if name == "jacobian":
            continue
        if name == "solver":
            result[name] = SolverType(opt.solver).name.lower()
        elif name == "cone":
            result[name] = ConeType(opt.cone).name.lower()
        elif name == "disable_contacts":
            result[name] = bool(opt.disableflags & DisableBit.CONTACT)
        elif name == "enable_multiccd":
            result[name] = not bool(opt.disableflags & DisableBit.MULTICCD)
        elif name in _FLOAT_OPTIONS or name in _VECTOR_OPTIONS:
            field = "impratio_invsqrt" if name == "impratio" else name
            values = getattr(opt, field).numpy(stream=stream)
            if name == "impratio":
                values = 1. / values.astype(np.float64)**2
            if name in _VECTOR_OPTIONS:
                values = values.reshape(-1, 3)
                result[name] = values.tolist() if isinstance(requested[0], tuple) else values[0].tolist()
            else:
                result[name] = values.tolist() if isinstance(requested, tuple) else float(values[0])
        else:
            result[name] = getattr(opt, name)
    return result
