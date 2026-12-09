"""Preparation and readback of homogeneous PhyCore model parameters."""

from dataclasses import replace

import numpy as np

from ..dynamics.rotation import quaternion_matrix


def update_articulated_body_inertia(runtime, body_id, *, mass=None, diag_inertia=None):
    """Cold edit of a fixed-base scalar articulation and its derived constants."""
    from ..builders.scalar_phycore import ScalarCompilation
    from ._phycore_drive_parameters import _armature_edits, _model_journal, parameters

    runtime._require_idle()
    compilation = runtime._compilation
    if not isinstance(compilation, ScalarCompilation) or compilation.has_free_root:
        raise NotImplementedError("Body inertia edits require a fixed-base scalar articulation")
    if type(body_id) is not int or not 1 < body_id < compilation.free_start:
        raise ValueError("Body inertia edits require an articulated link with positive mass")
    if mass is None and diag_inertia is None:
        raise ValueError("Body inertia edits require a mass or diagonal inertia")

    index = body_id - 1
    compiled_model = compilation.model
    if compilation.extended:
        body = compiled_model.bodies[index]
        old_mass, old_inertia = body.mass, body.inertia
    else:
        old_mass = compiled_model.mass[index - 1]
        old_inertia = compiled_model.inertia_diagonal[index - 1]
    if old_mass <= 0 or min(old_inertia) <= 0:
        raise ValueError("Body inertia edits require an articulated link with positive inertia")
    mass = old_mass if mass is None else float(mass)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        inertia = np.asarray(
            diag_inertia if diag_inertia is not None else np.asarray(old_inertia) * (mass / old_mass),
            dtype=np.float64,
        )
        fp32 = np.asarray([mass, *inertia], dtype=np.float32) if inertia.shape == (3,) else None
    if fp32 is None or not np.isfinite(fp32).all() or np.any(fp32 <= 0.0):
        raise ValueError("Body mass and three moments must be positive finite FP32 values")
    if 2.0 * inertia.max() > inertia.sum() + 8.0 * np.spacing(inertia.max()):
        raise ValueError("Body inertia violates the physical triangle inequality")
    frame = (0.0, 0.0, 0.0, 1.0)
    if compilation.extended:
        if diag_inertia is None:
            frame = body.inertia_frame
        updated_body = replace(body, mass=mass, inertia=tuple(inertia), inertia_frame=frame)
        bodies = (*compiled_model.bodies[:index], updated_body, *compiled_model.bodies[index + 1:])
        compiled_model = replace(compiled_model, bodies=bodies)
    else:
        masses = compiled_model.mass.copy()
        moments = compiled_model.inertia_diagonal.copy()
        masses[index - 1] = mass
        moments[index - 1] = inertia
        compiled_model = replace(compiled_model, mass=masses, inertia_diagonal=moments)
    proposed = replace(compilation, model=compiled_model)

    model = runtime._model
    masses = model.body_mass.view(runtime._tx.f32).flatten().numpy().astype(np.float64)
    masses[body_id] = mass
    parents = model.body_parentid.numpy().reshape(-1)
    for index in range(model.nbody - 1, 0, -1):
        masses[parents[index]] += masses[index]
    rotation = quaternion_matrix(np.asarray([frame]))[0]
    tensor = (rotation * inertia) @ rotation.T
    journal = _armature_edits(runtime, parameters(runtime), compilation=proposed)
    journal.extend(_model_journal(runtime, (
        (model.body_mass, body_id, [mass]),
        (model.body_inertia, 3 * body_id, inertia),
        (model.body_iquat, 4 * body_id, (frame[3], *frame[:3])),
        (model.body_subtreemass, 0, masses),
        (runtime._body_parameters.arrays["model_body_inertia"], 9 * body_id, tensor),
    )))
    try:
        for array, _, values in journal:
            array.assign(values)
        with runtime._synchronous_execution() as ticket:
            runtime.enqueue_update(ticket, refresh_state=True)
    except Exception:
        try:
            for array, old, _ in journal:
                array.assign(old)
        except Exception as rollback:
            runtime._closing = True
            raise RuntimeError("Body inertia update failed and rollback also failed; close required") from rollback
        raise
    runtime._compilation = proposed


def prepare_contact_inverse_weights(cpu, model, stream):
    """Apply the GPU reference-weight regularization to imported CPU constants."""
    import mujoco
    import tyx as tx

    weights = np.asarray(cpu.body_invweight0, dtype=np.float32)
    moving = cpu.body_weldid != 0
    translation, rotation = weights.T
    min_value = mujoco.mjMINVAL
    use_rotation = moving & (translation < min_value) & (rotation > min_value)
    use_translation = moving & (rotation < min_value) & (translation > min_value)
    if use_rotation.any() or use_translation.any():
        # Match the frontend set_const_0 fallback for a vanishing component
        # without overwriting unrelated constants (e.g. actuator damping).
        weights[use_rotation, 0] = rotation[use_rotation]
        weights[use_translation, 1] = translation[use_translation]
        target = model.body_invweight0.view(tx.f32)
        target.assign(weights.reshape(target.shape), stream=stream)


class PreparedBodyParameters:
    def __init__(self, model, principal_inertia, inertia_rotation_wxyz, device):
        import tyx as tx

        self.arrays = {
            'model_body_mass': model.body_mass.view(tx.f32),
            'model_body_com': model.body_ipos.view(tx.f32),
        }
        # The solver stores principal moments and an inertia frame. Consumers
        # need the full COM tensor in body axes, compiled once for this model.
        rotation = quaternion_matrix(inertia_rotation_wxyz[:, [1, 2, 3, 0]])
        self._initial = np.asarray(
            (rotation * principal_inertia[:, None, :]) @ rotation.transpose(0, 2, 1),
            np.float32,
        ).reshape(1, len(principal_inertia), 9)
        self.arrays['model_body_inertia'] = tx.empty(self._initial.shape, tx.f32, device=device)

    def prepare(self, stream):
        self.arrays['model_body_inertia'].assign(self._initial, stream=stream)

    @property
    def allocated_bytes(self):
        return self.arrays['model_body_inertia'].size * 4
