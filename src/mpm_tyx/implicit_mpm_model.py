# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Implicit MPM model."""

import math
from typing import TYPE_CHECKING

import numpy as np
from ._compute import wp

from ._particles import ParticleBinding

from .rasterized_collisions import Collider

__all__ = ["ImplicitMPMModel"]

if TYPE_CHECKING:
    from .solver_implicit_mpm import SolverImplicitMPM

_INFINITY = wp.constant(1.0e12)
"""Value above which quantities are considered infinite"""

_EPSILON = wp.constant(1.0 / _INFINITY)
"""Value below which quantities are considered zero"""

_DEFAULT_PROJECTION_THRESHOLD = 0.01
"""Default threshold for projection outside of collider, as a fraction of the voxel size"""

_DEFAULT_THICKNESS = 0.01
"""Default thickness for colliders, as a fraction of the voxel size"""
_DEFAULT_FRICTION = 0.5
"""Default friction coefficient for colliders"""
_DEFAULT_ADHESION = 0.0
"""Default adhesion coefficient for colliders (Pa)"""


def _reuse_or_allocate(arr: wp.array | None, num_particles: int, dtype=float) -> wp.array:
    """Return ``arr`` if it is already sized for ``num_particles``, else allocate a fresh buffer."""
    if arr is not None and arr.shape == (num_particles,):
        return arr
    return wp.empty(num_particles, dtype=dtype)


def _particle_parameter(
    num_particles, model_value: float | wp.array | None = None, default_value=None, model_scale: wp.array | None = None
):
    """Helper function to create a particle-wise parameter array, taking defaults either from the model
    or the global options."""

    if model_value is None:
        return wp.full(num_particles, default_value, dtype=float)
    elif isinstance(model_value, wp.array):
        if model_value.shape[0] != num_particles:
            raise ValueError(f"Model value array must have {num_particles} elements")

        return model_value if model_scale is None else model_value * model_scale
    else:
        return wp.full(num_particles, model_value, dtype=float) if model_scale is None else model_value * model_scale


@wp.kernel
def _compute_particle_volume_density(
    particle_radius: wp.array[float],
    particle_mass: wp.array[float],
    particle_volume: wp.array[float],
    particle_density: wp.array[float],
):
    i = wp.tid()
    r = particle_radius[i]
    v = 8.0 * r * r * r
    particle_volume[i] = v
    particle_density[i] = particle_mass[i] / v


@wp.struct
class MaterialParameters:
    """Convenience struct for passing material parameters to kernels."""

    young_modulus: wp.array[float]
    """Young's modulus for the material."""
    poisson_ratio: wp.array[float]
    """Poisson's ratio for the material."""
    damping: wp.array[float]
    """Damping for the material."""

    friction: wp.array[float]
    """Friction for the material."""
    yield_pressure: wp.array[float]
    """Yield pressure for the material."""
    tensile_yield_ratio: wp.array[float]
    """Tensile yield ratio for the material."""
    yield_stress: wp.array[float]
    """Yield stress for the material."""
    viscosity: wp.array[float]
    """Viscosity for the material."""

    hardening: wp.array[float]
    """Hardening for the material."""
    hardening_rate: wp.array[float]
    """Hardening rate for the material."""
    softening_rate: wp.array[float]
    """Softening rate for the material."""
    dilatancy: wp.array[float]
    """Dilatancy for the material."""


class ImplicitMPMModel:
    """Wrapper augmenting a particle binding with implicit MPM data and setup.

    Holds particle material parameters, collider parameters, and convenience
    arrays derived from the wrapped ``model`` and ``SolverImplicitMPM.Config``.
    Consumed by ``SolverImplicitMPM`` during time stepping.

    Args:
        model: The base particle model to augment.
        options: Options controlling particle and collider defaults.
    """

    def __init__(self, model: ParticleBinding, options: "SolverImplicitMPM.Config"):
        self.model = model
        self._options = options

        # Global options from SolverImplicitMPM.Config
        self.voxel_size = float(options.voxel_size)
        """Size of the grid voxels"""

        self.critical_fraction = float(options.critical_fraction)
        """Maximum fraction of the grid volume that can be occupied by particles"""

        self.air_drag = float(options.air_drag)
        """Drag for the background air"""

        self.collider = Collider()
        """Collider struct"""

        self.material_parameters = MaterialParameters()
        """Material parameters struct"""

        self.collider_body_mass = None
        self.collider_body_inv_inertia = None
        self.collider_body_q = None

        self.notify_particle_material_changed()
        self.setup_collider()

    def notify_particle_material_changed(self):
        """Rebind per-particle material arrays and refresh derived state.

        Called once during ``__init__`` and whenever particle counts, masses,
        radii, or any ``model.mpm.*`` material array are reassigned. Binds
        references from the ``model.mpm.*`` namespace into
        ``self.material_parameters``, then recomputes:

        - ``particle_radius``, ``particle_volume``, and ``particle_density``,
          from ``model.particle_radius`` and ``model.particle_mass``.
        - Cached extrema (``min_young_modulus``, ``max_hardening``) and feature
          flags (``has_viscosity``, ``has_dilatancy``) used to toggle code
          paths without rescanning every step.
        """
        model = self.model

        self.material_parameters.young_modulus = model.mpm.young_modulus
        self.material_parameters.poisson_ratio = model.mpm.poisson_ratio
        self.material_parameters.damping = model.mpm.damping
        self.material_parameters.friction = model.mpm.friction
        self.material_parameters.yield_pressure = model.mpm.yield_pressure
        self.material_parameters.tensile_yield_ratio = model.mpm.tensile_yield_ratio
        self.material_parameters.yield_stress = model.mpm.yield_stress
        self.material_parameters.hardening = model.mpm.hardening
        self.material_parameters.hardening_rate = model.mpm.hardening_rate
        self.material_parameters.softening_rate = model.mpm.softening_rate
        self.material_parameters.dilatancy = model.mpm.dilatancy
        self.material_parameters.viscosity = model.mpm.viscosity

        self.min_young_modulus = float(np.min(self.material_parameters.young_modulus.numpy()))
        self.max_hardening = float(np.max(self.material_parameters.hardening.numpy()))
        self.has_viscosity = bool(np.any(self.material_parameters.viscosity.numpy() > 0))
        self.has_dilatancy = bool(np.any(self.material_parameters.dilatancy.numpy() > 0))

        # Recompute particle volume and density from available particle data.
        # Assume that particles represent a cuboid volume of space, i.e., V = 8 r**3
        # (particles are typically laid out in a grid, and represent a uniform material).
        with wp.ScopedDevice(model.device):
            num_particles = model.particle_q.shape[0]
            self.particle_radius = _particle_parameter(num_particles, model.particle_radius)
            self.particle_volume = _reuse_or_allocate(getattr(self, "particle_volume", None), num_particles)
            self.particle_density = _reuse_or_allocate(getattr(self, "particle_density", None), num_particles)
            wp.launch(
                _compute_particle_volume_density,
                dim=num_particles,
                inputs=[self.particle_radius, model.particle_mass],
                outputs=[self.particle_volume, self.particle_density],
            )
            # One material-density scale per single-world binding, never a step-time readback.
            self.max_density = float(np.max(self.particle_density.numpy(), initial=0.0))

    def notify_collider_changed(self):
        """Refresh cached extrema for collider parameters.

        Tracks the minimum collider mass to determine whether compliant
        colliders are present and to enable/disable related computations.
        """
        body_ids = self.collider.collider_body_index.numpy()
        body_mass = self.collider_body_mass.numpy()
        dynamic_body_ids = body_ids[body_ids >= 0]
        dynamic_body_ids = dynamic_body_ids[body_mass[dynamic_body_ids] > 0.0]
        dynamic_body_masses = body_mass[dynamic_body_ids]

        self.min_collider_mass = np.min(dynamic_body_masses, initial=np.inf)
        self.collider.query_max_dist = self.voxel_size * math.sqrt(3.0)
        self.collider_body_count = int(np.max(body_ids + 1, initial=0))

    def setup_collider(
        self,
        collider_meshes: list[wp.Mesh] | None = None,
        collider_body_ids: list[int] | None = None,
        collider_thicknesses: list[float] | None = None,
        collider_friction: list[float] | None = None,
        collider_adhesion: list[float] | None = None,
        collider_projection_threshold: list[float] | None = None,
        model: ParticleBinding | None = None,
        body_com: wp.array | None = None,
        body_mass: wp.array | None = None,
        body_inv_inertia: wp.array | None = None,
        body_q: wp.array | None = None,
    ):
        """Initialize collider parameters and defaults from inputs.

        Populates the ``Collider`` struct with meshes, body mapping, and per-material
        properties (thickness, friction, adhesion, projection threshold).

        By default, this will setup collisions against all collision shapes in the model with flag `newton.ShapeFlag.COLLIDE_PARTICLES`.
        Rigid body colliders will be treated as kinematic if their mass is zero; for all model bodies to be treated as kinematic,
        pass ``body_mass=wp.zeros_like(model.body_mass)``.

        For any collider index `i`, only one of ``collider_meshes[i]`` and ``collider_body_ids`` may not be `None`.
        If material properties are not provided for a collider, but a body index is provided,
        the material will be read from the body shape material attributes on the model.

        Args:
            collider_meshes: Warp triangular meshes used as colliders.
            collider_body_ids: For dynamic colliders, per-mesh body ids.
            collider_thicknesses: Per-mesh signed distance offsets (m).
            collider_friction: Per-mesh Coulomb friction coefficients.
            collider_adhesion: Per-mesh adhesion (Pa).
            collider_projection_threshold: Per-mesh projection threshold, i.e. how far below the surface the
              particle may be before it is projected out. (m)
            model: The model to read collider properties from. Default to self.model.
            body_com: For dynamic colliders, per-body center of mass. Default to model.body_com.
            body_mass: For dynamic colliders, per-body mass. Default to model.body_mass.
            body_inv_inertia: For dynamic colliders, per-body inverse inertia. Default to model.body_inv_inertia.
            body_q: For dynamic colliders, per-body initial transform. Default to model.body_q.
        """

        if model is None:
            model = self.model

        native_kinematic = False
        if isinstance(model, ParticleBinding):
            if collider_body_ids is not None and any(i is not None for i in collider_body_ids):
                raise ValueError("particle worlds support static mesh colliders")
            if collider_meshes is None:
                collider_meshes = [] if model.ground is None else [model.ground]
                collider_meshes.extend(model.kinematic_meshes)
                native_kinematic = bool(model.kinematic_meshes)
                collider_thicknesses = [0.0] * len(collider_meshes)
                collider_friction = [model.ground_friction] * len(collider_meshes)
        else:
            from ._newton_shapes import (
                _create_body_collider_mesh, _get_body_collision_shapes, _get_shape_collision_materials,
            )

        if collider_body_ids is None:
            if collider_meshes is None:
                collider_body_ids = [
                    body_id
                    for body_id in range(-1, model.body_count)
                    if len(_get_body_collision_shapes(model, body_id)) > 0
                ]
            else:
                collider_body_ids = [None] * len(collider_meshes)
        if collider_meshes is None:
            collider_meshes = [None] * len(collider_body_ids)

        for collider_id, (mesh, body_id) in enumerate(zip(collider_meshes, collider_body_ids, strict=True)):
            if mesh is None:
                if body_id is None:
                    raise ValueError(
                        f"Either a mesh or a body_id must be provided for each collider; collider {collider_id} is missing both"
                    )
            elif body_id is not None:
                raise ValueError(
                    f"Either a mesh or a body_id must be provided for each collider; collider {collider_id} provides both"
                )

        collider_count = len(collider_body_ids)

        if collider_thicknesses is None:
            collider_thicknesses = [None] * collider_count
        if collider_projection_threshold is None:
            collider_projection_threshold = [None] * collider_count
        if collider_friction is None:
            collider_friction = [None] * collider_count
        if collider_adhesion is None:
            collider_adhesion = [None] * collider_count

        assert len(collider_body_ids) == len(collider_thicknesses)
        assert len(collider_body_ids) == len(collider_projection_threshold)
        assert len(collider_body_ids) == len(collider_friction)
        assert len(collider_body_ids) == len(collider_adhesion)

        if body_com is None:
            body_com = model.body_com
        if body_mass is None:
            body_mass = model.body_mass
        if body_inv_inertia is None:
            body_inv_inertia = model.body_inv_inertia
        if body_q is None:
            body_q = model.body_q

        # count materials and shapes
        material_count = 1  # default material
        body_shapes = {}
        collider_material_ids = []
        for body_id in collider_body_ids:
            if body_id is not None:
                shapes = _get_body_collision_shapes(model, body_id)
                if len(shapes) == 0:
                    raise ValueError(f"Body {body_id} has no collision shapes")

                body_shapes[body_id] = shapes
                collider_material_ids.append(list(range(material_count, material_count + len(shapes))))
                material_count += len(shapes)
            else:
                collider_material_ids.append([material_count])
                material_count += 1

        # assign material values
        material_thickness = [_DEFAULT_THICKNESS * self.voxel_size] * material_count
        material_friction = [_DEFAULT_FRICTION] * material_count
        material_adhesion = [_DEFAULT_ADHESION] * material_count
        material_projection_threshold = [_DEFAULT_PROJECTION_THRESHOLD * self.voxel_size] * material_count

        def assign_material(
            material_id: int,
            thickness: float | None = None,
            friction: float | None = None,
            adhesion: float | None = None,
            projection_threshold: float | None = None,
        ):
            if thickness is not None:
                material_thickness[material_id] = thickness
            if friction is not None:
                material_friction[material_id] = friction
            if adhesion is not None:
                material_adhesion[material_id] = adhesion
            if projection_threshold is not None:
                material_projection_threshold[material_id] = projection_threshold

        def assign_collider_material(material_id: int, collider_id: int):
            assign_material(
                material_id,
                collider_thicknesses[collider_id],
                collider_friction[collider_id],
                collider_adhesion[collider_id],
                collider_projection_threshold[collider_id],
            )

        for collider_id, body_id in enumerate(collider_body_ids):
            if body_id is not None:
                for material_id, shape_margin, shape_friction in zip(
                    collider_material_ids[collider_id],
                    *_get_shape_collision_materials(model, body_shapes[body_id]),
                    strict=True,
                ):
                    # use material from shapes as default
                    assign_material(material_id, thickness=shape_margin, friction=shape_friction)
                    # override with user-provided material
                    assign_collider_material(material_id, collider_id)
            else:
                # user-provided collider, single material
                assign_collider_material(collider_material_ids[collider_id][0], collider_id)

        collider_max_thickness = [
            max((material_thickness[material_id] for material_id in collider_material_ids[collider_id]), default=0.0)
            for collider_id in range(collider_count)
        ]

        # Create device arrays
        with wp.ScopedDevice(self.model.device):
            # Create collider meshes from bodies if necessary
            face_material_ids = [[]]
            for collider_id in range(collider_count):
                body_index = collider_body_ids[collider_id]

                if body_index is None:
                    # Set body index to -1 to indicate a static collider
                    # This may not correspond to the model's body -1, but as far as the collision kernels
                    # are concerned, it does not matter.

                    collider_body_ids[collider_id] = -1
                    material_id = collider_material_ids[collider_id][0]
                    face_count = collider_meshes[collider_id].indices.shape[0] // 3
                    mesh_face_material_ids = np.full(face_count, material_id, dtype=int)
                else:
                    collider_meshes[collider_id], mesh_face_material_ids = _create_body_collider_mesh(
                        model, body_shapes[body_index], collider_material_ids[collider_id]
                    )

                face_material_ids.append(mesh_face_material_ids)

            if native_kinematic:
                collider_body_ids[-len(model.kinematic_meshes):] = range(len(model.kinematic_meshes))
            self.collider.collider_body_index = wp.array(collider_body_ids, dtype=int)
            self.collider.collider_mesh = wp.array([collider.id for collider in collider_meshes], dtype=wp.uint64)
            self.collider.collider_max_thickness = wp.array(collider_max_thickness, dtype=float)

            self.collider.face_material_index = wp.array(np.concatenate(face_material_ids), dtype=int)

            self.collider.material_thickness = wp.array(material_thickness, dtype=float)
            self.collider.material_friction = wp.array(material_friction, dtype=float)
            self.collider.material_adhesion = wp.array(material_adhesion, dtype=float)
            self.collider.material_projection_threshold = wp.array(material_projection_threshold, dtype=float)

        self.collider.body_com = body_com
        self.collider_body_mass = body_mass
        self.collider_body_inv_inertia = body_inv_inertia
        self.collider_body_q = body_q
        self._collider_meshes = collider_meshes  # Keep a ref so that meshes are not garbage collected

        self.notify_collider_changed()

    @property
    def has_compliant_particles(self):
        return self.min_young_modulus < _INFINITY

    @property
    def has_hardening(self):
        return self.max_hardening > 0.0

    @property
    def has_compliant_colliders(self):
        return self.min_collider_mass < _INFINITY
