"""TYX storage for the published single-world PHYMEO particle model."""

from types import SimpleNamespace

import numpy as np

from ._compute import wp

PARTICLE_ACTIVE = 1


@wp.kernel
def _check_particle_frame(q: wp.array(dtype=wp.vec3), qd: wp.array(dtype=wp.vec3),
                          invalid: wp.array(dtype=wp.int32)):
    i = wp.tid()
    # Ordered comparisons reject both infinities and NaNs.
    for axis in range(3):
        if not (wp.abs(q[i][axis]) <= 3.4028234663852886e38 and
                wp.abs(qd[i][axis]) <= 3.4028234663852886e38):
            wp.atomic_max(invalid, 0, 1)


class ParticleFrame:
    """One device-resident particle frame, including independent constitutive history."""

    def __init__(self, model):
        self.particle_count = count = model.particle_count
        self.particle_q = wp.clone(model.particle_q)
        self.particle_qd = wp.clone(model.particle_qd)
        self.body_q = model.body_q
        self.body_qd = model.body_qd
        identity = np.tile(np.eye(3, dtype=np.float32), (count, 1, 1))
        self.mpm = SimpleNamespace(
            particle_qd_grad=wp.zeros(count, dtype=wp.mat33),
            particle_stress=wp.zeros(count, dtype=wp.mat33),
            particle_elastic_strain=wp.array(identity, dtype=wp.mat33),
            particle_transform=wp.array(identity, dtype=wp.mat33),
            particle_Jp=wp.ones(count, dtype=wp.float32),
        )


class ParticleBinding:
    """Upload one frozen particle layout and its static world collider to TYX."""

    def __init__(self, layout, masses, device, kinematic_meshes=()):
        from phymeo.sim._particles import MPM_MATERIAL_DEFAULTS

        self.device = wp.get_device(device)
        self.particle_count = count = len(masses)
        self.particle_max_velocity = 1.0e5
        with wp.ScopedDevice(self.device):
            self.particle_q = wp.array(layout.position, dtype=wp.vec3)
            self.particle_qd = wp.array(layout.velocity, dtype=wp.vec3)
            self.particle_radius = wp.array(layout.radii, dtype=wp.float32)
            self.particle_mass = wp.array(masses, dtype=wp.float32)
            self.particle_flags = wp.full(count, PARTICLE_ACTIVE, dtype=wp.int32)
            self.particle_world = wp.zeros(count, dtype=wp.int32)
            self.gravity = wp.array(layout.world_gravity, dtype=wp.vec3)
            material = {name: np.full(count, value, dtype=np.float32)
                        for name, value in MPM_MATERIAL_DEFAULTS.items()}
            for particle, params in getattr(layout, "mpm_parameters", ()):
                for name, value in params:
                    material[name][particle] = value
            self.mpm = SimpleNamespace(**{name: wp.array(values, dtype=wp.float32)
                                          for name, values in material.items()})
            self.kinematic_meshes = []
            poses = []
            for vertices, triangles, pose in kinematic_meshes:
                vertices = np.asarray(vertices, np.float32)
                triangles = np.asarray(triangles)
                pose = np.asarray(pose, np.float32)
                if (vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all()
                        or triangles.ndim != 2 or triangles.shape[1] != 3 or not len(triangles)
                        or triangles.dtype.kind not in "iu" or np.any(triangles < 0)
                        or np.any(triangles >= len(vertices)) or len(vertices) > np.iinfo(np.int32).max):
                    raise ValueError("invalid MPM kinematic triangle mesh")
                if pose.shape != (7,) or not np.isfinite(pose).all() or not np.isclose(np.linalg.norm(pose[3:]), 1):
                    raise ValueError("kinematic mesh pose requires finite xyz and a unit xyzw quaternion")
                points = wp.array(vertices, dtype=wp.vec3)
                indices = wp.array(np.asarray(triangles, np.int32).reshape(-1), dtype=wp.int32)
                self.kinematic_meshes.append(wp.Mesh(points, indices, wp.zeros_like(points)))
                poses.append(pose)
            n = len(poses)
            self.body_com = wp.zeros(n, dtype=wp.vec3)
            self.body_mass = wp.zeros(n, dtype=wp.float32)
            self.body_inv_inertia = wp.zeros(n, dtype=wp.mat33)
            self.body_q = (wp.array(np.asarray(poses, np.float32), dtype=wp.transform)
                           if n else wp.empty(0, dtype=wp.transform))
            self.body_qd = wp.zeros(n, dtype=wp.spatial_vector)
            self.ground = None
            height = layout.ground_heights[0]
            if height is not None:
                # Match the 1000 m square used by the reference MPM plane rasterizer.
                points = wp.array([(-500, -500, height), (500, -500, height),
                                   (500, 500, height), (-500, 500, height)], dtype=wp.vec3)
                indices = wp.array([0, 1, 2, 0, 2, 3], dtype=wp.int32)
                self.ground = wp.Mesh(points, indices, wp.zeros_like(points))
            self.ground_friction = float(layout.contact_materials[0][0])

    def state(self):
        with wp.ScopedDevice(self.device):
            return ParticleFrame(self)
