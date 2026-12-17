"""Bind selected rigid collision surfaces to resident MPM transforms."""

import numpy as np

from ..geometry.kinematic_mesh import collider_triangles


class _RigidBoundary:
    """Map each collision surface to its native body once, including fixed links."""

    def __init__(self, template, batch, names, up_axis):
        import tyx as tx

        from ..backends._phycore_mpm import gather_colliders

        if (not isinstance(names, (list, tuple)) or not names
                or any(not isinstance(n, str) or not n for n in names) or len(set(names)) != len(names)):
            raise ValueError("collider_bodies must contain distinct body names")
        if up_axis not in ("y", "z"):
            raise ValueError("rigid MPM supports y-up or z-up rigid coordinates")
        storage = batch.storage_binding()
        if not {"body_position", "body_rotation_wxyz"} <= set(storage.fields):
            raise ValueError("enable body_observations in SolverPhyCore execution_options")
        bodies = dict(template.body_bindings)
        selected = set(names)
        surfaces = [s for s in template.compile_ray_scene().surfaces if s.body in selected]
        if not selected <= bodies.keys() or selected != {s.body for s in surfaces}:
            raise ValueError("every MPM collider body must have compiled collision geometry")
        # ParticleBinding allocates transforms with a valid placeholder. Before
        # history is initialized, seed them from the committed rigid endpoint.
        self.meshes = tuple((*collider_triangles(s), (0, 0, 0, 0, 0, 0, 1)) for s in surfaces)
        self._indices = tx.Array(np.array([bodies[s.body] for s in surfaces], np.int32), device=storage.device)
        self._inputs = tuple(
            (storage.borrow("body_position", bank).flatten(),
             storage.borrow("body_rotation_wxyz", bank).flatten())
            for bank in (0, 1)
        )
        self._gather = gather_colliders
        self._y_up = int(up_axis == "y")
        self._batch = batch

    def initialize(self, target):
        import tyx as tx

        self._poses = target.view(tx.f32, shape=(len(self.meshes) * 7,))
        self.transfer(self._batch.active_bank)

    def transfer(self, bank):
        import tyx as tx

        # complete_execution has validated the rigid stream. Produce the poses
        # on MPM's current stream, before its dense graph waits on that stream.
        self._gather(*self._inputs[bank], self._indices, self._y_up, 0.7071067811865476, self._poses,
                     mode="cuda", stream=tx.get_stream(self._poses.device))
