"""Independent TYX solves with one all-world particle-state commit."""

from contextlib import ExitStack
from dataclasses import dataclass, replace

import numpy as np

from ..backends._particle_contact_plan import ParticleContactPlan
from ..backends._particle_iteration import _TyxParticleIteration
from ..constraints.distance import DistanceConstraints
from ..core.capabilities import ProblemSignature
from ..core.model import ParticleModel
from ..core.particle_contact import ParticleStepResult
from ..core.result import StepReport
from ..core.state import ParticleState, StepInputs
from ..core.validation import validate_step


@dataclass
class _World:
    key: int
    ids: np.ndarray
    model: ParticleModel
    backend: _TyxParticleIteration


def _can_pack(keys, layout, meshes):
    if (len(keys) < 2 or len(meshes) != len(keys) or len(layout.constraints.indices)
            or layout.rigid_spheres or np.any(layout.radii) or len(set(layout.world_gravity)) != 1
            or any(h is not None for h in layout.ground_heights)):
        return False
    stride = len(layout.world_indices[0])
    counts = set()
    for i, key in enumerate(keys):
        if len(meshes[key]) != 1 or tuple(layout.world_indices[i]) != tuple(range(i*stride, (i+1)*stride)):
            return False
        m = meshes[key][0]
        if m.self_contact_distance or m.contact_distance or len(m.rest) != stride:
            return False
        counts.add(len(m.elements)+len(m.hinges))
    # One reduction lane per world. Keep large meshes on the striped reduction.
    return len(counts) == 1 and max(counts) <= 512 and stride <= 1024


class ParticleWorlds:
    def __init__(self, scene, layout, *, backend_type, element_options=None, **options):
        if scene.device not in ("cpu", "cuda", "cuda:0"):
            raise ValueError("particle solver requires cpu or cuda:0")
        mode = "cpu_llvm" if scene.device == "cpu" else "cuda"
        family = "elastic" if getattr(layout, "meshes", ()) else "xpbd"
        element_options = element_options or {}
        material = element_options.get("tet_material", "stvk")
        if material != "stvk":
            family += f"-{material}"
        self._signature = ProblemSignature(semantics=f"particle-worlds-{family}:{scene.fingerprint}")
        self._worlds = []
        edges = layout.constraints
        # Edges cannot span worlds. Map global state indices to local row numbers once.
        local_ids = np.empty(layout.model.particle_count, dtype=np.int64)
        slots = np.empty_like(local_ids)
        for slot, indices in enumerate(layout.world_indices):
            ids = np.asarray(indices, dtype=np.int64)
            local_ids[ids] = np.arange(len(ids))
            slots[ids] = slot
        edge_slots = slots[edges.indices[:, 0]]
        grouped = [[] for _ in scene.world_keys]
        for edge, slot in enumerate(edge_slots):
            grouped[slot].append(edge)
        meshes_by_key = {}
        for mesh in getattr(layout, "meshes", ()):
            meshes_by_key.setdefault(mesh.world, []).append(mesh)
        spheres_by_key = {s.world: s for s in getattr(layout, "rigid_spheres", ())}
        self._packed = False
        with ExitStack() as pending:
            if _can_pack(scene.world_keys, layout, meshes_by_key):
                ids = np.arange(layout.model.particle_count)
                plan = ParticleContactPlan(scene.world_keys[0], ids, layout.radii, None,
                                           layout.contact_materials[0])
                meshes = [meshes_by_key[k][0] for k in scene.world_keys]
                elastic = backend_type.prepare_elements(meshes, ids, plan, **element_options)
                combined = ParticleModel(layout.model.inverse_mass, np.asarray(layout.world_gravity[0], np.float32))
                backend = pending.enter_context(backend_type(
                    edges, mode=mode, _contacts=plan, _elastic=elastic, _signature=self._signature,
                    _packed_keys=scene.world_keys, **options))
                self._packed = True
                self._worlds.append(_World(scene.world_keys[0], ids, combined, backend))
                self._resources = pending.pop_all()
                return

            for slot, key in enumerate(scene.world_keys):
                ids = np.asarray(layout.world_indices[slot], dtype=np.int64)
                if not ids.size:
                    continue
                take = np.asarray(grouped[slot], dtype=np.int64)
                constraints = DistanceConstraints(local_ids[edges.indices[take]],
                                                  edges.rest_length[take], edges.compliance[take])
                height = layout.ground_heights[slot]
                gravity = np.asarray(layout.world_gravity[slot], dtype=np.float32)
                model = ParticleModel(layout.model.inverse_mass[ids], gravity)
                elastic = surface = None
                meshes = meshes_by_key.get(key, ())
                if options.get("cuda_graph") and not meshes:
                    raise ValueError("each populated world needs an elastic mesh for cuda_graph")
                sphere = spheres_by_key.get(key)
                floor_sphere = (int(local_ids[sphere.index]), sphere.radius) if sphere else None
                plan = ParticleContactPlan(key, ids, layout.radii[ids], height,
                                           layout.contact_materials[slot], floor_sphere=floor_sphere)
                if sphere or any(m.self_contact_distance or m.contact_distance for m in meshes):
                    from ..backends._mesh_contacts import MeshContactPlan

                    if plan.has_spheres or len(take):
                        raise ValueError("mesh contacts cannot be combined with distance or particle contacts")
                    surface = MeshContactPlan(plan, meshes, local_ids, floor_sphere, model.inverse_mass)
                if meshes:
                    elastic = backend_type.prepare_elements(meshes, local_ids, plan, **element_options)
                backend = pending.enter_context(backend_type(
                    constraints, mode=mode, _contacts=plan, _elastic=elastic, _surface=surface, _signature=self._signature, **options
                ))
                self._worlds.append(_World(key, ids, model, backend))
            self._resources = pending.pop_all()

    @property
    def capabilities(self):
        features = frozenset.union(*(world.backend.capabilities.features for world in self._worlds))
        return replace(self._worlds[0].backend.capabilities, features=features)

    def rest_frequency(self, position):
        """VBD subdivision uses the most restrictive vertex across all worlds."""
        return max(world.backend._elastic.rest_frequency(position[world.ids], world.model.inverse_mass)
                   for world in self._worlds)

    def problem_signature(self):
        return self._signature

    def step(self, model, state, inputs, dt):
        # One populated world or a single contiguous packed backend.
        if len(self._worlds) == 1:
            world = self._worlds[0]
            result = world.backend.step(world.model, state, inputs, dt)
            if result.report.accepted or self._packed:
                return result
            report = replace(result.report, reason=f"world {world.key}: {result.report.reason}")
            return ParticleStepResult(result.state, report)
        candidate, force, h = validate_step(model, state, inputs, dt)
        report = StepReport(accepted=True, backend=self.capabilities.backend)
        records, surface = [], []
        for world in self._worlds:
            ids = world.ids
            pos, vel, load = candidate.position[ids], candidate.velocity[ids], force[ids]
            result = world.backend.step(world.model, ParticleState(pos, vel), StepInputs(load), h)
            r = result.report
            report = replace(report, accepted=r.accepted, iterations=max(report.iterations, r.iterations),
                             max_residual=max(report.max_residual, r.max_residual),
                             max_constraint_error=max(report.max_constraint_error, r.max_constraint_error))
            if not r.accepted:
                return ParticleStepResult(state.copy(), replace(report, reason=f"world {world.key}: {r.reason}"))
            pos, vel = result.state.position, result.state.velocity
            candidate.position[ids] = pos
            candidate.velocity[ids] = vel
            records.extend(result.contacts)
            surface.extend(result.mesh_contacts)
        return ParticleStepResult(candidate, report, tuple(records), tuple(surface))

    def query_rigid(self, query, start, end, rigid_start, rigid_end):
        """Append transient rigid witnesses without giving the coupler device ownership."""
        if self._packed or len(self._worlds) != 1:
            raise ValueError("rigid mesh coupling requires a single populated world")
        backend = self._worlds[0].backend
        return query.combined(backend, np.vstack((start, rigid_start)), np.vstack((end, rigid_end)))

    def project_rigid(self, rows, inverse, weights, velocity, particles, total, iterations, warmup):
        """Use the same single-world TYX runtime and lifetime as query_rigid."""
        from ..backends._rigid_contact import project_contacts

        return project_contacts(self._worlds[0].backend, rows, inverse, weights, velocity, particles,
                                total, iterations, warmup)

    def check_response(self, start, end):
        """Do not publish a rigid correction that invalidates the elastic candidate."""
        from ..core.capabilities import SolverFailure

        backend = self._worlds[0].backend
        backend._elastic.checked_edges(end)
        if backend._surface is not None:
            later = backend._surface.query.combined(backend, start, end)
            if any(sep < -2.e-7 for sep, *_ in later):
                raise SolverFailure("rigid response conflicts with another mesh contact")
        floor = backend._contacts
        if floor.has_floor and np.any(end[:, 2] < floor.height - 2.e-7):
            raise SolverFailure("rigid response conflicts with mesh floor")

    def close(self):
        self._resources.close()

    def __enter__(self):
        self._worlds[0].backend.__enter__()
        return self

    def __exit__(self, *_):
        self.close()
