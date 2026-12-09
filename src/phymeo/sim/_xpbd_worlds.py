"""Independent TYX solves with one all-world particle-state commit."""

from contextlib import ExitStack
from dataclasses import dataclass, replace

import numpy as np

from ..backends._particle_contact_plan import ParticleContactPlan
from ..backends.tyx_xpbd import TyxXPBDSolver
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
    backend: TyxXPBDSolver


class ParticleWorldsXPBD:
    def __init__(self, scene, layout, **options):
        self._signature = ProblemSignature(semantics=f"particle-worlds-xpbd:{scene.fingerprint}")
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
        with ExitStack() as pending:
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
                plan = ParticleContactPlan(key, ids, layout.radii[ids], height,
                                           layout.contact_materials[slot])
                backend = pending.enter_context(TyxXPBDSolver(
                    constraints, _contacts=plan, **options
                ))
                self._worlds.append(_World(key, ids, model, backend))
            self._resources = pending.pop_all()

    @property
    def capabilities(self):
        features = frozenset.union(*(world.backend.capabilities.features for world in self._worlds))
        return replace(self._worlds[0].backend.capabilities, features=features)

    def problem_signature(self):
        return self._signature

    def step(self, model, state, inputs, dt):
        candidate, force, h = validate_step(model, state, inputs, dt)
        report = StepReport(accepted=True, backend=self.capabilities.backend)
        records = []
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
        return ParticleStepResult(candidate, report, tuple(records))

    def close(self):
        self._resources.close()

    def __enter__(self):
        self._worlds[0].backend.__enter__()
        return self

    def __exit__(self, *_):
        self.close()
