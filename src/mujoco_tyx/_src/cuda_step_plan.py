"""Prebind eager CUDA launches to one model, data bank and stream."""
from contextlib import ExitStack
from typing import NamedTuple

import tyx
from tyx.compat import warp as wp

from . import collision_core, collision_driver, forward, sensor, solver
from .math import upper_trid_index
from .types import BroadphaseType, GeomType, IntegratorType, SolverType


class ForwardScratch(NamedTuple):
  collision: object
  constraint_nnz: object
  moment_nnz: object


def supports(model):
  return (
    model.opt.integrator in (IntegratorType.EULER, IntegratorType.IMPLICITFAST)
    and model.opt.solver in (SolverType.CG, SolverType.NEWTON)
    and model.nv > 0 and not model.is_sparse and not model.nflex and not model.ntendon and not model.nsensor
    and not model.neq and not model.nacttrnbody and not model.has_sdf_geom and not model.has_fluid
    and not model.sensor_rne_postconstraint and model.opt.broadphase == BroadphaseType.NXN
    and not any(model.geom_pair_type_count[upper_trid_index(len(GeomType), int(a), int(b))]
                for (a, b), kind in collision_driver.MJ_COLLISION_TABLE.items()
                if kind == collision_driver.CollisionType.CONVEX)
    and model.opt.graph_conditional and not getattr(model, "_empty_constraint_system", False)
    and not any(vars(model.callback).values())
    # Direct replay reads remaining on the host and needs no device predicate.
    and callable(getattr(tyx.Graph, "is_recording", None))
  )


class CudaStepPlan:
  """Replay individual launches; retain the solver's convergence check between iterations."""

  def __init__(self, model, data, stream):
    self.stream = stream
    self.flags = model.opt.disableflags
    self.iterations = model.opt.iterations
    ctx = solver.create_solver_context(model, data)
    cost = wp.empty((data.nworld, model.opt.ls_iterations if model.opt.ls_parallel else 0), dtype=float)
    self.remaining = wp.empty((1,), dtype=int)
    initial = wp.full((1,), value=data.nworld, dtype=int)

    def begin():
      forward._forward_inputs(model, data)
      ctx.grad.zero_()
      ctx.Mgrad.zero_()
      if ctx.h.size:
        ctx.h.zero_()
      if ctx.hfactor.size:
        ctx.hfactor.zero_()
      solver._initialize_search(model, data, ctx)
      wp.copy(self.remaining, initial)

    # CUDA launch-list recording cannot allocate. Keep the integrator's mutable
    # scratch private to this bank, just like the solver context above.
    if model.opt.integrator == IntegratorType.EULER:
      integrate = forward._euler
      scratch = forward._euler_scratch(model, data) if forward._euler_damped(model) else None
    else:
      integrate = forward._implicit
      scratch = forward._implicit_scratch(model, data)

    def finish():
      sensor.sensor_acc(model, data)
      integrate(model, data, scratch)

    with ExitStack() as resources:
      def record(operation):
        commands = tyx.Graph(stream=stream, mode="launch_list", optimize=False)
        resources.callback(commands.destroy)
        with commands:
          operation()
        if hasattr(commands, "prepare_cuda_launches"):
          commands.prepare_cuda_launches()
        return commands

      # Resolve scratch buffers before list recording. Each Data bank owns its
      # lists and arrays; graph capture and ordinary eager execution stay independent.
      data._direct_scratch = ForwardScratch(collision_core.create_collision_context(data.naconmax),
                                            wp.empty(data.nworld, dtype=int), wp.empty(data.nworld, dtype=int))
      try:
        self.begin = record(begin)
      finally:
        del data._direct_scratch
      self.iteration = record(lambda: solver._solver_iteration(model, data, ctx, cost, self.remaining))
      self.finish = record(finish).replay
      self._resources = resources.pop_all()

  def advance(self):
    self.begin.replay()
    for i in range(self.iterations):
      self.iteration.replay()
      if i + 1 < self.iterations and not self.remaining.numpy(stream=self.stream)[0]:
        break
    self.finish()

  def close(self):
    self._resources.close()
