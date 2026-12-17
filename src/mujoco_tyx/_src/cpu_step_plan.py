"""Bound CPU launches for rigid Euler and implicitfast models."""
from contextlib import ExitStack

from tyx import CpuLaunchBatch
from tyx.compat import warp as wp

from . import forward, sensor, solver
from .types import BroadphaseType, IntegratorType, SolverType


def supports(model):
  # NXN schedules a fixed set of launches. The active pairs, contacts and
  # constraint rows are recomputed by those launches on every replay.
  if model.ngeom and (
    model.opt.broadphase != BroadphaseType.NXN or model.has_sdf_geom or model.nacttrnbody
  ):
    return False
  return (
    model.opt.integrator in (IntegratorType.EULER, IntegratorType.IMPLICITFAST)
    and model.opt.solver in (SolverType.CG, SolverType.NEWTON)
    and model.nv > 0 and model.nflex == 0 and model.ntendon == 0
    and model.na == 0 and model.nsensor == 0 and not model.has_fluid
    and not getattr(model, "_empty_constraint_system", False)
    and not any(vars(model.callback).values())
  )


class CpuStepPlan:
  """Keep one workspace and its kernel arguments bound to one mutable Data bank."""

  def __init__(self, model, data):
    ctx = solver.create_solver_context(model, data)
    cost = wp.empty((data.nworld, model.opt.ls_iterations if model.opt.ls_parallel else 0), dtype=float)
    remaining = wp.empty((1,), dtype=int)
    self._pending = remaining.host_view()
    self._iterations = model.opt.iterations

    def begin():
      forward._forward_inputs(model, data)
      ctx.grad.zero_()
      ctx.Mgrad.zero_()
      # Match the zero-initialized Newton workspace, including padded rows.
      if ctx.h.size:
        ctx.h.zero_()
      if ctx.hfactor.size:
        ctx.hfactor.zero_()
      solver._initialize_search(model, data, ctx)
      remaining.fill_(data.nworld)

    def finish(integrate, scratch):
      sensor.sensor_acc(model, data)
      integrate(model, data, scratch)

    with ExitStack() as resources:
      def record(operation):
        batch = CpuLaunchBatch(mode="cpu_llvm", dispatch="prepared_list")
        resources.callback(batch.close)
        with batch.capture():
          operation()
        return batch.finalize()

      self._begin = record(begin)
      self._iteration = record(lambda: solver._solver_iteration(model, data, ctx, cost, remaining))
      self._model = model
      self._undamped = None
      if model.opt.integrator == IntegratorType.EULER:
        # A committed passive-damping edit can switch either bank between
        # the two formulas. Select the current branch on every replay.
        scratch = forward._euler_scratch(model, data)
        self._finish = record(lambda: finish(forward._euler, scratch))
        self._undamped = record(lambda: finish(forward._euler, None))
      else:
        scratch = forward._implicit_scratch(model, data)
        self._finish = record(lambda: finish(forward._implicit, scratch))
      self._resources = resources.pop_all()

  def advance(self):
    self._begin.replay()
    for _ in range(self._iterations):
      if self._pending[0] == 0:
        break
      self._iteration.replay()
    if self._undamped is not None and not forward._euler_damped(self._model):
      self._undamped.replay()
    else:
      self._finish.replay()

  def close(self):
    self._resources.close()
