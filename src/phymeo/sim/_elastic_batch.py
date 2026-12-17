"""Rigid batch with one elastic impulse exchange per physical step."""

from numbers import Integral
from types import SimpleNamespace

import numpy as np

from ._elastic_coupling import _ContactExchange
from ._phycore import SolverPhyCore


class ElasticBatchCoupling(_ContactExchange):
    """Borrow both solvers. Host witnesses use the soft model's Z-up frame.

    Stage rigid commands as usual. Publish only accepted pairs. A failing
    multi-step call may have an accepted prefix and requires an explicit reset.
    """

    def __init__(self, soft, rigid, shapes, clearance, friction, iterations, up_axis):
        if not isinstance(rigid, SolverPhyCore) or up_axis not in ("y", "z"):
            raise ValueError("expected SolverPhyCore and y or z up")
        from ..backends._elastic_transfer import MotionReader

        with soft._lock, rigid._lock:
            if rigid._execution_options.get("substep_pd") is not None:
                raise ValueError("elastic coupling cannot run with substep_pd")
            if soft._closed or soft._linked or soft._current is not None or soft._batch is not None:
                raise RuntimeError("bind an unused mesh solver")
            super().__init__(soft, rigid, shapes, clearance, friction, iterations)
            if up_axis == "y":
                self._interface.to_mesh = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
            self._rigid_graph = rigid._execution_mode == "cuda_graph"
            with rigid._bind_coupling(soft._scene.device, allow_cpu=True, allow_graph=True) as (batch, _, dt):
                if self._rigid_graph:
                    batch.prepare_step_graph(steps=1)
                self._batch, self._dt = batch, float(dt)
                self._motion = MotionReader()
                self._state = soft._scene.state()
                self._control = soft._scene.control()
                self._failed = False
                self._frames = None
                from ..backends._coupled_graph import supported
                self._use_whole = supported(self)
                self._whole = None
                self._tick = 0
                self._contacts = ()
                soft._linked = True

    def enable_device_publication(self):
        with self.soft._lock:
            self._ready()
            if self._frames is None:
                if self._tick:
                    raise RuntimeError("enable device publication before stepping")
                from ..backends._elastic_frames import ElasticFrames

                self._frames = ElasticFrames(self.soft, self._state, coupled=True)

    def copy_particle_field_into(self, field, destination, *, stream=None):
        with self.soft._lock:
            self._ready()
            if self._frames is None:
                raise RuntimeError("device publication is disabled")
            source = self._whole.current if self._state is None else self._frames
            source.copy_into(field, destination, stream)

    def _ready(self):
        if self._closed or self._failed:
            raise RuntimeError("elastic coupling is closed or requires reset")

    @property
    def progress(self):
        with self.soft._lock:
            self._ready()
            contacts = self.read_rigid_contacts()
            return dict(steps=self._tick, contact_count=len(contacts),
                        normal_impulse_ns=sum(float(c.normal_impulse) for c in contacts))

    def read_field(self, field, *, by_world=False):
        with self.soft._lock:
            self._ready()
            if field not in ("particle_position", "particle_velocity"):
                raise ValueError("expected particle_position or particle_velocity")
            if self._state is None:
                frame = self._whole.current
                data = (frame.position if field == "particle_position" else frame.velocity).to_numpy()
                return data[None] if by_world else data
            data = self._state.position if field == "particle_position" else self._state.velocity
            return (data[None] if by_world else data).copy()

    def read_rigid_contacts(self):
        with self.soft._lock:
            self._ready()
            if self._contacts is None:
                self._contacts = self._whole.read_contacts()
            return self._contacts

    def _advance(self):
        batch = self._batch
        if self._use_whole:
            from ..backends._coupled_graph import CoupledGraph, RetrySegmented
            try:
                if self._whole is None:
                    self._whole = CoupledGraph(self, self._dt)
                if self._state is not None:
                    self._whole.stage(self._state, self._control)
                self._whole.advance()
                self._state = self._contacts = None
                self._tick += 1
                return
            except RetrySegmented:
                if self._whole is None:
                    self._use_whole = False
        if self._whole is not None:
            if self._state is None:
                self._state = self._whole.current.host()
            self._whole.snapshot = self._whole.force = None
        result = self._predict_mesh(self._state, self._control, self._dt)
        self._changed = None
        restore = None
        contacts = ()

        def apply(stream, substep, qpos, qvel, ctrl, applied):
            nonlocal restore, contacts
            positions, velocities, original = self._motion.read(stream, qpos, qvel, applied)
            q, v = self.rigid._coordinates((positions, velocities))
            cols = self.rigid._layout.v_index
            state = SimpleNamespace(joint_q=q, joint_qd=v)
            force, contacts = self._trial(self._state, result.state, state, original[0, cols], self._dt)
            if contacts:
                # CPU views alias the command bank. Keep its held effort across
                # the temporary reaction, including nonzero user commands.
                if applied.device.backend == "cpu":
                    original = original.copy()
                total = original.copy()
                total[0, cols] += force
                if not np.isfinite(total).all():
                    raise ValueError("rigid reaction exceeds FP32 range")
                applied.assign(total, stream=stream)
                restore = (applied, original, stream)

        ticket = batch.pending_execution
        if ticket is None:
            ticket = batch.begin_execution()
        if self._rigid_graph:
            batch._stage_elastic_reaction(ticket, apply)
            batch.enqueue_step(ticket, steps=1, execution_mode="cuda_graph")
        else:
            batch.enqueue_step(ticket, steps=1, substep_commands=apply)
        if restore is not None:
            # A contact is an impulse, never the held external effort for the next frame.
            field, original, stream = restore
            field.assign(original, stream=stream)
        batch.commit_execution(ticket)
        if self._frames:
            self._frames.publish(result.state, self._changed)
        self._state = result.state
        self._contacts = contacts
        self._tick += 1

    def step(self, steps=1):
        if not isinstance(steps, Integral) or isinstance(steps, bool) or steps < 0:
            raise ValueError("steps must be a nonnegative integer")
        with self.soft._lock, self.rigid._lock:
            self._ready()
            try:
                for _ in range(steps):
                    self._advance()
            except Exception:
                self._failed = True
                self._batch.discard_pending()
                raise

    def reset(self):
        with self.soft._lock, self.rigid._lock:
            if self._closed:
                raise RuntimeError("elastic coupling is closed")
            self._failed = True
            self._batch.discard_pending()
            if self._whole is not None:
                self._whole.close()
                self._whole = None
            self._batch.reset()
            if self._frames:
                self._frames.reset([True])
            self._state = self.soft._scene.state()
            self._tick = 0
            self._contacts = ()
            self._failed = False

    def close(self):
        with self.soft._lock, self.rigid._lock:
            if not self._closed:
                self._motion = None
                if self._whole is not None:
                    self._whole.close()
                    self._whole = None
                self.rigid._release_coupling()
                self.soft._linked = False
                if self._frames:
                    self._frames.close()
                self._interface.query._close_motion()
                self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
