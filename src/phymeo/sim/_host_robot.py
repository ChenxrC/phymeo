"""Direct ContactSceneBuilder HOST adapter; physical integration remains in RobotScene."""

from threading import RLock

import numpy as np

from ..runtime.contact_scene import ContactSceneBuilder
from ._host_common import frame_from_observation, prepare_host, same_frame
from ._publication import KnownRejection


class HostRobot:
    """Own one real legacy HOST scene. The generic solver owns reset generations."""

    def __init__(self, model):
        self._spec = prepare_host(model)
        spec = self._spec
        builder = ContactSceneBuilder(gravity=model.gravity)

        def loader(path, *, gravity):
            # Import happened before compilation. Never reopen a source/dependency file.
            if not np.array_equal(np.asarray(gravity), spec.asset.model.gravity):
                raise ValueError("HOST scene gravity differs from the frozen asset")
            return spec.asset

        builder.add_urdf(
            spec.body, spec.row.record.source, world=spec.world, loader=loader,
            robot_state=spec.initial_state, kp=spec.kp, kd=spec.kd,
            effort_limit=spec.effort_limit,
        )
        self._scene = builder.build(backend="host")
        self._lock = RLock()
        self._closed = False

    def _require_open(self):
        if self._closed:
            raise RuntimeError("HOST robot adapter is closed")

    def read_frame(self):
        with self._lock:
            self._require_open()
            return frame_from_observation(
                self._scene.observe(), self._spec.world, self._spec.body
            )

    def advance(self, control_packet, dt, *, trial=False, substeps=1, timestep=None):
        with self._lock:
            self._require_open()
            command = self._spec.command(control_packet)
            before = self.read_frame()
            try:
                loads = control_packet.site_effort
                kwargs = {} if loads is None else {"site_effort": loads}
                if substeps > 1:
                    observation = self._scene._evaluate_interval(
                        dt, timestep=timestep, substeps=substeps, actions={self._spec.body: command},
                        publish=not trial, **kwargs
                    )
                elif trial:
                    observation = self._scene._evaluate_step(
                        dt, actions={self._spec.body: command}, publish=False, **kwargs
                    )
                else:
                    observation = self._scene.step(dt, actions={self._spec.body: command}, **kwargs)
            except ValueError as exc:
                # The real RobotScene publishes once, after every acceptance check.
                # Confirm that publication before declaring this a reusable rejection;
                # a wrapper that raises after committing must instead become UNKNOWN.
                try:
                    unchanged = same_frame(before, self.read_frame())
                except Exception:
                    unchanged = False
                if unchanged:
                    raise KnownRejection(str(exc)) from exc
                raise
            return frame_from_observation(observation, self._spec.world, self._spec.body)

    def close(self):
        with self._lock:
            if not self._closed:
                self._scene.close()
                self._closed = True
