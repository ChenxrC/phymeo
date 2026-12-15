"""One explicit compliant robot/static pair through real resident device patches.

This is not the rigid impulse/external-packet law. Geometry runs on the selected
TYX backend; the existing HOST material/Jacobian load assembly remains explicit.
"""

from dataclasses import dataclass, replace
from types import MappingProxyType

import numpy as np

from ..builders._robot_asset import RobotAsset
from ..builders._urdf_frames import FoldedURDFAsset
from ..builders.scene_compiler import (
    FiniteStaticShape,
    SceneCompilationError,
    SceneDeclaration,
    WorldSnapshot,
    _tyx_geometry,
    _validated_control,
    _world_spec,
    scene_capabilities,
)
from ..dynamics.rotation import quaternion_matrix
from ..runtime.robot_scene import _asset_snapshot
from ._device_tyx import DeviceFrame, DeviceTyx
from ._host_common import _compose_orientation
from ._model import Model
from ._rigid import Box, RigidBody, Sphere


def _capacity(value, name, *, minimum):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
            or not minimum <= value <= 4096):
        raise ValueError(f"{name} must be an integer in [{minimum}, 4096]")
    return int(value)


def _lower(model):
    if type(model) is not Model or len(model.world_keys) != 1 or len(model.instances) != 2:
        raise ValueError("device contact requires one world with one robot and one fixed support")
    if model.actuators:
        raise ValueError("E_ACTUATION: resident contacts cannot consume explicit actuators")
    if model.rigid_pairs:
        raise ValueError("rigid impulse pairs cannot be relabelled as compliant device contacts")
    robots = [r for r in model.instances if type(r.record.asset) in (RobotAsset, FoldedURDFAsset)]
    supports = [r for r in model.instances if type(r.record.asset) is RigidBody]
    if len(robots) != 1 or len(supports) != 1:
        raise ValueError("device contact requires exactly one ordinary fixed robot and one rigid support")
    robot, support = robots[0], supports[0]
    body = support.record.asset
    if not body.fixed:
        raise ValueError("device contact binding requires a fixed support, not a moving rigid body")
    pairs = model.coupled_pairs
    if (len(pairs) != 1 or pairs[0].excluded
            or {pairs[0].first, pairs[0].second} != {robot.handle, support.handle}):
        raise ValueError("one active CoupledPair with explicit RobotContactMaterial is required")
    colliders = [shape for shape in body.shapes if shape.collision]
    if len(colliders) != 1 or type(colliders[0].geometry) not in (Box, Sphere):
        raise ValueError("device contact support requires one finite Box/Sphere; infinite Plane is unsupported")
    shape = colliders[0]
    rotation = quaternion_matrix(support.base_orientation[None, :])[0]
    position = support.base_position + rotation @ np.asarray(shape.position)
    orientation = _compose_orientation(support.base_orientation, np.asarray(shape.orientation))
    # This ID is included in the compiler allocator's occupied set. It cannot
    # alias an articulation shape, even when the source has arbitrary body IDs.
    static_body = 1
    if type(shape.geometry) is Box:
        static = FiniteStaticShape.box(
            model.world_keys[0], static_body, np.asarray(shape.geometry.size) / 2,
            position=position, orientation_xyzw=orientation, material=pairs[0].material,
        )
    else:
        static = FiniteStaticShape.sphere(
            model.world_keys[0], static_body, position, shape.geometry.radius,
            material=pairs[0].material,
        )
    # Fixed supports have zero Q/V/D. The reduced authoring view is used only by
    # the existing scalar lowering; public packets/frames retain the full model ID.
    solo = Model(model.builder_id, model.world_keys, (robot,), gravity=model.gravity)
    if (solo.nq, solo.nv, solo.nd) != (model.nq, model.nv, model.nd):
        raise ValueError("static support unexpectedly contributes physical coordinates")
    return solo, static


class _ContactScene:
    """Small compiler-shaped owner using the original contact transaction once."""

    def __init__(self, declaration, mode, cache_root, capacities):
        from ..backends.tyx_world_batch import TyxWorldBatch

        report = scene_capabilities(declaration, mode)
        if not report.supported:
            raise SceneCompilationError(report)
        self.declaration, self.report = declaration, report
        self.world = declaration.worlds[0]
        self.spec = _world_spec(self.world)
        geometry, bindings, materials, identities = _tyx_geometry(declaration)
        if not materials:
            raise ValueError("declared contact pair has no admitted moving collider pair")
        self.identities = identities
        self._time = 0.0
        self.needs_reset = False
        self._batch = self._plan = None
        self._mode = mode
        try:
            self._batch = TyxWorldBatch(
                [(self.world.world, self.spec)], mode, cache_root=cache_root,
                initial_controls={self.world.world: self._control(self.world.initial_control)},
            )
            self._plan = self._batch.prepare_contacts(
                geometry, bindings, materials, narrow_phase="device_patch",
                sampling="discrete_entry", **capacities,
            )
        except BaseException as error:
            try:
                self.close()
            except Exception as cleanup:
                error.add_note(f"device contact cleanup failed: {cleanup!r}")
            raise

    def _control(self, command):
        command = _validated_control(self.world, command)
        return self.spec.program.inputs(
            command.target_q, command.target_velocity, feedforward=command.feedforward,
        )

    def set_controls(self, commands):
        if set(commands) != {self.world.world}:
            raise ValueError("device contact controls require exactly this world")
        self._batch.set_controls({self.world.world: self._control(commands[self.world.world])})

    def step(self, requested):
        h = float(np.float32(requested))
        try:
            accepted = self._batch.step_contacts(self._plan, h)
        except BaseException:
            # No arbitrary exception is asserted to have rolled back physics.
            self.needs_reset = True
            raise
        if set(accepted) != {self.world.world} or type(accepted[self.world.world]) is not bool:
            self.needs_reset = True
            raise RuntimeError("resident contact returned an invalid acceptance mask")
        if accepted[self.world.world]:
            self._time += h
        return accepted

    def snapshot(self, keys):
        values = self._batch.snapshot(keys)
        return {key: WorldSnapshot(key, np.asarray(raw.position), np.asarray(raw.velocity),
                                   np.asarray(raw.position), np.asarray(raw.velocity),
                                   self._time, raw.tick, raw)
                for key, raw in values.items()}

    def contact(self, frame):
        if frame.tick == 0:
            return None
        receipt = self._plan.last_accepted.get(self.world.world)
        query, broad = self._plan.last_device_query, self._plan.last_result
        if (receipt is None or receipt.world != frame.world
                or receipt.exit_tick != frame.tick or receipt.entry_tick != frame.tick - 1
                or receipt.dt_s != frame.effective_dt_s):
            raise ValueError("contact receipt does not identify this accepted step")
        if (not np.array_equal(receipt.accepted_state.position, frame.q)
                or not np.array_equal(receipt.accepted_state.velocity, frame.qd)):
            raise ValueError("contact receipt and accepted physics readback differ")
        conversion = receipt.diagnostics.get("device_patch")
        if (conversion is None or conversion.query is not query or broad is None
                or query.world_keys != (frame.world,) or tuple(query.ticks) != (receipt.entry_tick,)
                or query.state_epoch != broad.state_epoch
                or query.shape_keys != broad.shape_keys
                or query.shape_revisions != broad.shape_revisions
                or query.requested_pairs != broad.candidates):
            raise ValueError("device patch evidence belongs to a stale or different entry frame")
        return _asset_snapshot(receipt)

    def stats(self):
        return {"backend": self._mode, "declaration_identity": self.declaration.identity,
                "world_count": 1, "needs_reset": self.needs_reset,
                "batch": self._batch.stats(), "contacts": self._plan.stats()}

    def close(self):
        if self._plan is not None:
            self._plan.close()
        if self._batch is not None:
            self._batch.close()


@dataclass(frozen=True, slots=True)
class DeviceContactObservation:
    frame: DeviceFrame
    contact: object | None
    contact_law: str = "phymeo-compliant-velocity-friction"
    sampling: str = "discrete_entry"
    narrow_phase: str = "device_patch"


class DeviceContacts(DeviceTyx):
    """Public Model/CoupledPair -> one original TYX resident internal contact step.

    Supports a fixed scalar URDF and a fixed finite Box/Sphere support. No rigid
    impulse law, external packet, moving support or HOST narrow-phase fallback.
    Observe returns the same-step force evidence and accepted FP32 state together.
    """

    def __init__(self, model, *, mode, joint_limits="enforce", contact_mode="internal",
                 candidate_capacity=4096, site_capacity=128, device_patch_site_capacity=256,
                 cache_root=None):
        if contact_mode != "internal":
            raise ValueError("resident contact exposes internal device_patch only; no external packet channel")
        solo, self._static = _lower(model)
        self._capacities = dict(
            candidate_capacity=_capacity(candidate_capacity, "candidate_capacity", minimum=1),
            site_capacity=_capacity(site_capacity, "site_capacity", minimum=0),
            device_patch_site_capacity=_capacity(device_patch_site_capacity,
                                                 "device_patch_site_capacity", minimum=1),
        )
        self._observed_contact = self._confirmed_contact = None
        super().__init__(solo, mode=mode, joint_limits=joint_limits, cache_root=cache_root)
        self._model = model
        self._spec = replace(self._spec, model=model)
        self._confirmed = replace(self._confirmed, model_id=model.model_id)

    def _compile(self):
        # The robot body owner and static body IDs must differ. Body IDs in the
        # resulting geometry are source-qualified by the original compiler.
        world = replace(self._declaration.worlds[0], robot_body=0, static_shapes=(self._static,))
        declaration = SceneDeclaration((world,))
        return _ContactScene(declaration, self._mode, self._cache_root, self._capacities)

    @property
    def declaration(self):
        """Same frozen physical declaration usable for an explicit HOST comparison."""
        with self._lock:
            self._check(ready=True)
            return _asset_snapshot(self._scene.declaration)

    def _read_actual(self, generation, requested=None, effective=None):
        frame = super()._read_actual(generation, requested, effective)
        if frame.tick == 0:
            self._observed_contact = None
        elif (not hasattr(self, "_confirmed") or frame.tick != self._confirmed.tick
              or frame.generation != self._confirmed.generation):
            self._observed_contact = self._scene.contact(frame)
        # A rejected attempt may publish a new diagnostic query while retaining
        # the old physical frame/force receipt. It is not a new accepted contact.
        return frame

    def advance(self, control_packet, dt, *, external_contacts=None):
        if external_contacts is not None:
            raise ValueError("no external contact packet input; internal recomputation is not external mode")
        with self._lock:
            super().advance(control_packet, dt)
            self._confirmed_contact = self._observed_contact
            return self.observe()

    def observe(self):
        with self._lock:
            frame = self.read_frame()
            return DeviceContactObservation(frame, _asset_snapshot(self._confirmed_contact))

    def reset(self):
        with self._lock:
            super().reset()
            self._confirmed_contact = None
            return self.observe()

    def stats(self):
        with self._lock:
            result = super().stats()
            result.update(contact_mode="internal", narrow_phase="device_patch",
                          sampling="discrete_entry", capacities=MappingProxyType(dict(self._capacities)))
            return result
