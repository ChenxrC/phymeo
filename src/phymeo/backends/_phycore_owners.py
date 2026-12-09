"""FP32 execution and storage for the two PhyCore engines."""

import os
from dataclasses import fields, is_dataclass

import numpy as np


def _tyx_record(value, types):
    """Reuse the frontend's arrays, converting only dataclass wrappers."""
    if isinstance(value, tuple):
        return tuple(_tyx_record(item, types) for item in value)
    if is_dataclass(value) and type(value).__module__ in (
        "phymeo._multibody._src.types", "phycore_tyx._src.types"
    ):
        cls = getattr(types, type(value).__name__)
        return cls(**{f.name: _tyx_record(getattr(value, f.name), types) for f in fields(value)})
    return value


class TyxOwner:
    def __init__(self, template, device, nworld, fixed_loads):
        from tyx.compat import warp as wp

        from mujoco_tyx._src import types

        from .._multibody import primitive

        self.device = device
        compiled = template.compilation
        with wp.ScopedDevice(device):
            uploaded = compiled.upload_model(primitive)
            self.model = _tyx_record(uploaded, types)
            # Contact storage is shared across worlds; constraint capacity is per world.
            bank = compiled.create_initial_bank(primitive, uploaded, nworld=nworld, nconmax=64*nworld, njmax=256)
            self.data = _tyx_record(bank, types)
            self.model.opt.graph_conditional = False
            self.model.opt.ls_parallel = True
            if not self.model.dof_damping.numpy().any() and not self.model.dof_dampingpoly.numpy().any():
                self.model.opt.disableflags |= types.DisableBit.EULERDAMP

            if fixed_loads:
                import mujoco_tyx

                from ._phycore_sites import TyxFixedJointWrenches
                self.model.sensor_rne_postconstraint = True
                self.fixed = TyxFixedJointWrenches(template, self.model, self.data, device)
                mujoco_tyx.forward(self.model, self.data)

    def fixed_sample(self):
        from tyx.compat import warp as wp
        with wp.ScopedDevice(self.device):
            return self.fixed.sample()

    def reset_selected(self, mask, initial):
        from tyx.compat import warp as wp

        import mujoco_tyx
        with wp.ScopedDevice(self.device):
            mujoco_tyx.reset_data(self.model, self.data, wp.array(mask, dtype=wp.bool, device=self.device))
            # Backend reset defaults can differ from the authored initial joint velocities.
            for field in ("qpos", "qvel"):
                current = self.read(field)
                current[mask] = initial.read(field)[mask]
                getattr(self.data, field).assign(current)

    def read(self, name):
        return getattr(self.data, name).numpy()

    def advance(self, effort):
        from tyx.compat import warp as wp

        import mujoco_tyx

        with wp.ScopedDevice(self.device):
            self.data.qfrc_applied.assign(effort)
            mujoco_tyx.step(self.model, self.data)
            if int(self.data.nacon.numpy().item()) > self.data.naconmax or np.any(self.read("nefc") > self.data.njmax):
                raise RuntimeError("mujoco_tyx contact or constraint capacity exceeded")

    def contacts(self):
        from tyx.compat import warp as wp

        import mujoco_tyx

        count = int(self.data.nacon.numpy().item())
        if not count:
            return ()
        with wp.ScopedDevice(self.device):
            ids = wp.array(np.arange(count, dtype=np.int32), dtype=wp.int32, device=self.device)
            wrench = wp.zeros(count, dtype=wp.spatial_vector, device=self.device)
            mujoco_tyx.contact_force(self.model, self.data, ids, True, wrench)
            return zip(self.data.contact.worldid.numpy()[:count], self.data.contact.geom.numpy()[:count], self.data.contact.pos.numpy()[:count],
                       wrench.numpy(), strict=True)

    def close(self):
        self.data = self.model = None


class NativeOwner:
    def __init__(self, template, device, payload, collect_contacts, fixed_loads):
        from .phycore_payload import PhyCorePayload

        if payload is None:
            manifest = os.environ.get("PHYMEO_PHYCORE_SOURCES")
            if not manifest:
                raise ValueError("native CUDA requires payload= or PHYMEO_PHYCORE_SOURCES")
            payload = PhyCorePayload.from_sources(manifest, device=device)
        self.runtime = template.bind(1).create_phycore_runtime(
            payload=payload, device=device, contact_observations=collect_contacts, body_measurements=fixed_loads)
        try:
            self.storage = self.runtime.storage_binding()
            if fixed_loads:
                self.fixed = template.prepare_fixed_joint_wrenches(self.runtime)
                self.requests = [(f.instance, f.source_name, 0) for f in template.fixed_joint_frames]
        except BaseException:
            self.runtime.close()
            raise

    def fixed_sample(self):
        out = np.empty((len(self.requests), 7), np.float32)
        self.fixed.read_into(self.requests, out)
        if not np.all(out[:, 0] == 1):
            raise ValueError("invalid fixed-joint measurement")
        return out[None, :, 1:]

    def read(self, name):
        view = self.storage.borrow(name, self.runtime.active_bank)
        return view.numpy(stream=self.storage.stream)

    def advance(self, effort):
        rt = self.runtime
        try:
            ticket = rt.begin_execution()
            view = self.storage.borrow("qfrc_applied", rt.writable_bank, write=True)
            view.assign(effort, stream=self.storage.stream)
            rt.enqueue_step(ticket)
            rt.complete_execution(ticket)
            rt.accept_execution(ticket)
        finally:
            if rt.pending_execution is not None:
                rt.discard_execution(rt.pending_execution)

    def contacts(self):
        count = int(self.read("contact_count").item())
        if not count:
            return ()

        def prefix(name):
            view = self.storage.borrow(name, self.runtime.active_bank)
            return view.numpy(stream=self.storage.stream)[:count]

        return zip(prefix("contact_world").reshape(-1), prefix("contact_geom"), prefix("contact_position"), prefix("contact_wrench"), strict=True)

    def close(self):
        self.runtime.close()
