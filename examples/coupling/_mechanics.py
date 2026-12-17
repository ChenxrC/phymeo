"""Let MuJoCo integrate the original XML, publishing selected scalar joints to PhyMeo."""

from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from phymeo import sim


def _coordinates(builder, names, kinds, world):
    # Declare only the exchange coordinates. The proxy never runs a dynamics step.
    root = ET.Element("robot", name="exchange")
    ET.SubElement(root, "link", name="base")
    parent = "base"
    for i, (name, kind) in enumerate(zip(names, kinds, strict=True)):
        child = f"link{i}"
        node = ET.SubElement(root, "link", name=child)
        inertia = ET.SubElement(node, "inertial")
        ET.SubElement(inertia, "mass", value="1")
        ET.SubElement(inertia, "inertia", ixx="1", ixy="0", ixz="0", iyy="1", iyz="0", izz="1")
        joint = ET.SubElement(root, "joint", name=name, type=kind)
        ET.SubElement(joint, "parent", link=parent)
        ET.SubElement(joint, "child", link=child)
        ET.SubElement(joint, "axis", xyz="0 0 1")
        ET.SubElement(joint, "limit", lower="-10000", upper="10000", effort="1e9", velocity="1e7")
        parent = child
    with TemporaryDirectory() as folder:
        path = Path(folder) / "exchange.urdf"
        ET.ElementTree(root).write(path, encoding="utf-8")
        return builder.add_urdf(path, name="mechanism", world=world)


class XmlMechanics:
    """One MJCF, one MjData per world. Receives scalar efforts only, no built-in PD."""

    def __init__(self, path, joints, *, timestep, integrator, use_motors=False):
        self.m = mj.MjModel.from_xml_path(str(path))
        self.m.opt.timestep = self.timestep = timestep
        self.m.opt.integrator = integrator
        self.names = tuple(joints)
        ids = [self.m.joint(name).id for name in self.names]
        kinds = {mj.mjtJoint.mjJNT_HINGE: "revolute", mj.mjtJoint.mjJNT_SLIDE: "prismatic"}
        self.kinds = [kinds[self.m.jnt_type[i]] for i in ids]
        self.q = self.m.jnt_qposadr[ids]
        self.v = self.m.jnt_dofadr[ids]
        self.use_motors = use_motors
        if use_motors and not np.array_equal(self.m.actuator_trnid[:, 0], ids):
            raise ValueError("MJCF actuator order must match the exchanged joint names")
        self.worlds = []
        self.data = []

    def add_coordinates(self, builder, world=0):
        """Return named joint handles in the original file's coordinates."""
        data = mj.MjData(self.m)
        mj.mj_forward(self.m, data)
        asset = _coordinates(builder, self.names, self.kinds, world)
        builder.set_initial_state(asset, q=data.qpos[self.q], qd=data.qvel[self.v])
        self.data.append(data)
        self.worlds.append(world)
        return {name: builder.lookup(asset, "joint", name) for name in self.names}

    def bind(self, model):
        if tuple(self.worlds) != model.world_keys or model.nv != len(self.data) * len(self.names):
            raise ValueError("register one set of coordinates per world, in model order")
        self.tick = 0
        self.applied = np.zeros(model.nv)
        self.publisher = sim.FramePublisher(model, allow_batch=True)
        self.publisher.bind_initial(self.frame())
        return self

    def frame(self):
        return sim.HostFrame(
            q=np.concatenate([d.qpos[self.q] for d in self.data]),
            qd=np.concatenate([d.qvel[self.v] for d in self.data]),
            time_s=tuple(d.time for d in self.data),
            tick=(self.tick,) * len(self.data),
            drive_effort=self.applied.copy(),
        )

    def advance(self, packet, dt):
        if dt != self.timestep:
            raise ValueError("expected one mechanical step")
        self.applied[:] = packet.feedforward
        for data, effort in zip(self.data, self.applied.reshape(len(self.data), -1), strict=True):
            if self.use_motors:
                data.ctrl[:] = effort
            else:
                data.qfrc_applied[self.v] = effort
            mj.mj_step(self.m, data)
            mj.mj_forward(self.m, data)  # endpoint sensors and acceleration
        self.tick += 1
        return self.frame()

    def step(self, state_in, state_out, control, *, dt):
        return self.publisher.apply(state_in, state_out, control, dt, self.advance)
