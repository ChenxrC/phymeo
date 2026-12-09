"""Adapt a frozen homogeneous scalar model to the shared multibody compiler."""

from dataclasses import dataclass
from xml.etree import ElementTree as ET

import numpy as np

from ..builders.native_assembly import NativeAssetInstance, NativeJointInput, NativeStaticShape
from ..builders.primitive_phycore import compile_phymeo_native
from ._model import Model
from ._rigid import Plane, RigidBody


def _planes(row, body):
    if not body.fixed:
        raise NotImplementedError("multibody binding requires fixed plane carriers")
    if not np.array_equal(row.base_orientation, [0, 0, 0, 1]):
        raise NotImplementedError("rotated plane carriers are unsupported")
    for shape in body.shapes:
        if not shape.collision:
            continue
        if (not isinstance(shape.geometry, Plane) or shape.geometry.normal != (0., 0., 1.)
                or shape.material.restitution):
            raise NotImplementedError("multibody binding supports local Z planes with zero restitution")
        yield NativeStaticShape(
            f"{row.handle.name}::{shape.name}", "plane", (0., 0., 1.),
            tuple(row.base_position + shape.position), shape.orientation,
            (shape.material.friction, 0.005, 0.0001), contact_dim=3,
        )


@dataclass(frozen=True)
class MultibodyModelCompiler:
    template: object
    q_index: np.ndarray
    v_index: np.ndarray
    drive_q: np.ndarray
    drive_v: np.ndarray
    kp: np.ndarray
    kd: np.ndarray

    @classmethod
    def compile(cls, model, timestep, *, capture_frames=False):
        if not isinstance(model, Model):
            raise TypeError("multibody compilation requires sim.Model")
        if model.particles is not None or model.rigid_pairs or model.coupled_pairs:
            raise NotImplementedError("multibody binding requires scalar assets without pair overrides")
        groups = [[row for row in model.instances if row.handle.world == key] for key in model.world_keys]
        def signature(rows):
            return [(r.handle.name, r.record.identity, tuple(r.q), tuple(r.qd),
                     tuple(r.kp), tuple(r.kd), tuple(r.base_position), tuple(r.base_orientation),
                     tuple(r.record.drive_q_indices), tuple(r.record.drive_v_indices)) for r in rows]
        common = signature(groups[0])
        if any(signature(rows) != common for rows in groups[1:]):
            raise NotImplementedError("batched multibody worlds require matching assets, layout and initial states")
        robots, planes, joint_keys = [], [], []
        dq, dv, kp, kd = [], [], [], []
        for row in groups[0]:
            record = row.record
            if isinstance(record.asset, RigidBody):
                planes.extend(_planes(row, record.asset))
                continue
            source = record._urdf_source
            if source is None or record.dependencies:
                raise NotImplementedError("multibody binding requires a self-contained, fixed-base URDF")
            root = ET.fromstring(source)
            if root.findall(".//mesh") or root.findall("joint/mimic"):
                raise NotImplementedError("mesh and mimic assets require additional model bindings")
            names = record.names["joint"]
            if record.nq != len(names) or record.nv != len(names):
                raise NotImplementedError("multibody binding requires scalar joints")
            q0, v0 = model.q_slice(row.handle).start, model.v_slice(row.handle).start
            dq.extend(q0 + i for i in record.drive_q_indices)
            dv.extend(v0 + i for i in record.drive_v_indices)
            kp.extend(row.kp)
            kd.extend(row.kd)
            # The public controller computes PD plus feedforward once, in drive order.
            joints = []
            source_joints = {joint.get("name"): joint for joint in root.findall("joint")}
            for i, name in enumerate(names):
                source_joint = source_joints[name]
                dynamics = source_joint.find("dynamics")
                friction = float(dynamics.get("friction", 0)) if dynamics is not None else 0.
                joints.append(NativeJointInput(name, position=row.q[i], velocity=row.qd[i],
                                              kp=0., kd=0., armature=0., frictionloss=friction))
                joint_keys.append(f"{row.handle.name}::{name}")
            robots.append(NativeAssetInstance(
                row.handle.name, record.source, tuple(row.base_position), tuple(row.base_orientation),
                joints=tuple(joints), drive_mode="scalar_pd", urdf_xml=ET.tostring(root, encoding="unicode"),
            ))
        if not robots:
            raise ValueError("multibody binding needs a fixed-base articulation")
        template = compile_phymeo_native(timestep=timestep, gravity=model.gravity, integrator="euler",
                                         static_shapes=planes, rigid_shapes=(), assets=robots, capture_frames=capture_frames)
        layout = template.joint_effort_layout().scalar_coordinates
        if set(layout) != set(joint_keys):
            raise ValueError("compiled joints differ from the frozen public model")
        q_index, v_index = zip(*(layout[k] for k in joint_keys), strict=True)
        return cls(template, np.asarray(q_index), np.asarray(v_index), np.asarray(dq, dtype=int),
                   np.asarray(dv, dtype=int), np.asarray(kp), np.asarray(kd))
