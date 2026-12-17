"""Motor-driven two-finger turning of a screw already engaged in the other arm's board.

Positive rotation about the board's +Z inserts the screw by 1.5 mm per
revolution nominally. A passive compliant coupling applies a force and its
work-conjugate torque to the two-coordinate thread model on each backend. This models an
engaged lead with clearance under load, not thread acquisition or flanks.
"""
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from _panda_assembly_scene import _numbers, _quaternion
from _panda_grasp_insert_control import ARM_KD, ARM_KP, MAX_FINGER_EFFORT_N
from _panda_grasp_insert_scene import PAD_NAMES
from _panda_thread_guide import (
    DAMPING_NS_PER_M,
    LEAD_M_PER_RAD,
    PITCH_M_PER_TURN,
    STIFFNESS_N_PER_M,
    TURN_DRAG_NM,
)

ANGLE = "screw_turn"
DEPTH = "screw_travel"


def passive_thread_forces(angle, slide, angular_rate, slide_rate):
    """Return relative (hinge Nm, slide N) from one pose/velocity; accepts batched tensors."""
    error = slide - LEAD_M_PER_RAD * angle
    rate = slide_rate - LEAD_M_PER_RAD * angular_rate
    axial = -STIFFNESS_N_PER_M * error - DAMPING_NS_PER_M * rate
    return -LEAD_M_PER_RAD * axial, axial


def servo_parameters(model):
    effort = model.actuator_ctrlrange.copy()
    effort[14:] = effort[14:].clip(-MAX_FINGER_EFFORT_N, MAX_FINGER_EFFORT_N)
    return np.r_[ARM_KP, 1400.,1400.], np.r_[ARM_KD, 12.,12.], effort


def motor_effort(target, motor_q, motor_v, bias, kp, kd, lower, upper):
    """SI joint PD including the current input's bias and original actuator limits."""
    return (kp*(target-motor_q) - kd*motor_v + bias).clip(lower,upper)


@dataclass(frozen=True)
class MultiTurnScene:
    xml: str
    xml_sha256: str
    initial_qpos: tuple
    initial_qvel: tuple
    motor_target: tuple
    motor_qadr: tuple
    motor_dadr: tuple
    provenance: dict
    timestep: float


def _motor_indices(model):
    joints = model.actuator_trnid[:, 0]
    names = [model.joint(int(j)).name for j in joints]
    expected = [f"{arm}_panda_joint{i}" for arm in ("left", "right") for i in range(1,8)]
    expected += [f"right_panda_finger_joint{i}" for i in (1,2)]
    if (names != expected or not np.all(model.actuator_trntype == mj.mjtTrn.mjTRN_JOINT)
            or not np.all(model.actuator_gear[:,0] == 1.) or np.any(model.actuator_gear[:,1:])):
        raise ValueError("expected the scene's sixteen original ordered unit-gear joint motors")
    return model.jnt_qposadr[joints].copy(), model.jnt_dofadr[joints].copy()


def _from_measured_input(xml, original, q, v, target, provenance):
    q, v, target = (np.asarray(a, dtype=float) for a in (q, v, target))
    if ((original.nq, original.nv, original.nu) != (23,22,16)
            or q.shape != (23,) or v.shape != (22,) or target.shape != (16,)
            or not all(np.isfinite(a).all() for a in (q,v,target))
            or abs(np.linalg.norm(q[19:])-1.) > 1e-5):
        raise ValueError("expected finite measured free-pin q23/v22 and sixteen motor targets")
    old = mj.MjData(original)
    old.qpos[:], old.qvel[:] = q, v
    mj.mj_normalizeQuat(original, old.qpos)
    mj.mj_forward(original, old)
    source_q, source_v = _motor_indices(original)
    board, handle = old.site("assembly_hole"), old.site("part_grasp_center")
    basis = board.xmat.reshape(3,3)
    local = basis.T @ (handle.xpos-board.xpos)
    head_rotation = _quaternion(basis.T @ handle.xmat.reshape(3,3))
    spins = []
    for key in ("assembly_hole", "part_grasp_center"):
        twist = np.empty(6)
        mj.mj_objectVelocity(original, old, mj.mjtObj.mjOBJ_SITE, original.site(key).id, twist, 0)
        spins.append(twist[:3].copy())
    spin = float(basis[:,2] @ (spins[1]-spins[0]))

    root = ET.fromstring(xml)
    root.set("model", "dual_panda_loaded_multiturn_screw")
    world = root.find("worldbody")
    fixture = world.find(".//body[@name='left_board_fixture']")
    part = world.find("body[@name='assembly_part']")
    if fixture is None or part is None or part.find("freejoint") is None:
        raise ValueError("source has no free pin and wrist-mounted board")
    world.remove(part)
    sleeve = ET.SubElement(fixture, "body", name="screw_axial_sleeve", pos=_numbers([0.,0.,local[2]]))
    ET.SubElement(sleeve, "joint", name=DEPTH, type="slide", axis="0 0 1",
                  limited="true", range="-.003 .006", damping=".2")
    # 2 g of the 120 g moving mass belongs to the nonrotating axial sleeve.
    ET.SubElement(sleeve, "inertial", pos="0 0 .016", mass=".002", diaginertia="2e-8 2e-8 3e-8")
    sleeve.append(part)
    # Center the thread-bearing shank on the real board hole. Preserve the
    # *handle* material pose exactly, including its measured small eccentricity.
    part.attrib.clear()
    part.attrib.update(name="assembly_part", pos="0 0 0")
    part.remove(part.find("freejoint"))
    part.insert(0, ET.Element("joint", name=ANGLE, type="hinge", axis="0 0 1",
                              limited="false", damping=".002", frictionloss=str(TURN_DRAG_NM)))
    handle_pose = dict(pos=_numbers([*local[:2],0.]), quat=_numbers(head_rotation))
    part.find("geom[@name='part_handle']").attrib.update(**handle_pose, mass=".1118")
    part.find("site[@name='part_grasp_center']").attrib.update(handle_pose)
    # The pin fixture's 30 mm shoulder would strike the board before one
    # turn. The screw has a narrower neck through the 10 mm opening; its
    # wider original gripping head still provides a physical end stop.
    neck = part.find("geom[@name='part_shoulder']")
    neck.attrib.pop("pos")
    neck.attrib.update(name="screw_neck", type="capsule", fromto="0 0 .013 0 0 .021",
                       size=".0035", mass=".002")
    part.remove(part.find("site[@name='part_shoulder_seat']"))
    ET.SubElement(part, "site", name="screw_axis", size=".001", rgba="0 0 0 0")
    # Board and screw are no longer on directly adjacent moving bodies, so
    # ordinary native collision masks retain the material shank and head stops.
    key = root.find("keyframe/key[@name='home']")
    key.attrib.pop("qpos")
    preview = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    qa, va = _motor_indices(preview)
    initial_q, initial_v = preview.qpos0.copy(), np.zeros(preview.nv)
    initial_q[qa], initial_v[va] = old.qpos[source_q], old.qvel[source_v]
    initial_v[preview.joint(ANGLE).dofadr[0]] = spin
    initial_v[preview.joint(DEPTH).dofadr[0]] = LEAD_M_PER_RAD * spin
    key.set("qpos", _numbers(initial_q))
    key.set("qvel", _numbers(initial_v))
    xml = ET.tostring(root, encoding="unicode")
    source = dict(provenance, pitch_m_per_turn=PITCH_M_PER_TURN, turn_frictionloss_nm=TURN_DRAG_NM,
                  lead_stiffness_n_m=STIFFNESS_N_PER_M, lead_damping_ns_m=DAMPING_NS_PER_M,
                  measured_handle_offset_in_shank_m=[*map(float,local[:2]),0.],
                  projected_initial_spin_rad_s=spin,
                  initialization="Preserve motor q/v, original handle pose and relative axial spin. "
                                 "Project the screw onto the engaged lead and retain the preceding servo target.",
                  contact_scope="Original finger pad and structure geoms, centered shank, narrow neck and square head; "
                                "board walls, board carrier, fork and table. Original arm envelopes visual only.",
                  reference_backend="native MuJoCo CPU plus mandatory passive generalized forces; "
                                    "device execution must apply the same coupling before each solve")
    return MultiTurnScene(xml, hashlib.sha256(xml.encode()).hexdigest(), tuple(initial_q), tuple(initial_v),
                          tuple(target), tuple(map(int,qa)), tuple(map(int,va)), source, float(preview.opt.timestep))


def build_multiturn_scene(scene, trace, summary, *, source_tick=None, training_source=True):
    """Import a hash-bound measured seated input and its preceding closed-jaw target."""
    from _panda_release_curriculum import _eligible, _scene, _source

    model, description, weight = _scene(scene)
    xml = Path(scene).read_text(encoding="utf8") if isinstance(scene, (str, Path)) else scene.xml
    if hashlib.sha256(xml.encode()).hexdigest() != description.xml_sha256:
        raise ValueError("source model changed during import")
    history, trace_sha = _source(trace, summary, description, weight, training=training_source)
    eligible = _eligible(history, weight)
    if not len(eligible):
        raise ValueError("no physically seated bilateral input in the recorded source")
    tick = int(eligible[len(eligible)//2] if source_tick is None else source_tick)
    if tick not in eligible:
        raise ValueError("requested source input has no bilateral grip and seat witness")
    provenance = dict(source_scene_sha256=description.xml_sha256, trace_sha256=trace_sha, source_tick=tick,
                      original_pad_forces_n=history["pad_forces"][tick+1].tolist(),
                      original_seat_up_n=float(history["seat_n"][tick+1]))
    return _from_measured_input(xml, model, history["qpos"][tick], history["qvel"][tick],
                                np.r_[history["arm_target_q"][tick],0.,0.], provenance)


class NativeMultiTurn:
    """Reusable CPU reference. Targets are left seven, right seven, then two jaws in SI units."""

    def __init__(self, scene, *, wrist_offset_rad=0.):
        self.scene = scene
        self.model = m = mj.MjModel.from_xml_string(scene.xml)
        if (m.nu != 16 or m.nq != 18 or m.nv != 18 or m.neq != 0
                or m.opt.integrator != mj.mjtIntegrator.mjINT_EULER):
            raise ValueError("expected the native Euler two-passive-coordinate screw")
        self.data = mj.MjData(m)
        self.qa, self.va = _motor_indices(m)
        self.angle_q, self.angle_v = int(m.joint(ANGLE).qposadr[0]), int(m.joint(ANGLE).dofadr[0])
        self.slide_q, self.slide_v = int(m.joint(DEPTH).qposadr[0]), int(m.joint(DEPTH).dofadr[0])
        self.joints = m.jnt_range[m.actuator_trnid[:,0]].copy()
        self.kp, self.kd, self.effort = servo_parameters(m)
        self.board = m.site("assembly_entry").id
        self.part = m.site("screw_axis").id
        self.hand = m.site("right_grasp_center").id
        self.handle = m.geom("part_handle").id
        self.screw_body = m.body("assembly_part").id
        self.pad_ids = {m.geom(name).id:i for i,name in enumerate(PAD_NAMES)}
        self._jp, self._jr = np.empty((3,m.nv)), np.empty((3,m.nv))
        self.reset(wrist_offset_rad=wrist_offset_rad)

    def reset(self, *, wrist_offset_rad=0.):
        """A new episode only. The screw and board retain their original engaged coordinates."""
        if not math.isfinite(wrist_offset_rad):
            raise ValueError("wrist reset offset must be finite")
        m, d = self.model, self.data
        mj.mj_resetData(m, d)
        d.qpos[:], d.qvel[:] = self.scene.initial_qpos, self.scene.initial_qvel
        self.motor_target = np.array(self.scene.motor_target)
        if wrist_offset_rad:
            self._offset_wrist(float(wrist_offset_rad))
        mj.mj_forward(m,d)
        return self.state()

    def _offset_wrist(self, offset):
        m, d = self.model, self.data
        mj.mj_fwdPosition(m,d)
        xyz, rot = d.site_xpos[self.hand].copy(), d.site_xmat[self.hand].reshape(3,3).copy()
        initial = d.qpos[self.qa[7:14]].copy()
        right_q, right_v = self.qa[7:13], self.va[7:13]
        wrist = initial[-1] + offset
        if not self.joints[13,0] <= wrist <= self.joints[13,1]:
            raise ValueError("wrist offset outside the physical joint range")
        # Six remaining joints recover the original TCP while j7 is fixed.
        # Small continuation increments avoid crossing a distant IK branch.
        steps = max(1, math.ceil(abs(offset)/.04))
        for level in range(1,steps+1):
            d.qpos[self.qa[13]] = initial[-1] + offset*level/steps
            for iteration in range(61):
                mj.mj_fwdPosition(m,d)
                current = d.site_xmat[self.hand].reshape(3,3)
                diff = xyz-d.site_xpos[self.hand]
                quat = np.empty(4)
                mj.mju_mat2Quat(quat, (rot @ current.T).ravel())
                if quat[0] < 0.:
                    quat *= -1
                angle = np.empty(3)
                mj.mju_quat2Vel(angle, quat, 1.)
                if np.linalg.norm(diff) <= 1e-6 and np.linalg.norm(angle) <= 1e-5:
                    break
                if iteration == 60:
                    raise ValueError("wrist reset cannot preserve the recorded grasp pose")
                mj.mj_jacSite(m,d,self._jp,self._jr,self.hand)
                jac = np.vstack((self._jp[:,right_v], .12*self._jr[:,right_v]))
                dq = jac.T @ np.linalg.solve(jac @ jac.T + 1e-8*np.eye(6), np.r_[diff,.12*angle])
                dq *= min(1., .06/max(np.abs(dq).max(),1e-15))
                d.qpos[right_q] = (d.qpos[right_q]+dq).clip(self.joints[7:13,0],self.joints[7:13,1])
        self.motor_target[7:14] += d.qpos[self.qa[7:14]] - initial
        if np.any(self.motor_target < self.joints[:,0]) or np.any(self.motor_target > self.joints[:,1]):
            raise ValueError("compensated wrist-start servo target exceeds a joint limit")

    def state(self):
        """Current state for fast policy reads. No stepping or Jacobian evaluation."""
        d = self.data
        return dict(time_s=float(d.time), motor_q16=d.qpos[self.qa], motor_v16=d.qvel[self.va],
                    jaw_m=d.qpos[self.qa[14:]], wrist_rad=float(d.qpos[self.qa[13]]),
                    angle_rad=float(d.qpos[self.angle_q]), slide_m=float(d.qpos[self.slide_q]),
                    screw_speed_rad_s=float(d.qvel[self.angle_v]), screw_speed_m_s=float(d.qvel[self.slide_v]))

    def _input(self, target, brake):
        d = self.data
        row = self.state()
        row.update(qpos=d.qpos.copy(), qvel=d.qvel.copy(), ctrl=d.ctrl.copy(), target=target.copy(),
                   board_xyz=d.site_xpos[self.board].copy(), board_rot=d.site_xmat[self.board].reshape(3,3).copy(),
                   part_xyz=d.site_xpos[self.part].copy(), part_rot=d.site_xmat[self.part].reshape(3,3).copy(),
                   right_hand_xyz=d.site_xpos[self.hand].copy(),
                   right_hand_rot=d.site_xmat[self.hand].reshape(3,3).copy(),
                   opposing_torque_applied_nm=float(brake),
                   passive_axial_n=float(d.qfrc_applied[self.slide_v]),
                   passive_lead_torque_nm=float(d.qfrc_applied[self.angle_v]-brake))
        return row

    def _contact_report(self, row):
        # step2 has integrated q/v; cached contact geometry, Jacobian basis
        # and solved forces still belong to the saved physics input.
        m, d = self.model, self.data
        axis, origin = row["board_rot"][:,2], row["board_xyz"]
        normal, torque, slip = np.zeros(2), np.zeros(2), np.zeros(2)
        counts = np.zeros(2,dtype=int)
        other = 0.
        wrench = np.empty(6)
        for i in range(d.ncon):
            contact = d.contact[i]
            a,b = map(int, contact.geom)
            if contact.efc_address < 0 or self.screw_body not in (m.geom_bodyid[a],m.geom_bodyid[b]):
                continue
            screw, peer, sign = (a,b,-1.) if m.geom_bodyid[a]==self.screw_body else (b,a,1.)
            mj.mj_contactForce(m,d,i,wrench)
            frame = contact.frame.reshape(3,3)
            force = sign * (frame.T @ wrench[:3])
            moment = sign * (frame.T @ wrench[3:]) + np.cross(contact.pos-origin, force)
            if screw != self.handle or peer not in self.pad_ids:
                other += moment @ axis
                continue
            pad = self.pad_ids[peer]
            counts[pad] += 1
            normal[pad] += wrench[0]
            torque[pad] += moment @ axis
            mj.mj_jac(m,d,self._jp,self._jr,contact.pos,self.screw_body)
            relative = self._jp @ row["qvel"]
            mj.mj_jac(m,d,self._jp,self._jr,contact.pos,int(m.geom_bodyid[peer]))
            relative -= self._jp @ row["qvel"]
            slip[pad] = max(slip[pad],np.linalg.norm(frame[1:] @ relative))
        if not np.isfinite(np.r_[normal,torque,slip,other]).all() or np.any(normal < 0.):
            raise RuntimeError("invalid co-timed screw contact observation")
        row.update(pad_normal_n=normal, pad_torque_nm=torque, pad_slip_m_s=slip,
                   pad_contact_count=counts, other_contact_torque_nm=float(other))

    def advance(self, target16, ticks, *, opposing_torque_nm=0.):
        """Hold a motor target for several physical steps and observe the last solved input."""
        target = np.asarray(target16, dtype=float)
        if (target.shape != (16,) or not np.isfinite(target).all()
                or np.any(target < self.joints[:,0]) or np.any(target > self.joints[:,1])):
            raise ValueError("expected sixteen finite, in-range physical joint targets")
        if type(ticks) is not int or ticks < 1 or not math.isfinite(opposing_torque_nm) or opposing_torque_nm < 0.:
            raise ValueError("expected positive ticks and a finite nonnegative opposing torque magnitude")
        m, d = self.model,self.data
        start = d.time
        peak_pitch_error = 0.
        for i in range(ticks):
            mj.mj_step1(m,d)
            rate = d.qvel[self.angle_v]
            peak_pitch_error = max(peak_pitch_error, abs(d.qpos[self.slide_q]-LEAD_M_PER_RAD*d.qpos[self.angle_q]))
            twist, axial = passive_thread_forces(d.qpos[self.angle_q],d.qpos[self.slide_q],rate,d.qvel[self.slide_v])
            # Smooth opposing torque is strictly dissipative and zero at rest.
            brake = -opposing_torque_nm*math.tanh(rate/.05)
            d.qfrc_applied[self.angle_v], d.qfrc_applied[self.slide_v] = twist+brake, axial
            d.ctrl[:] = motor_effort(target,d.qpos[self.qa],d.qvel[self.va],d.qfrc_bias[self.va],
                                     self.kp,self.kd,self.effort[:,0],self.effort[:,1])
            if i == ticks-1:
                row = self._input(target,brake)
            mj.mj_step2(m,d)
        if (not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all() or any(w.number for w in d.warning)
                or abs(d.time-start-ticks*m.opt.timestep) > 1e-8):
            raise RuntimeError("invalid multi-turn physical step or native warning")
        self._contact_report(row)
        row.update(next_time_s=float(d.time), next_qpos=d.qpos.copy(), next_qvel=d.qvel.copy(),
                   interval_max_pitch_error_m=float(peak_pitch_error))
        return row

    def step(self, target16, *, opposing_torque_nm=0.):
        return self.advance(target16,1,opposing_torque_nm=opposing_torque_nm)
