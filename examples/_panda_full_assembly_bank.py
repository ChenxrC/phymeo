"""Physical starts for dual-Panda assembly and per-completed-episode SGS sampling."""
import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from _panda_assembly_sgs import StateSampler, uniform_validation
from _panda_pickup_resets import initial_state, reset_bank


STAGES = ("fork", "gripped", "transport", "near_hole", "shallow_insert", "seated")


@dataclass(frozen=True)
class ResetRow:
    state_id: str
    stage: str
    source_tick: int | None
    qpos: np.ndarray
    qvel: np.ndarray
    target: np.ndarray
    bias: np.ndarray


@dataclass(frozen=True)
class ResetBatch:
    split: str
    bank_sha256: str
    indices: tuple
    episode_ids: tuple
    rows: tuple


@dataclass(frozen=True)
class AssemblyBank:
    train: tuple
    holdout: tuple
    digest: str
    manifest: dict

    def validation(self, worlds, seed=271309):
        """A fixed balanced fork cohort; row zero always uses the original nominal reset."""
        order = uniform_validation(len(self.holdout), worlds, seed)
        matches = np.flatnonzero(order == 0)
        if len(matches):
            first = matches[0]
            order[0], order[first] = order[first], order[0]
        else:
            order[0] = 0
        return _batch(self, "holdout", order, 0, f"paired-{seed}")


def _batch(bank, split, indices, start, stream):
    table = bank.train if split == "train" else bank.holdout
    indices = tuple(map(int, indices))
    ids = tuple(f"{split}/{bank.digest}/{stream}/{i}" for i in range(start, start + len(indices)))
    return ResetBatch(split, bank.digest, indices, ids, tuple(table[i] for i in indices))


def _row(name, stage, tick, q, v, target, motor_bias):
    q = np.array(q, dtype=float, copy=True)
    if any(np.shape(x) != (n,) or not np.isfinite(x).all()
           for x, n in zip((q, v, target), (23, 22, 16), strict=True)):
        raise ValueError("invalid assembly state, velocity or motor target")
    norm = np.linalg.norm(q[19:23])
    if abs(norm - 1.) > 1e-5:
        raise ValueError("invalid recorded free-pin quaternion")
    # Preserve a nominal FP64 declaration byte-for-byte. Quantized trajectory rotations
    # sometimes need a unit FP64 representation for the public native reset contract.
    if abs(norm*norm - 1.) > 64 * np.finfo(float).eps:
        q[19:23] /= norm
    # Initialize the first PD command with all sixteen biases at this exact reset.
    bias = motor_bias(q, v)
    if bias.shape != (16,) or not np.isfinite(bias).all():
        raise ValueError("invalid motor bias at the declared assembly reset")
    arrays = [np.frombuffer(np.asarray(x, dtype="<f8").tobytes(), dtype="<f8")
              for x in (q, v, target, bias)]
    return ResetRow(name, stage, tick, *arrays)


def _stage_indices(a, weight):
    # Entry force at endpoint i lives in the receipt at i+1. Require both adjacent
    # commands in the same phase, so the stored preceding arm/jaw target is unambiguous.
    phase = a["phase"][:-1]
    interior = phase == a["phase"][1:]
    grip = np.min(a["pad_forces"][1:], axis=1) >= .02 * weight
    rail_off = abs(a["support_n"][1:]) <= .05 * weight
    other_off = abs(a["other_up_n"][1:]) <= .05 * weight
    seat = a["seat_n"][1:]
    carry = grip & rail_off & other_off & (abs(seat) <= .05*weight) & (a["pad_up_n"][1:] > 0.)
    z = a["part_xyz"][:-1, 2] - a["part_xyz"][0, 2]
    depth, lateral, tilt = (a[k][:-1] for k in ("depth_m", "lateral_m", "tilt_rad"))
    at_hole = (lateral <= .003) & (tilt <= np.deg2rad(3.))
    masks = (
        (phase == "lift") & grip & (z < .025),
        (phase == "transfer") & carry & (z >= .025) & (lateral > .01),
        (phase == "insert") & carry & at_hole & (depth >= -.04) & (depth < 0),
        (phase == "insert") & grip & rail_off & at_hole & (depth >= 0) & (depth < .008),
        (phase == "seat") & grip & rail_off & (seat >= .02*weight) & (depth >= .008)
        & (depth <= .012) & (lateral <= .0009) & (tilt <= np.deg2rad(2.)),
    )
    return {stage: np.flatnonzero(interior & mask) for stage, mask in zip(STAGES[1:], masks, strict=True)}


def _trace(path, summary, scene, weight):
    if summary is None:
        name = path.name.removesuffix("closed.npz")
        summary = path.with_name(name + "summary.json")
    receipt = json.loads(Path(summary).read_text(encoding="utf8"))
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if (sha != receipt["trace_sha256"]["closed"] or receipt["model_sha256"] != scene.xml_sha256
            or not receipt["score"]["success"] or not np.isclose(receipt["weight_n"], weight)
            or receipt["timestep_s"] != scene.timestep):
        raise ValueError("trace, model or load does not match the successful closed-run receipt")
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        if str(data["model_sha256"].item()) != scene.xml_sha256:
            raise ValueError("trace has a different scene binding")
        sizes = dict(time_s=(), qpos=(23,), qvel=(22,), contact_qpos=(23,), contact_time_s=(),
                     arm_target_q=(14,), pad_forces=(2,), pad_up_n=(),
                     support_n=(), seat_n=(), other_up_n=(), depth_m=(), lateral_m=(), tilt_rad=(),
                     part_xyz=(3,))
        n = receipt["steps_per_world"] + 1
        a = {k: data[k] for k in sizes}
        for k, tail in sizes.items():
            if a[k].shape != (n, *tail) or a[k].dtype.kind != "f" or not np.isfinite(a[k]).all():
                raise ValueError(f"invalid recorded channel {k}")
        a["phase"] = data["phase"].astype(str)
    if (a["phase"].shape != (n,) or a["phase"][0] != "initial" or a["time_s"][0] != 0.
            or not np.allclose(np.diff(a["time_s"]), scene.timestep, rtol=.005, atol=1e-8)
            or not np.array_equal(a["contact_qpos"][1:], a["qpos"][:-1])
            or not np.allclose(a["contact_time_s"][1:], a["time_s"][:-1], atol=1e-8, rtol=0.)):
        raise ValueError("contact receipts do not match the sampled input states and times")
    return a, sha


@dataclass(frozen=True)
class _SavedScene:
    xml: str
    xml_sha256: str
    timestep: float
    home: np.ndarray

    def initial_state(self):
        from phymeo.backends.mujoco_runtime import MuJoCoInitialState

        return MuJoCoInitialState(self.home, np.zeros(22))


def build_bank(scene, closed_trace, *, summary=None, per_stage=12, seed=271301):
    """Build from a GraspInsertScene or its recorded XML path, and a successful closed trace."""
    import mujoco as mj

    if type(per_stage) is not int or per_stage < 1:
        raise ValueError("per_stage must be a positive integer")
    from_file = isinstance(scene, (str, Path))
    xml = Path(scene).read_text(encoding="utf8") if from_file else scene.xml
    xml_sha = hashlib.sha256(xml.encode()).hexdigest()
    model = mj.MjModel.from_xml_string(xml)
    if from_file:
        home = model.key_qpos[model.key("home").id].copy()
        scene = _SavedScene(xml, xml_sha, float(model.opt.timestep), home)
    if xml_sha != scene.xml_sha256:
        raise ValueError("scene XML digest differs from declaration")
    if (model.nq, model.nv, model.nu) != (23, 22, 16):
        raise ValueError("expected dual-Panda free pin and sixteen motors")
    d = mj.MjData(model)
    weight = float(model.body("assembly_part").mass[0]) * np.linalg.norm(model.opt.gravity)
    a, trace_sha = _trace(Path(closed_trace), summary, scene, weight)

    def motor_bias(q, v):
        d.qpos[:], d.qvel[:] = q, v
        mj.mj_fwdPosition(model, d)
        mj.mj_fwdVelocity(model, d)
        return d.qfrc_bias[:16].copy()

    def fork_row(name, state):
        return _row(name, "fork", None, state.q, state.v, state.q[:16], motor_bias)

    # The nominal start is reserved for evaluation. Offset starts use independently
    # seeded, disjoint yaw strata and the original two-rail geometry certificate.
    train = [fork_row(case["id"], initial_state(scene, case)) for case in reset_bank("train")]
    holdout = [fork_row("holdout-nominal", scene.initial_state())]
    holdout.extend(fork_row(case["id"], initial_state(scene, case)) for case in reset_bank("holdout"))
    rng = np.random.default_rng(seed)
    for stage, eligible in _stage_indices(a, weight).items():
        if len(eligible) < per_stage:
            raise ValueError(f"{stage} has {len(eligible)} qualifying physical endpoints, requested {per_stage}")
        # Sample one endpoint from each time stratum to cover the phase without duplicates.
        for chunk in np.array_split(eligible, per_stage):
            i = int(rng.choice(chunk))
            # arm_target_q[i] was held on the step into endpoint i. All admitted trace stages
            # use precisely zero target for each finger in the closed physical controller.
            target = np.r_[a["arm_target_q"][i], 0., 0.]
            train.append(_row(f"train/{trace_sha}/{i}", stage, i, a["qpos"][i],
                              a["qvel"][i], target, motor_bias))

    rows = (*train, *holdout)
    if len({r.state_id for r in rows}) != len(rows):
        raise ValueError("duplicate physical reset ID")
    def record(r):
        digest = hashlib.sha256()
        for x in (r.qpos, r.qvel, r.target, r.bias):
            digest.update(x.tobytes())
        return dict(state_id=r.state_id, stage=r.stage, source_tick=r.source_tick, sha256=digest.hexdigest())
    manifest = dict(schema="panda-full-assembly-bank-v1", scene_sha256=scene.xml_sha256,
                    trace_sha256=trace_sha, seed=seed, per_stage=per_stage,
                    bias_basis="All sixteen motor biases from the declared reset qpos and qvel.",
                    train=[record(r) for r in train], holdout=[record(r) for r in holdout])
    if {r["sha256"] for r in manifest["train"]} & {r["sha256"] for r in manifest["holdout"]}:
        raise ValueError("training and held-out reset states overlap")
    binding = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return AssemblyBank(tuple(train), tuple(holdout), binding, manifest)


class AssemblySampler:
    """The full-assembly SGS arm uses AlphaNIST weights epsilon + sqrt(p * (1 - p))."""

    def __init__(self, bank, *, mode="sgs", seed=271303, history=100, epsilon=None):
        if mode not in ("sgs", "uniform"):
            raise ValueError("expected sgs or uniform")
        self.bank, self.seed, self.mode = bank, seed, mode
        method = "alphanist" if mode == "sgs" else "uniform"
        self.sampler = StateSampler(len(bank.train), seed, mode=method, history=history, epsilon=epsilon)
        self.completed = 0
        self.interrupted = 0
        self.pending = None

    def _training_batch(self, indices):
        return _batch(self.bank, "train", indices, self.completed + self.interrupted, f"{self.mode}-{self.seed}")

    def sample(self, worlds):
        if self.pending is None:
            self.pending = self._training_batch(self.sampler.sample(worlds))
        elif len(self.pending.rows) != worlds:
            raise ValueError("finish the outstanding training batch before changing its width")
        return self.pending

    def update(self, batch, terminal_success):
        if (self.pending is None or batch.split != "train" or batch.bank_sha256 != self.bank.digest
                or batch.episode_ids != self.pending.episode_ids or batch.indices != self.pending.indices):
            raise ValueError("terminal results must match the outstanding training episodes")
        if len(terminal_success) != len(batch.indices):
            raise ValueError("one outcome is required for each outstanding episode")
        settled = [(idx, outcome) for idx, outcome in zip(batch.indices, terminal_success, strict=True)
                   if outcome is not None]
        if settled:
            ids, outcomes = zip(*settled, strict=True)
            self.sampler.update(ids, outcomes)
        self.completed += len(settled)
        self.interrupted += len(batch.indices) - len(settled)
        self.pending = None

    def snapshot(self):
        return dict(bank_sha256=self.bank.digest, mode=self.mode, seed=self.seed, completed=self.completed,
                    interrupted=self.interrupted,
                    pending=None if self.pending is None else list(self.pending.indices), sampler=self.sampler.snapshot())

    @classmethod
    def restore(cls, bank, state):
        if state["bank_sha256"] != bank.digest:
            raise ValueError("sampler checkpoint belongs to a different reset bank")
        sampler = StateSampler.restore(state["sampler"])
        methods = {"alphanist": "sgs", "uniform": "uniform"}
        mode = methods.get(sampler.mode)
        if mode is None or state.get("mode", mode) != mode:
            raise ValueError("checkpoint does not use the declared AlphaNIST or uniform sampler")
        obj = cls(bank, mode=mode, seed=state["seed"], history=sampler.history, epsilon=sampler.epsilon)
        if sampler.n_states != len(bank.train) or state["completed"] != int(sampler.visits.sum()):
            raise ValueError("bank size or completed-episode count has changed")
        obj.sampler, obj.completed = sampler, int(state["completed"])
        obj.interrupted = state.get("interrupted", 0)
        if type(obj.interrupted) is not int or obj.interrupted < 0:
            raise ValueError("invalid count of numerically interrupted episodes")
        if state["pending"] is not None:
            ids = np.asarray(state["pending"])
            if (ids.ndim != 1 or not ids.size or ids.dtype.kind not in "iu" or
                    np.any(ids < 0) or np.any(ids >= len(bank.train))):
                raise ValueError("invalid pending training episode indices")
            obj.pending = obj._training_batch(ids)
        return obj
