"""Feedback for the right Panda wrist and two fingers in a multiturn task.

Physics supplies the unwrapped workpiece rotation relative to the moving board.
The policy has two jointly optimized readouts. A signed wrist drive and a symmetric
absolute finger opening are recomputed from measured state and optional last
applied command on every decision.
No recorded commands, episode clock, regrasp counter or controller phase is used.
"""

import math

import numpy as np

from _panda_assembly_sgs import TerminalCEM


FEATURES = ("bias", "wrist_position", "wrist_rate", "finger_opening", "finger_rate",
            "finger_asymmetry", "bilateral_normal", "pad_imbalance", "workpiece_turn",
            "workpiece_rate", "angle_remaining", "wrist_position_times_opening")
OUTPUTS = ("normalized_wrist_speed", "normalized_absolute_finger_opening")
MEMORY = ("previous_wrist_command", "previous_finger_command")
PARAMETER_COUNT = (len(FEATURES) + len(MEMORY)) * len(OUTPUTS)
PARAMETER_BOUND = 6.
SCHEMA = "panda-multiturn-feedback-v1"
SEARCH_SCHEMA = "panda-multiturn-policy-search-v1"


def observation(wrist_rad, wrist_rate_rad_s, finger_m, finger_rate_m_s, pad_normal_n,
                part_turn_rad, part_rate_rad_s, goal_turn_rad, *, wrist_limits_rad=(-2.8973, 2.8973)):
    """Return [...,12] NumPy features; each finger/load channel has trailing width 2.

    Wrist angle is the actual seventh right joint. Workpiece angle (positive
    for advance) and goal are relative to the same engaged start. Use each
    pad's solved compressive normal on the workpiece, in newtons. Other
    channels are measured at that same physics input. Scalars may broadcast.
    """
    limits = np.asarray(wrist_limits_rad, dtype=float)
    if limits.shape != (2,) or not np.isfinite(limits).all() or limits[1] <= limits[0]:
        raise ValueError("expected increasing physical wrist limits in radians")
    finger, velocity, pad = (np.asarray(x, dtype=float) for x in (finger_m, finger_rate_m_s, pad_normal_n))
    if any(x.shape[-1:] != (2,) for x in (finger, velocity, pad)) or np.any(pad < 0.):
        raise ValueError("need two finger positions, velocities and nonnegative normal loads")
    wrist, rate, left, right, vl, vr, nl, nr, turn, spin, goal = np.broadcast_arrays(
        wrist_rad, wrist_rate_rad_s, finger[..., 0], finger[..., 1], velocity[..., 0], velocity[..., 1],
        pad[..., 0], pad[..., 1], part_turn_rad, part_rate_rad_s, goal_turn_rad)
    if not all(np.isfinite(x).all() for x in (wrist, rate, left, right, vl, vr, nl, nr, turn, spin, goal)):
        raise ValueError("multiturn policy requires finite measurements")
    # The 35 mm per-finger target span and force/rate scales are SI
    # normalizations. Both readouts can learn either sign for every channel.
    wrist = np.clip((2.*wrist-limits.sum())/(limits[1]-limits[0]), -1., 1.)
    opening = np.clip((left+right)/.035-1., -1., 1.)
    columns = (np.ones_like(wrist), wrist, np.tanh(rate/2.), opening,
               np.tanh((vl+vr)/.15), np.tanh((left-right)/.006),
               np.tanh(np.minimum(nl, nr)/8.), np.tanh((nl-nr)/8.),
               np.tanh(turn/math.tau), np.tanh(spin/2.), np.tanh((goal-turn)/.75), wrist*opening)
    return np.stack(columns, axis=-1)


def _parameters(params):
    p = np.asarray(params, dtype=float)
    if (p.shape[-1:] != (PARAMETER_COUNT,) or not np.isfinite(p).all()
            or np.any(np.abs(p) > PARAMETER_BOUND)):
        raise ValueError(f"expected {PARAMETER_COUNT} finite coefficients within +/-{PARAMETER_BOUND:g}")
    return p


def policy_action(params, obs, previous_action=None):
    """Return [...,2] in [-1,1]. Each policy may serve one world or a batch.

    The runner maps output 0 to a signed, bounded wrist servo offset. Both finger
    targets in metres are .0175*(1+output[1]). For obs[P,N,12], params[P,28]
    applies candidate p to all N training starts in its row. Feed back the last
    normalized applied command (or omit it for zero memory). Reset memory at
    every new episode. Its four recurrent coefficients are learned by search.
    """
    p = _parameters(params)
    obs = np.asarray(obs, dtype=float)
    if obs.shape[-1:] != (len(FEATURES),) or not np.isfinite(obs).all():
        raise ValueError("unexpected multiturn observation shape or values")
    if previous_action is None:
        previous_action = np.zeros((*obs.shape[:-1], len(MEMORY)))
    else:
        previous_action = np.asarray(previous_action, dtype=float)
        if (previous_action.shape[-1:] != (len(MEMORY),) or not np.isfinite(previous_action).all()
                or np.any(np.abs(previous_action) > 1.)):
            raise ValueError("previous action must contain the two normalized applied commands")
        previous_action = np.broadcast_to(previous_action, (*obs.shape[:-1], len(MEMORY)))
    inputs = np.concatenate((obs, previous_action), axis=-1)
    lead = p.shape[:-1]
    if len(lead) < obs.ndim-1 and lead == obs.shape[:len(lead)]:
        lead += (1,)*(obs.ndim-1-len(lead))
    weights = p.reshape(*lead, len(OUTPUTS), inputs.shape[-1])
    return np.tanh((weights*inputs[..., None, :]).sum(axis=-1))


def policy_payload(params):
    p = _parameters(params)
    if p.ndim != 1:
        raise ValueError("freeze one multiturn policy at a time")
    return dict(schema=SCHEMA, features=list(FEATURES), memory=list(MEMORY), outputs=list(OUTPUTS), parameters=p.tolist())


def load_policy(data):
    if (data["schema"] != SCHEMA or data["features"] != list(FEATURES)
            or data["memory"] != list(MEMORY) or data["outputs"] != list(OUTPUTS)):
        raise ValueError("multiturn policy observation or motor contract differs")
    p = _parameters(data["parameters"])
    if p.ndim != 1:
        raise ValueError("expected one frozen multiturn policy")
    return p.copy()


class MultiturnSearch:
    """Rank real rollout scores of policies on identical, ordered training starts.

    Candidate zero is the current search mean. A Gaussian in unconstrained
    coordinates maps smoothly into the physical policy's bounded coefficients.
    The diagonal CEM advances by one generation after a complete paired panel.
    """

    def __init__(self, seed=271401, population=16, *, initial_std=1.4, min_std=.12,
                 elite_fraction=.25, smoothing=.65, max_generations=64, initial_policy=None):
        if type(max_generations) is not int or max_generations < 1:
            raise ValueError("positive integer search generation budget required")
        self.max_generations = max_generations
        mean = np.zeros(PARAMETER_COUNT)
        if initial_policy is not None:
            initial = _parameters(initial_policy)
            if initial.shape != mean.shape or np.any(np.abs(initial) >= PARAMETER_BOUND):
                raise ValueError("expected one policy strictly inside the search bounds")
            mean = PARAMETER_BOUND*np.arctanh(initial/PARAMETER_BOUND)
        self._cem = TerminalCEM(mean, initial_std, seed, population=population,
                                elite_fraction=elite_fraction, smoothing=smoothing, min_std=min_std)
        self._outstanding = None
        self.last_winner = None
        self._panel = None

    @staticmethod
    def _bound(latent):
        return PARAMETER_BOUND * np.tanh(latent/PARAMETER_BOUND)

    @property
    def mean(self):
        """Freeze for evaluation; a new mixture of elites need not have been rolled out."""
        return self._bound(self._cem.mean)

    @property
    def generation(self):
        return self._cem.generation

    def ask(self):
        if self.generation >= self.max_generations:
            raise ValueError("multiturn search generation budget exhausted")
        self._outstanding = self._bound(self._cem.ask())
        return self._outstanding.copy()

    def tell(self, candidates, train_scores, *, split, train_ids=None):
        """Supply [candidate,start] measured fitness, higher is better, once per ask.

        If ordered training reset IDs are supplied, bind and verify the panel on
        later generations. Fitness is supplied by the physical scorer; exact
        ties carry equal elite weight, and a completely flat panel does not
        shift or narrow the search distribution.
        """
        if split != "train":
            raise ValueError("only training rollouts may update the policy search")
        p = _parameters(candidates)
        if self._outstanding is None or not np.array_equal(p, self._outstanding):
            raise ValueError("must score the complete outstanding candidate batch")
        score = np.asarray(train_scores, dtype=float)
        if score.ndim == 1:
            score = score[:, None]
        if score.ndim != 2 or score.shape[0] != len(p) or score.shape[1] < 1 or not np.isfinite(score).all():
            raise ValueError("expected a finite physical score per candidate and common training start")
        panel = None if train_ids is None else tuple(train_ids)
        if (panel is not None and (len(panel) != score.shape[1] or any(type(x) not in (int, str) for x in panel))
                or self._panel is not None and self._panel != panel):
            raise ValueError("training reset IDs disagree with the ordered rollout panel")
        means = score.mean(1)
        if not np.isfinite(means).all():
            raise ValueError("nonfinite mean rollout fitness")
        # TerminalCEM consumes binary panels and uses only elite ranks. These
        # pairwise comparisons preserve the exact ordering and ties of the
        # continuous physical returns without inventing task successes.
        ranks = means[:, None] >= means[None, :]
        winner = int(np.argmax(means))
        evaluated = p[winner].copy()
        self._cem.tell(self._cem.ask(), ranks)
        self._panel = panel
        self._outstanding = None
        self.last_winner = evaluated
        return dict(generation=self.generation, candidates=len(p), training_starts=score.shape[1],
                    physical_rollouts=int(score.size), mean_scores=means.tolist(), winner_index=winner,
                    winner_mean_score=float(means[winner]), winner=policy_payload(evaluated))

    def snapshot(self):
        return dict(schema=SEARCH_SCHEMA, policy_schema=SCHEMA, max_generations=self.max_generations,
                    cem=self._cem.snapshot(), train_ids=self._panel,
                    last_winner=None if self.last_winner is None else policy_payload(self.last_winner))

    @classmethod
    def restore(cls, data):
        if data.get("schema") != SEARCH_SCHEMA or data.get("policy_schema") != SCHEMA:
            raise ValueError("unknown multiturn search checkpoint")
        out = cls(max_generations=data["max_generations"])
        cem = TerminalCEM.restore(data["cem"])
        if cem.mean.shape != (PARAMETER_COUNT,) or cem.generation > out.max_generations:
            raise ValueError("invalid multiturn search dimension or generation")
        out._cem = cem
        if data["cem"]["pending"] is not None:
            out._outstanding = out._bound(cem.ask())
        out._panel = None if data["train_ids"] is None else tuple(data["train_ids"])
        out.last_winner = None if data["last_winner"] is None else load_policy(data["last_winner"])
        return out
