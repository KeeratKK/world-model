"""Error against prediction horizon: the main evaluation for every dynamics model in the project.

Recipe:
1. Cut each episode into evaluation windows: a true starting state s0, the next H true actions,
   and the H+1 true states those actions produced.
2. A predictor (a learned model's rollout, or a trivial baseline) gets s0 and the actions, and
   returns H+1 predicted states. It never sees a true state after s0.
3. Measure the position error in pixels at every step k = 0..H, separately for the agent and the
   ball, and average over windows. Step k=1 is the one-step error.

Why trivial baselines: "1.3 px error after 20 steps" means nothing on its own. Next to "an
object that never moves is 15 px off" and "constant velocity is 4 px off", it says how much the
model actually learned.

Windows are also split by whether the true trajectory contains an agent-ball contact. Collisions
are discontinuities (velocities change abruptly within one step), so that is where smooth models
should struggle. Steps 5, 6 and 8 reuse all of this for the pixel-based models.

All arrays are NumPy here: evaluation is about measuring, not gradients.
"""

from __future__ import annotations

import numpy as np

from worldmodel.data.stats import contact_mask_from_states
from worldmodel.env.physics import PhysicsConfig

# Which state columns hold each body's (x, y) position. See State.as_vector().
BODIES = {"agent": slice(0, 2), "ball": slice(4, 6)}


def make_eval_windows(
    states: np.ndarray, actions: np.ndarray, horizon: int, stride: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cut (N, T+1, 8) states and (N, T) actions into windows that start every `stride` steps.

    A window starting at time t0 is: s0 = states[e, t0], the actions at t0 .. t0+H-1, and the true
    states at t0 .. t0+H. Start times are 0, stride, 2*stride, ... for as long as the whole window
    fits inside the episode, and every episode uses the same start times.

    Returns s0 (M, 8), actions (M, H), true (M, H+1, 8), with M = N * (number of start times).
    Deterministic, with no sampling, so every model is scored on exactly the same windows.
    """

    _, T = actions.shape
    start_times = np.arange(0, T - horizon + 1, stride)

    s0, acts, ground_truth = [], [], []
    for t0 in start_times:
        s0.append(states[:, t0])
        acts.append(actions[:, t0:t0 + horizon])
        ground_truth.append(states[:, t0:t0 + horizon + 1])

    s0 = np.concatenate(s0, axis=0)
    acts = np.concatenate(acts, axis=0)
    ground_truth = np.concatenate(ground_truth, axis=0)

    return s0, acts, ground_truth


# Both take s0 (M, 8) and actions (M, H), and return predicted states (M, H+1, 8), with [:, 0] == s0.
def zero_motion(s0: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """Predict that the state never changes. Any learned model must beat this by a wide margin."""

    _, H = actions.shape
    return np.repeat(s0[:, np.newaxis, :], H + 1, axis=1)


def constant_velocity(s0: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """Each body keeps its starting velocity forever: no gravity, drag, thrust or collisions.

    After k steps: position = starting position + k * starting velocity, and the velocity entries
    stay at their starting values. A learned model has to capture gravity, drag and thrust to beat
    this, even at short horizons.
    """

    _, H = actions.shape
    k = np.arange(H + 1, dtype=s0.dtype)[None, :, None] # Gives shape of (1, H + 1, 1)

    agent_pos, agent_vel = s0[:, :2], s0[:, 2:4]
    ball_pos, ball_vel = s0[:, 4:6], s0[:, 6:8]

    # Broadcasting (M, 1, 2) with (1, H + 1, 1) to get (M, H + 1, 2)
    agent_pred_pos = agent_pos[:, None, :] + k * agent_vel[:, None, :]
    ball_pred_pos = ball_pos[:, None, :] + k * ball_vel[:, None, :]

    agent_pred_vel = np.repeat(agent_vel[:, None, :], H + 1, axis=1)
    ball_pred_vel = np.repeat(ball_vel[:, None, :], H + 1, axis=1)

    return np.concatenate([agent_pred_pos, agent_pred_vel, ball_pred_pos, ball_pred_vel], axis=2)


BASELINES = {"zero_motion": zero_motion, "const_velocity": constant_velocity}

def position_errors(pred: np.ndarray, true: np.ndarray) -> dict[str, np.ndarray]:
    """Euclidean position error in px for each body: {"agent": (M, H+1), "ball": (M, H+1)}.

    pred and true are both (M, H+1, 8).
    """

    errors = {}
    for body_name, pos_slice in BODIES.items():
        pred_pos = pred[:, :, pos_slice]
        true_pos = true[:, :, pos_slice]

        errors[body_name] = np.linalg.norm(pred_pos - true_pos, axis=-1)

    return errors


def horizon_curves(pred: np.ndarray, true: np.ndarray, cfg: PhysicsConfig) -> dict:
    """Mean error at every step, per body, over all windows and the contact / no-contact subsets.

    A window "has a contact" if the agent and ball touch in ANY of its true states.

    Returns:
        {
            "n_windows": M,
            "n_contact": number of windows with a contact,
            "agent": {"all": [...], "contact": [...], "no_contact": [...]},
            "ball":  {"all": [...], "contact": [...], "no_contact": [...]},
        }
    Each curve is a plain Python list of H+1 floats (so it can go straight into JSON); entry k is
    the mean error after k steps, so entry 0 is always 0. A subset with no windows gives None.
    """

    M, _, _ = pred.shape
    errors = position_errors(pred, true)
    contacts_masks = contact_mask_from_states(true, cfg).any(axis=1)

    stats = {
        "n_windows": int(M),
        "n_contact": int(contacts_masks.sum())
    }

    for body_name, _ in BODIES.items():
        stats[body_name] = {}

        stats[body_name]["all"] = errors[body_name].mean(axis=0).tolist()

        stats[body_name]["contact"] = errors[body_name][contacts_masks].mean(axis=0).tolist() if contacts_masks.any() else None
        stats[body_name]["no_contact"] = errors[body_name][~contacts_masks].mean(axis=0).tolist() if (~contacts_masks).any() else None

    return stats
