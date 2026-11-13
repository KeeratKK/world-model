"""Spec for the step-1 environment. The physics tests fail until physics.step is implemented."""

from dataclasses import replace

import numpy as np
import pytest

from worldmodel.env import HeldRandomPolicy, PhysicsConfig, PhysicsEnv, State, render
from worldmodel.env import physics
from worldmodel.env.physics import NOOP, RIGHT, random_state
from worldmodel.env.render import AGENT_COLOR, BACKGROUND_COLOR, BALL_COLOR

CFG = PhysicsConfig()


def make_state(agent_pos, ball_pos, agent_vel=(0, 0), ball_vel=(0, 0)) -> State:
    arr = lambda v: np.array(v, dtype=np.float64)
    return State(arr(agent_pos), arr(agent_vel), arr(ball_pos), arr(ball_vel))


def kinetic_energy(s: State, cfg: PhysicsConfig) -> float:
    return 0.5 * cfg.agent_mass * s.agent_vel @ s.agent_vel + 0.5 * cfg.ball_mass * s.ball_vel @ s.ball_vel


def random_rollout(cfg: PhysicsConfig, seed: int, steps: int, policy=True):
    rng = np.random.default_rng(seed)
    s = random_state(rng, cfg)
    pol = HeldRandomPolicy(rng)
    states = [s]
    for _ in range(steps):
        s = physics.step(s, pol() if policy else NOOP, cfg)
        states.append(s)
    return states


# --- Rendering (these pass now) ---

def test_render_shape_and_colors():
    s = make_state(agent_pos=(20, 20), ball_pos=(44, 44))
    img = render(s, CFG)
    assert img.shape == (64, 64, 3) and img.dtype == np.uint8
    assert tuple(img[20, 20]) == AGENT_COLOR  # img[row=y, col=x]
    assert tuple(img[44, 44]) == BALL_COLOR
    assert tuple(img[0, 0]) == BACKGROUND_COLOR


def test_reset_is_deterministic():
    a, _ = PhysicsEnv().reset(seed=123)
    b, _ = PhysicsEnv().reset(seed=123)
    assert np.array_equal(a, b)


# --- Physics (these pass once physics.step is implemented) ---

def test_step_does_not_mutate_input():
    s = make_state(agent_pos=(20, 20), ball_pos=(44, 44), ball_vel=(1, 1))
    before = s.as_vector().copy()
    physics.step(s, RIGHT, CFG)
    assert np.array_equal(s.as_vector(), before)


def test_gravity_pulls_ball_down():
    s = make_state(agent_pos=(10, 10), ball_pos=(40, 20))
    for _ in range(5):
        s = physics.step(s, NOOP, CFG)
    assert s.ball_vel[1] > 0 and s.ball_pos[1] > 20


def test_thrust_moves_agent():
    cfg = replace(CFG, gravity=0.0)
    s = make_state(agent_pos=(20, 32), ball_pos=(50, 50))
    for _ in range(5):
        s = physics.step(s, RIGHT, cfg)
    assert s.agent_vel[0] > 0 and s.agent_pos[0] > 20
    assert abs(s.agent_pos[1] - 32) < 1e-9


def test_speed_is_capped():
    # Constant thrust and no collisions: the agent should accelerate up to max_speed and stop there.
    cfg = replace(CFG, gravity=0.0, drag=0.0, arena_size=1000.0)
    s = make_state(agent_pos=(20, 500), ball_pos=(900, 900))
    for _ in range(30):
        s = physics.step(s, RIGHT, cfg)
        assert np.linalg.norm(s.agent_vel) <= cfg.max_speed + 1e-6
    assert np.linalg.norm(s.agent_vel) == pytest.approx(cfg.max_speed)


def test_ball_speed_is_capped():
    # A ball falling freely in a tall arena should reach max_speed and stop accelerating.
    cfg = replace(CFG, drag=0.0, arena_size=1000.0)
    s = make_state(agent_pos=(900, 20), ball_pos=(20, 20))
    for _ in range(60):
        s = physics.step(s, NOOP, cfg)
        assert np.linalg.norm(s.ball_vel) <= cfg.max_speed + 1e-6
    assert np.linalg.norm(s.ball_vel) == pytest.approx(cfg.max_speed)


@pytest.mark.parametrize("seed", range(5))
def test_bodies_stay_in_arena(seed):
    for s in random_rollout(CFG, seed=seed, steps=500):
        for pos, r in ((s.agent_pos, CFG.agent_radius), (s.ball_pos, CFG.ball_radius)):
            assert np.all(pos >= r - 1e-6) and np.all(pos <= CFG.arena_size - r + 1e-6)


@pytest.mark.parametrize("seed", range(5))
def test_bodies_do_not_overlap(seed):
    min_dist = CFG.agent_radius + CFG.ball_radius
    for s in random_rollout(CFG, seed=seed, steps=500):
        # Small tolerance: a wall can squeeze bodies together slightly in a corner.
        assert np.linalg.norm(s.agent_pos - s.ball_pos) >= min_dist - 0.5


def test_head_on_collision_pushes_ball():
    cfg = replace(CFG, gravity=0.0, drag=0.0)
    s = make_state(agent_pos=(20, 32), ball_pos=(32, 32), agent_vel=(3, 0))
    for _ in range(4):  # enough to collide, not enough for the ball to reach the far wall
        s = physics.step(s, NOOP, cfg)
    assert s.ball_vel[0] > 0, "the ball should be knocked to the right"
    assert s.agent_vel[0] < 3, "the agent should lose speed in the hit"


def test_coincident_centres_do_not_produce_nan():
    s = make_state(agent_pos=(32, 32), ball_pos=(32, 32))
    s = physics.step(s, NOOP, CFG)
    assert np.all(np.isfinite(s.as_vector()))
    assert np.linalg.norm(s.agent_pos - s.ball_pos) > 0


def test_elastic_world_does_not_gain_energy():
    cfg = replace(CFG, gravity=0.0, drag=0.0, restitution=1.0)
    states = random_rollout(cfg, seed=1, steps=500, policy=False)
    e0 = kinetic_energy(states[0], cfg)
    assert all(kinetic_energy(s, cfg) <= e0 * (1 + 1e-6) for s in states)


def test_drag_dissipates_energy():
    cfg = replace(CFG, gravity=0.0, drag=0.05)
    states = random_rollout(cfg, seed=2, steps=100, policy=False)
    assert kinetic_energy(states[-1], cfg) < 0.5 * kinetic_energy(states[0], cfg)


def test_same_seed_same_trajectory():
    a = random_rollout(CFG, seed=7, steps=200)
    b = random_rollout(CFG, seed=7, steps=200)
    assert all(np.array_equal(x.as_vector(), y.as_vector()) for x, y in zip(a, b))
