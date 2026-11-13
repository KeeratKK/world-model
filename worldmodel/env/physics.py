"""Physics for the 2D environment: config, state, and the step function.

Conventions:
- Units are pixels and timesteps. Positions are in px, velocities in px/step, and accelerations in
  px/step^2.
- The origin is the top-left corner. x points right and y points DOWN, the same as image arrays.
  So gravity is +y and the UP action is -y.
- Side view: gravity acts on both the agent and the ball. The agent's thrust is stronger than
  gravity, so it can hover and fly upward.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NOOP, UP, DOWN, LEFT, RIGHT = range(5)
ACTION_DIRECTIONS = np.array(
    [[0.0, 0.0], [0.0, -1.0], [0.0, 1.0], [-1.0, 0.0], [1.0, 0.0]]
)
NUM_ACTIONS = len(ACTION_DIRECTIONS)


@dataclass(frozen=True)
class PhysicsConfig:
    arena_size: float = 64.0
    agent_radius: float = 5.0
    ball_radius: float = 4.0
    agent_mass: float = 2.0
    ball_mass: float = 1.0
    gravity: float = 0.15  # px/step^2, applied to both bodies in +y
    thrust: float = 0.5  # px/step^2, agent acceleration from a non-NOOP action
    drag: float = 0.02  # fraction of velocity lost per step
    restitution: float = 0.9  # bounciness for wall and agent-ball hits (1 = perfectly elastic)
    max_speed: float = 4.0  # kept below ball_radius so nothing can skip through a wall in one step
    solver_iterations: int = 8  # times the collision + wall fixes are repeated each step (see step())


@dataclass
class State:
    agent_pos: np.ndarray  # shape (2,), [x, y]
    agent_vel: np.ndarray
    ball_pos: np.ndarray
    ball_vel: np.ndarray

    def copy(self) -> State:
        return State(
            self.agent_pos.copy(), self.agent_vel.copy(), self.ball_pos.copy(), self.ball_vel.copy()
        )

    def as_vector(self) -> np.ndarray:
        """[agent_x, agent_y, agent_vx, agent_vy, ball_x, ball_y, ball_vx, ball_vy]"""
        return np.concatenate([self.agent_pos, self.agent_vel, self.ball_pos, self.ball_vel])


def random_state(rng: np.random.Generator, cfg: PhysicsConfig, max_ball_speed: float = 2.0) -> State:
    """Agent at rest and ball moving, at random non-overlapping positions."""
    min_gap = cfg.agent_radius + cfg.ball_radius + 1.0
    while True:
        agent_pos = rng.uniform(cfg.agent_radius, cfg.arena_size - cfg.agent_radius, size=2)
        ball_pos = rng.uniform(cfg.ball_radius, cfg.arena_size - cfg.ball_radius, size=2)
        if np.linalg.norm(agent_pos - ball_pos) >= min_gap:
            break
    ball_vel = rng.uniform(-max_ball_speed, max_ball_speed, size=2)
    return State(agent_pos, np.zeros(2), ball_pos, ball_vel)

def step(state: State, action: int, cfg: PhysicsConfig) -> State:
    """Advance the world by one timestep. Return a NEW State and leave `state` unchanged.

    YOUR TASK (roadmap step 1). A suggested order within one step:

      1. Forces -> velocities. The agent gets `cfg.thrust * ACTION_DIRECTIONS[action]`, and both
         bodies get `cfg.gravity` in +y.
      2. Drag: multiply both velocities by (1 - cfg.drag).
      3. Speed cap: if a body's speed is above cfg.max_speed, rescale its velocity down to it.
      4. Positions: pos += vel. Updating velocity before position is "semi-implicit Euler".
         Worth thinking about why it is more stable than updating position first.
      Then repeat steps 5 and 6 together `cfg.solver_iterations` times:
      5. Agent-ball collision: if the discs overlap, (a) push them apart along the line between their
         centres, sharing the push by inverse mass, then (b) if they are moving toward each other,
         apply an impulse along that line using cfg.restitution. To learn the formula, search for
         "impulse-based collision response between two circles".
      6. Walls: if a body is past a wall, move it back to exactly radius distance from that wall,
         and set that velocity component to point away from the wall, scaled by cfg.restitution.
         Doing walls last means nothing ends a step outside the arena.

      Why repeat? When the agent pushes the ball into the floor, fixing the overlap pushes the ball
      into the wall, and then fixing the wall pushes it back into the agent. A single pass leaves
      them overlapping by several pixels. Repeating the pair converges, and this is how real physics
      engines resolve contacts too ("iterative constraint solver").

    The tests in tests/test_env.py are the spec. Run: pytest tests/test_env.py
    """
    state = state.copy()

    # Apply thrust & gravity
    state.agent_vel += (cfg.thrust * ACTION_DIRECTIONS[action])
    state.agent_vel[1] += cfg.gravity
    state.ball_vel[1] += cfg.gravity

    # Apply drag
    state.agent_vel *= (1 - cfg.drag)
    state.ball_vel *= (1 - cfg.drag)

    # Clamp Speed if Necessary
    agent_speed = np.linalg.norm(state.agent_vel)
    if agent_speed > cfg.max_speed:
        state.agent_vel *= cfg.max_speed / agent_speed

    ball_speed = np.linalg.norm(state.ball_vel)
    if ball_speed > cfg.max_speed:
        state.ball_vel *= cfg.max_speed / ball_speed

    # Update Position
    state.agent_pos += state.agent_vel
    state.ball_pos += state.ball_vel

    # Iterate
    for _ in range(cfg.solver_iterations):

        # Check for collision
        distance = np.linalg.norm(state.agent_pos - state.ball_pos)
        if distance < cfg.agent_radius + cfg.ball_radius:
            # If the centres coincide there is no direction to push along, so pick one (avoids NaN)
            if distance > 0:
                collision_normal = (state.ball_pos - state.agent_pos) / distance
            else:
                collision_normal = np.array([1.0, 0.0])
            overlap = cfg.agent_radius + cfg.ball_radius - distance

            w_agent = 1.0 / cfg.agent_mass
            w_ball = 1.0 / cfg.ball_mass

            state.agent_pos -= collision_normal * (overlap * w_agent / (w_agent + w_ball))
            state.ball_pos += collision_normal * (overlap * w_ball / (w_ball + w_agent))

            # Check to see if they are moving towards each other
            v_normal = np.dot(state.ball_vel - state.agent_vel, collision_normal)
            if v_normal < 0:
                impulse_magnitude = (-(1 + cfg.restitution) * v_normal / (w_agent + w_ball))

                state.agent_vel -= impulse_magnitude * collision_normal * w_agent
                state.ball_vel += impulse_magnitude * collision_normal * w_ball

        # Check for either body being past the walls
        objects = [(state.agent_pos, state.agent_vel, cfg.agent_radius), (state.ball_pos, state.ball_vel, cfg.ball_radius)]

        for position, velocity, radius in objects:
            min_pos = radius
            max_pos = cfg.arena_size - radius

            for axis in range(2):
                if position[axis] < min_pos:
                    position[axis] = min_pos

                    if velocity[axis] < 0:
                        velocity[axis] *= -cfg.restitution

                if position[axis] > max_pos:
                    position[axis] = max_pos

                    if velocity[axis] > 0:
                        velocity[axis] *= -cfg.restitution

    return state
