"""Shared helpers for the SQE test suites (HighwayEnv commit 37c84a3)."""
import math

import gymnasium as gym
import highway_env  # noqa: F401  (registers the environments)

HIGHWAY = "highway-v0"          # representative of top-tier subset G2
MERGE = "merge-generic-v1"      # representative of top-tier subset G3

IDLE, LANE_LEFT, LANE_RIGHT, FASTER, SLOWER = 1, 0, 2, 3, 4


def make_env(env_id=HIGHWAY, **config):
    """Create an environment with config overrides and start a seeded episode."""
    env = gym.make(env_id, config=config)
    env.reset(seed=0)
    return env


def speeds(v):
    """Config fragment setting target_speeds (v)."""
    return {"action": {"type": "DiscreteMetaAction", "target_speeds": list(v)}}


def other_vehicle_count(env, fixed=1):
    """Vehicles on the road excluding the `fixed` ones (ego = 1; Merge ego + ramp = 2)."""
    return len(env.unwrapped.road.vehicles) - fixed


def steps_until_end(env, action=IDLE, max_steps=500):
    """Step with a fixed action until the episode ends; return (steps, terminated, truncated)."""
    for k in range(1, max_steps + 1):
        _, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            return k, terminated, truncated
    return max_steps, False, False


def clock_and_simulated_time(env):
    """Elapsed episode time (env.time) and time actually simulated (frames x 1/sim_freq)."""
    u = env.unwrapped
    return u.time, u.steps / u.config["simulation_frequency"]


def traverse_target_speeds(env, v):
    """Press SLOWER to the bottom, then FASTER to the top.

    Returns (down, up): the distinct target speeds visited in each phase.
    Correct behavior: down ends at v[0]; up visits every speed in v, in order.
    """
    vehicle = env.unwrapped.vehicle

    def run(action, n):
        seen = [float(vehicle.target_speed)]
        for _ in range(n):
            env.step(action)
            target = float(vehicle.target_speed)
            if target != seen[-1]:
                seen.append(target)
        return seen

    down = run(SLOWER, len(v) + 2)
    up = run(FASTER, 2 * len(v) + 2)
    return down, up


def steps_expected(t, f):
    """Steps until truncation: the first k with k/f >= t, i.e. ceil(t * f)."""
    return max(1, math.ceil(t * f))
