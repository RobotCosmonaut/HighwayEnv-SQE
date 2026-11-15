"""Shared helpers for the SQE test suites (commit 37c84a3)."""
import gymnasium as gym
import highway_env  # noqa: F401  (registers the environments)


def make_env(env_id="highway-v0", **config):
    """Create an environment with config overrides and start a seeded episode."""
    env = gym.make(env_id, config=config)
    env.reset(seed=0)
    return env