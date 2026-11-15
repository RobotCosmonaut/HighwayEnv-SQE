import gymnasium as gym
import pytest
from gymnasium.error import NameNotFound, VersionNotFound
import highway_env  # noqa: F401


@pytest.mark.parametrize("env_id, error", [
    ("highwy-v0", NameNotFound),       # misspelled name
    ("highway-v9", VersionNotFound),   # valid name, unregistered version
])
def test_unregistered_environment_rejected(env_id, error):
    with pytest.raises(error):
        gym.make(env_id)