"""Top tier: evidence for |R| = 32 and the module mapping m(e)."""
import gymnasium as gym
import highway_env  # noqa: F401


def test_registry_contains_32_highway_env_ids():
    ids = [k for k in gym.registry if str(gym.spec(k).entry_point).startswith("highway_env")]
    assert len(ids) == 32


def test_merge_generic_v1_entry_point():
    assert gym.spec("merge-generic-v1").entry_point == (
        "highway_env.envs.merge_env:ConnectedLaneMergeGenericEnv"
    )