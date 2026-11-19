"""Top tier: membership of subsets G2 (Highway) and G3 (Merge), and the module counts behind G1-G12."""
from collections import Counter

import gymnasium as gym
import pytest
import highway_env  # noqa: F401

G2 = ["highway-v0", "highway-fast-v0"]
G3 = ["merge-v0", "merge-v1", "merge-generic-v0", "merge-generic-v1"]


def module(env_id):
    """m(e): the module named in e's registered entry point."""
    return str(gym.spec(env_id).entry_point).split(":")[0]


@pytest.mark.parametrize("env_id", G2)
def test_g2_members_created_by_highway_module(env_id):
    """G2 = {e in R : m(e) = envs.highway_env}: each member is registered there and can be created."""
    assert module(env_id) == "highway_env.envs.highway_env"
    gym.make(env_id).reset(seed=0)


@pytest.mark.parametrize("env_id", G3)
def test_g3_members_created_by_merge_module(env_id):
    """G3 = {e in R : m(e) = envs.merge_env}: each member is registered there and can be created."""
    assert module(env_id) == "highway_env.envs.merge_env"
    gym.make(env_id).reset(seed=0)


def test_registered_ids_per_module():
    """The 32 registered IDs fall into 11 modules with the counts used in Table 2 (G2-G12)."""
    ids = [k for k in gym.registry if str(gym.spec(k).entry_point).startswith("highway_env")]
    counts = Counter(module(k).rsplit(".", 1)[-1] for k in ids)
    assert counts == {
        "highway_env": 2, "merge_env": 4, "roundabout_env": 4, "intersection_env": 6,
        "racetrack_env": 6, "parking_env": 3, "exit_env": 2, "u_turn_env": 2,
        "two_way_env": 1, "lane_keeping_env": 1, "random_road_env": 1,
    }
