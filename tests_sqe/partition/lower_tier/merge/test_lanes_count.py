"""Lower tier, Merge (e in G3): partition of n = lanes_count (Table 5, S3.x)."""
import pytest

from tests_sqe.helpers import IDLE, LANE_LEFT, LANE_RIGHT, MERGE, make_env


def main_lane_count(env):
    return len(env.unwrapped.road.network.graph["a"]["b"])


def rewards_over_episode(env, max_steps=100):
    rewards = []
    for _ in range(max_steps):
        _, reward, terminated, truncated, _ = env.step(IDLE)
        rewards.append(reward)
        if terminated or truncated:
            break
    return rewards


@pytest.mark.xfail(reason="D013: lanes_count <= 0 not validated; fails later with a KeyError", strict=True)
@pytest.mark.parametrize("n", [0, -1])
def test_s3_1_non_positive_rejected(n):
    """M-S3.1 {n : n in I and n <= 0} -> Rejected."""
    with pytest.raises(ValueError, match="lane"):
        make_env(MERGE, lanes_count=n)


def test_s3_2_single_main_lane_no_lane_changes():
    """M-S3.2 {n : n in I and n = 1} -> single main lane; lane changes not available."""
    env = make_env(MERGE, lanes_count=1, vehicles_count=0)
    assert main_lane_count(env) == 1
    for _ in range(100):
        available = env.unwrapped.action_type.get_available_actions()
        assert LANE_LEFT not in available and LANE_RIGHT not in available
        _, _, terminated, truncated, _ = env.step(IDLE)
        if terminated or truncated:
            break


def test_s3_3_two_lanes_reward_normalized():
    """M-S3.3 {n : n in I and n = 2} -> 2 main lanes; reward within [0, 1]."""
    env = make_env(MERGE, lanes_count=2, vehicles_count=0)
    assert main_lane_count(env) == 2
    assert all(0.0 <= r <= 1.0 for r in rewards_over_episode(env))


@pytest.mark.xfail(reason="D002: right-lane reward not normalized for more than 2 lanes", strict=True)
@pytest.mark.parametrize("n", [3, 4])
def test_s3_4_three_or_more_lanes_reward_normalized(n):
    """M-S3.4 {n : n in I and n >= 3} -> n main lanes; reward within [0, 1]."""
    env = make_env(MERGE, lanes_count=n, vehicles_count=0)
    assert main_lane_count(env) == n
    assert all(0.0 <= r <= 1.0 for r in rewards_over_episode(env))
