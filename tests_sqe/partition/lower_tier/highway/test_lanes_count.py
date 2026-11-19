"""Lower tier, Highway (e in G2): partition of n = lanes_count (Table 4, S3.x)."""
import pytest

from tests_sqe.helpers import HIGHWAY, LANE_LEFT, LANE_RIGHT, make_env


def lane_count(env):
    graph = env.unwrapped.road.network.graph
    return len(graph["0"]["1"])


@pytest.mark.xfail(reason="D013: lanes_count <= 0 not validated; fails later with a numpy error", strict=True)
@pytest.mark.parametrize("n", [0, -1, -13])
def test_s3_1_non_positive_rejected(n):
    """H-S3.1 {n : n in I and n <= 0} -> Rejected."""
    with pytest.raises(ValueError, match="lane"):
        make_env(HIGHWAY, lanes_count=n)


def test_s3_2_single_lane_no_lane_changes():
    """H-S3.2 {n : n in I and n = 1} -> single lane; lane changes not available."""
    env = make_env(HIGHWAY, lanes_count=1, vehicles_count=0)
    assert lane_count(env) == 1
    available = env.unwrapped.action_type.get_available_actions()
    assert LANE_LEFT not in available and LANE_RIGHT not in available


@pytest.mark.parametrize("n", [2, 3, 4, 6])
def test_s3_3_multi_lane(n):
    """H-S3.3 {n : n in I and n >= 2} -> n lanes created."""
    env = make_env(HIGHWAY, lanes_count=n, vehicles_count=0)
    assert lane_count(env) == n
