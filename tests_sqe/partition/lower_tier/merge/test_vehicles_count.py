"""Lower tier, Merge (e in G3): partition of c = vehicles_count (Table 5, S1.x).

Merge always creates the ego vehicle and one ramp vehicle; c counts highway vehicles only.
"""
import pytest

from tests_sqe.helpers import MERGE, make_env, other_vehicle_count

FIXED = 2  # ego vehicle + ramp vehicle


@pytest.mark.xfail(reason="D012: negative vehicles_count accepted silently (no validation)", strict=True)
@pytest.mark.parametrize("c", [-1, -14])
def test_s1_1_negative_rejected(c):
    """M-S1.1 {c : c in I and c < 0} -> Rejected."""
    with pytest.raises(ValueError, match="vehicles_count"):
        make_env(MERGE, vehicles_count=c)


def test_s1_2_zero_ramp_vehicle_only():
    """M-S1.2 {c : c in I and c = 0} -> no highway vehicles; ego and ramp vehicle only."""
    env = make_env(MERGE, vehicles_count=0)
    assert other_vehicle_count(env, FIXED) == 0


@pytest.mark.parametrize("c", [
    1,
    3,
    pytest.param(50, marks=pytest.mark.xfail(
        reason="D011: vehicles above road capacity silently dropped", strict=True)),
])
def test_s1_3_positive_count(c):
    """M-S1.3 {c : c in I and c > 0} -> c other vehicles on the road (excluding ramp vehicle).

    50 is a large representative: it checks that a valid but large count is honored.
    """
    env = make_env(MERGE, vehicles_count=c)
    assert other_vehicle_count(env, FIXED) == c
    assert all(v.on_road for v in env.unwrapped.road.vehicles)
