"""Lower tier, Highway (e in G2): partition of c = vehicles_count (Table 4, S1.x)."""
import pytest

from tests_sqe.helpers import HIGHWAY, make_env, other_vehicle_count


@pytest.mark.xfail(reason="D012: negative vehicles_count accepted silently (no validation)", strict=True)
@pytest.mark.parametrize("c", [-1, -14])
def test_s1_1_negative_rejected(c):
    """H-S1.1 {c : c in I and c < 0} -> Rejected."""
    with pytest.raises(ValueError, match="vehicles_count"):
        make_env(HIGHWAY, vehicles_count=c)


def test_s1_2_zero_no_other_vehicles():
    """H-S1.2 {c : c in I and c = 0} -> no other vehicles."""
    env = make_env(HIGHWAY, vehicles_count=0)
    assert other_vehicle_count(env) == 0


@pytest.mark.parametrize("c", [1, 50, 450])
def test_s1_3_within_road_length(c):
    """H-S1.3 {c : c in I and 0 < c <= len_max} -> c other vehicles, all on the road."""
    env = make_env(HIGHWAY, vehicles_count=c)
    assert other_vehicle_count(env) == c
    assert all(v.on_road for v in env.unwrapped.road.vehicles)


@pytest.mark.xfail(reason="D010: vehicles placed beyond the end of the 10,000 m road", strict=True)
@pytest.mark.parametrize("c", [500, 2000])
def test_s1_4_exceeds_road_length(c):
    """H-S1.4 {c : c in I and c > len_max} -> c vehicles on the road, or rejected."""
    try:
        env = make_env(HIGHWAY, vehicles_count=c)
    except ValueError:
        return  # rejected with an error: acceptable
    assert all(v.on_road for v in env.unwrapped.road.vehicles)
