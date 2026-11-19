"""Lower tier, Highway (e in G2): partition of d = vehicles_density (Table 4, S2.x)."""
import pytest

from tests_sqe.helpers import HIGHWAY, make_env


def traffic_span(env):
    """Distance from the first to the last non-ego vehicle."""
    u = env.unwrapped
    xs = [v.position[0] for v in u.road.vehicles if v is not u.vehicle]
    return max(xs) - min(xs)


@pytest.mark.xfail(reason="D004: negative vehicles_density accepted; vehicles stacked", strict=True)
@pytest.mark.parametrize("d", [-1.0, -0.5])
def test_s2_1_negative_rejected(d):
    """H-S2.1 {d : d in F and d < 0} -> Rejected."""
    with pytest.raises(ValueError, match="vehicles_density"):
        make_env(HIGHWAY, vehicles_density=d)


@pytest.mark.xfail(reason="D003: vehicles_density = 0 raises ZeroDivisionError", strict=True)
def test_s2_2_zero_rejected():
    """H-S2.2 {d : d in F and d = 0} -> Rejected."""
    with pytest.raises(ValueError, match="vehicles_density"):
        make_env(HIGHWAY, vehicles_density=0)


@pytest.mark.parametrize("d", [0.5, 1.5, 2.0])
def test_s2_3_positive_spacing_scales(d):
    """H-S2.3 {d : d in F and d > 0} -> spacing scaled by 1/d (relative to d = 1)."""
    baseline = traffic_span(make_env(HIGHWAY, vehicles_density=1.0))
    span = traffic_span(make_env(HIGHWAY, vehicles_density=d))
    assert span == pytest.approx(baseline / d, rel=0.01)
