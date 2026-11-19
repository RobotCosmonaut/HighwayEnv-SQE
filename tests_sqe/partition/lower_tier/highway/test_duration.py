"""Lower tier, Highway (e in G2): partition of t = duration (Table 4, S4.x). f held at default 1."""
import pytest

from tests_sqe.helpers import HIGHWAY, make_env, steps_expected, steps_until_end


@pytest.mark.xfail(reason="D014: duration <= 0 accepted; episode ends after one step", strict=True)
@pytest.mark.parametrize("t", [0, -5])
def test_s4_1_non_positive_rejected(t):
    """H-S4.1 {t : t in F and t <= 0} -> Rejected."""
    with pytest.raises(ValueError, match="duration"):
        make_env(HIGHWAY, duration=t)


@pytest.mark.parametrize("t", [0.5, 1.0])
def test_s4_2_within_one_step(t):
    """H-S4.2 {t : t in F and 0 < t <= 1/f} -> episode ends after one step."""
    env = make_env(HIGHWAY, duration=t, vehicles_count=0)
    steps, terminated, truncated = steps_until_end(env)
    assert (steps, terminated, truncated) == (1, False, True)


@pytest.mark.parametrize("t", [1.0001, 2.5, 5, 40])
def test_s4_3_beyond_one_step(t):
    """H-S4.3 {t : t in F and t > 1/f} -> episode ends when time >= t."""
    env = make_env(HIGHWAY, duration=t, vehicles_count=0)
    steps, terminated, truncated = steps_until_end(env)
    assert (steps, terminated, truncated) == (steps_expected(t, 1), False, True)
