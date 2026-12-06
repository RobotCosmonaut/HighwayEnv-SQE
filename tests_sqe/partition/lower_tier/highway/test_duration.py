"""Lower tier, Highway (e in G2): partition of t = duration with f = policy_frequency (Table 4, S4.x).

S4.2 and S4.3 depend on both t and f (1/f is the length of one step), so representatives
are (t, f) pairs that vary both variables.
"""
import pytest

from tests_sqe.helpers import HIGHWAY, make_env, steps_expected, steps_until_end


def run(t, f):
    """Steps until the episode ends, and how it ended, for duration t and policy frequency f."""
    env = make_env(HIGHWAY, duration=t, policy_frequency=f, vehicles_count=0)
    return steps_until_end(env)


@pytest.mark.xfail(reason="D014: duration <= 0 accepted; episode ends after one step", strict=True)
@pytest.mark.parametrize("t, f", [(0, 1), (-5, 1), (0, 10)])
def test_s4_1_non_positive_rejected(t, f):
    """H-S4.1 {t : t in F and t <= 0} -> Rejected, for any f."""
    with pytest.raises(ValueError, match="duration"):
        make_env(HIGHWAY, duration=t, policy_frequency=f)


@pytest.mark.parametrize("t, f", [(0.5, 1), (1.0, 1), (0.2, 5), (2, 0.5), (4, 0.25)])
def test_s4_2_within_one_step(t, f):
    """H-S4.2 {t : t in F and 0 < t <= 1/f} -> episode ends after one step."""
    assert run(t, f) == (1, False, True)


@pytest.mark.parametrize("t, f", [
    (1.0001, 1), (2.5, 1), (40, 1),        # default f
    (0.5, 4), (10, 0.5), (1, 3), (1, 5), (2, 10),
    pytest.param(1, 10, marks=pytest.mark.xfail(
        reason="D017: floating-point clock accumulation adds one extra step", strict=True)),
    pytest.param(1, 15, marks=pytest.mark.xfail(
        reason="D017: floating-point clock accumulation adds one extra step", strict=True)),
])
def test_s4_3_beyond_one_step(t, f):
    """H-S4.3 {t : t in F and t > 1/f} -> episode ends at the first step at which elapsed time >= t,
    i.e. after ceil(t * f) steps."""
    assert run(t, f) == (steps_expected(t, f), False, True)
