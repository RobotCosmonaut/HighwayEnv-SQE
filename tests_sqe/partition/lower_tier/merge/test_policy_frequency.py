"""Lower tier, Merge (e in G3): partition of f = policy_frequency (Table 5, S5.x); same implementation as Highway."""
import pytest

from tests_sqe.helpers import IDLE, MERGE, clock_and_simulated_time, make_env

ENV = MERGE


@pytest.mark.xfail(reason="D005/D015: policy_frequency <= 0 accepted (0 fails at step; < 0 runs time backward)",
                   strict=True)
@pytest.mark.parametrize("f", [0, -1])
def test_s5_1_non_positive_rejected(f):
    """S5.1 {f : f in F and f <= 0} -> Rejected."""
    with pytest.raises(ValueError, match="policy_frequency"):
        make_env(ENV, policy_frequency=f)


def _times_after_one_step(f):
    env = make_env(ENV, policy_frequency=f, vehicles_count=0)
    env.step(IDLE)
    return clock_and_simulated_time(env)


@pytest.mark.parametrize("f", [1, 2.5, 3, 5, 15])
def test_s5_2_divides_15(f):
    """S5.2 {f : f in F and f > 0 and 15 mod f = 0} -> elapsed time equals simulated time."""
    clock, simulated = _times_after_one_step(f)
    assert simulated == pytest.approx(clock)


@pytest.mark.xfail(reason="D006: clock runs ahead of simulated time", strict=True)
@pytest.mark.parametrize("f", [2, 4, 7])
def test_s5_3_non_divisor_below_15(f):
    """S5.3 {f : f in F and 0 < f < 15 and 15 mod f != 0} -> elapsed time equals simulated time."""
    clock, simulated = _times_after_one_step(f)
    assert simulated == pytest.approx(clock)


@pytest.mark.xfail(reason="D007: no physics frames run; vehicle frozen", strict=True)
@pytest.mark.parametrize("f", [20, 30])
def test_s5_4_above_15(f):
    """S5.4 {f : f in F and f > 15} -> elapsed time equals simulated time."""
    clock, simulated = _times_after_one_step(f)
    assert simulated == pytest.approx(clock)
