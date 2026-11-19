"""Lower tier, Merge (e in G3): partition of v = target_speeds (Table 5, S6.x); same implementation as Highway."""
import pytest

from tests_sqe.helpers import FASTER, MERGE, SLOWER, make_env, speeds, traverse_target_speeds

ENV = MERGE


@pytest.mark.xfail(reason="D016: empty target_speeds fails with IndexError", strict=True)
def test_s6_1_empty_rejected():
    """S6.1 {v : len(v) = 0} -> Rejected."""
    with pytest.raises(ValueError, match="target_speeds"):
        env = make_env(ENV, vehicles_count=0, **speeds([]))
        env.step(FASTER)


@pytest.mark.xfail(reason="D001: single target speed fails with IndexError", strict=True)
@pytest.mark.parametrize("action", [FASTER, SLOWER])
def test_s6_2_single_speed_constant(action):
    """S6.2 {v : len(v) = 1} -> constant target speed; FASTER and SLOWER have no effect."""
    env = make_env(ENV, vehicles_count=0, **speeds([25]))
    env.step(action)
    assert env.unwrapped.vehicle.target_speed == 25


@pytest.mark.parametrize("v", [(20, 25, 30), (22, 24), (10, 20, 30, 40)])
def test_s6_3_increasing_even(v):
    """S6.3 {v : len(v) >= 2 and increasing(v) and evenly_spaced(v)} -> FASTER/SLOWER step through v."""
    down, up = traverse_target_speeds(make_env(ENV, vehicles_count=0, **speeds(v)), v)
    assert down[-1] == v[0]
    assert up == list(v)


@pytest.mark.xfail(reason="D009: FASTER cannot pass an unevenly spaced speed", strict=True)
@pytest.mark.parametrize("v", [(10, 12, 30), (20, 21, 30, 31)])
def test_s6_4_increasing_uneven(v):
    """S6.4 {v : len(v) >= 2 and increasing(v) and not evenly_spaced(v)} -> FASTER/SLOWER step through v."""
    down, up = traverse_target_speeds(make_env(ENV, vehicles_count=0, **speeds(v)), v)
    assert down[-1] == v[0]
    assert up == list(v)


@pytest.mark.xfail(reason="D008: non-increasing target_speeds accepted (FASTER slows the car)", strict=True)
@pytest.mark.parametrize("v", [(30, 25, 20), (20, 30, 25)])
def test_s6_5_not_increasing_rejected(v):
    """S6.5 {v : len(v) >= 2 and not increasing(v)} -> Rejected."""
    with pytest.raises(ValueError, match="target_speeds"):
        make_env(ENV, vehicles_count=0, **speeds(v))
