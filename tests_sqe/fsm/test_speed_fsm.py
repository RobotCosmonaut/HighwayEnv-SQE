"""FSM tests: speed state of the ego vehicle (DiscreteMetaAction), Highway (e in G2) and Merge (e in G3).

Model: states V0, V1, V2 are the target speed levels of the default target_speeds
v = (20, 25, 30) m/s. Inputs are the five meta-actions; the output is the target speed.
Highway starts in V1 (25 m/s), Merge in V2 (30 m/s).

Coverage (Tian Ch. 10): initial state, synchronizing sequence, all 15 transitions
(state and transition coverage), and transition tours, for each environment.
Each input is applied at the default policy_frequency (1 Hz), i.e. one input per step.
"""
import pytest

from tests_sqe.helpers import (
    FASTER, HIGHWAY, IDLE, LANE_LEFT, LANE_RIGHT, MERGE, SLOWER, make_env,
)

ENVS = [HIGHWAY, MERGE]
SPEED = {0: 20.0, 1: 25.0, 2: 30.0}       # state Vk -> output (target speed, m/s)
INITIAL = {HIGHWAY: 1, MERGE: 2}          # initial state per environment
NAME = {FASTER: "FASTER", SLOWER: "SLOWER", IDLE: "IDLE",
        LANE_LEFT: "LANE_LEFT", LANE_RIGHT: "LANE_RIGHT"}

# Transition table: (state, input) -> next state  (3 states x 5 inputs = 15 transitions)
TRANSITIONS = {
    (0, FASTER): 1, (0, SLOWER): 0, (0, IDLE): 0, (0, LANE_LEFT): 0, (0, LANE_RIGHT): 0,
    (1, FASTER): 2, (1, SLOWER): 0, (1, IDLE): 1, (1, LANE_LEFT): 1, (1, LANE_RIGHT): 1,
    (2, FASTER): 2, (2, SLOWER): 1, (2, IDLE): 2, (2, LANE_LEFT): 2, (2, LANE_RIGHT): 2,
}


def new_env(env_id):
    """No other traffic, so only the inputs under test affect the ego vehicle."""
    return make_env(env_id, vehicles_count=0)


def state(env):
    """Current (state index, output): the vehicle's speed level and target speed."""
    vehicle = env.unwrapped.vehicle
    return int(vehicle.speed_index), float(vehicle.target_speed)


def expected(k):
    return k, SPEED[k]


def synchronize(env):
    """Synchronizing sequence: SLOWER x (len(v) - 1) reaches V0 from any state."""
    for _ in range(len(SPEED) - 1):
        env.step(SLOWER)


def drive_to(env, k):
    """Synchronize to V0, then press FASTER k times to reach Vk."""
    synchronize(env)
    for _ in range(k):
        env.step(FASTER)
    assert state(env) == expected(k), f"could not reach V{k}"


# Initial state -------------------------------------------------------------------

@pytest.mark.parametrize("env_id", ENVS)
def test_initial_state(env_id):
    """Highway starts in V1 (25 m/s); Merge starts in V2 (30 m/s)."""
    env = new_env(env_id)
    assert state(env) == expected(INITIAL[env_id])


# Synchronizing sequence ----------------------------------------------------------

@pytest.mark.parametrize("env_id", ENVS)
@pytest.mark.parametrize("start", [0, 1, 2])
def test_synchronizing_sequence_reaches_v0(env_id, start):
    """SLOWER, SLOWER from any state ends in V0."""
    env = new_env(env_id)
    drive_to(env, start)
    synchronize(env)
    assert state(env) == expected(0)


# Transitions (one test per table cell) -------------------------------------------

@pytest.mark.parametrize("env_id", ENVS)
@pytest.mark.parametrize("current, action, next_state", [
    pytest.param(s, a, n, id=f"V{s}-{NAME[a]}-V{n}") for (s, a), n in TRANSITIONS.items()
])
def test_transition(env_id, current, action, next_state):
    """From state `current`, input `action` leads to `next_state` with its target speed as output."""
    env = new_env(env_id)
    drive_to(env, current)
    env.step(action)
    assert state(env) == expected(next_state)


# Transition tour -----------------------------------------------------------------

# (input, expected next state), each starting from V0. Together they cover all 15 transitions.
# Two sequences rather than one: a Merge episode ends once the ego passes the ramp
# (about 12 steps at these speeds), so one 16-step tour does not fit.
TOURS = {
    "A": [(IDLE, 0), (LANE_LEFT, 0), (LANE_RIGHT, 0), (SLOWER, 0), (FASTER, 1),
          (IDLE, 1), (LANE_LEFT, 1), (LANE_RIGHT, 1), (SLOWER, 0)],
    "B": [(FASTER, 1), (FASTER, 2), (IDLE, 2), (LANE_LEFT, 2), (LANE_RIGHT, 2),
          (FASTER, 2), (SLOWER, 1)],
}


def test_tours_cover_every_transition():
    """Together, the tours exercise each (state, input) pair in the table at least once."""
    visited = set()
    for tour in TOURS.values():
        current = 0
        for action, nxt in tour:
            assert TRANSITIONS[(current, action)] == nxt
            visited.add((current, action))
            current = nxt
    assert visited == set(TRANSITIONS)


@pytest.mark.parametrize("env_id", ENVS)
@pytest.mark.parametrize("tour", list(TOURS))
def test_transition_tour(env_id, tour):
    """A continuous input sequence from V0; state checked after every step."""
    env = new_env(env_id)
    synchronize(env)
    for i, (action, nxt) in enumerate(TOURS[tour], start=1):
        _, _, terminated, truncated, _ = env.step(action)
        assert not (terminated or truncated), f"episode ended at step {i}"
        assert state(env) == expected(nxt), f"step {i}: {NAME[action]}"
