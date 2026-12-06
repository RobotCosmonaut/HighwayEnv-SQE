"""FSM tests: lane state of the ego vehicle (DiscreteMetaAction), Highway (e in G2) and Merge (e in G3).

Highway model: states L0..L3 (lanes_count n = 4, default), L0 = leftmost lane.
    Initial state: random by seed, or Lk when initial_lane_id = k.
Merge model: states L0, L1 (the n = 2 main lanes, default); the ramp lane is not reachable.
    Initial state: L1 (right main lane), fixed.
Inputs are the five meta-actions. LANE_LEFT / LANE_RIGHT move one lane, staying put at the
edges; IDLE, FASTER and SLOWER leave the lane unchanged. Output: the lane after the step,
and whether LANE_LEFT / LANE_RIGHT are available.

Coverage (Tian Ch. 10): initial state, synchronizing sequence, every transition (20 for
Highway, 10 for Merge), available actions per state, and transition tours.
Each input is applied at the default policy_frequency (1 Hz), with no other traffic.
"""
import pytest

from tests_sqe.helpers import (
    FASTER, HIGHWAY, IDLE, LANE_LEFT, LANE_RIGHT, MERGE, SLOWER, make_env,
)

LANES = {HIGHWAY: 4, MERGE: 2}            # number of states n per environment
ENVS = list(LANES)
INPUTS = [LANE_LEFT, LANE_RIGHT, IDLE, FASTER, SLOWER]
NAME = {FASTER: "FASTER", SLOWER: "SLOWER", IDLE: "IDLE",
        LANE_LEFT: "LANE_LEFT", LANE_RIGHT: "LANE_RIGHT"}


def next_lane(k, action, n):
    """The model: (state, input) -> next state."""
    if action == LANE_LEFT:
        return max(k - 1, 0)
    if action == LANE_RIGHT:
        return min(k + 1, n - 1)
    return k


def transitions(env_id):
    n = LANES[env_id]
    return [(env_id, k, a, next_lane(k, a, n)) for k in range(n) for a in INPUTS]


ALL_TRANSITIONS = [
    pytest.param(e, k, a, nxt, id=f"{e}-L{k}-{NAME[a]}-L{nxt}")
    for e in ENVS for (e, k, a, nxt) in transitions(e)
]


def new_env(env_id, **config):
    """No other traffic, so only the inputs under test affect the ego vehicle."""
    return make_env(env_id, vehicles_count=0, **config)


def lane(env):
    """Current state: the lane the ego vehicle is in, which must equal its target lane."""
    vehicle = env.unwrapped.vehicle
    current, target = int(vehicle.lane_index[2]), int(vehicle.target_lane_index[2])
    assert current == target, f"lane change incomplete: in L{current}, target L{target}"
    return current


def lane_actions_available(env):
    """Output: (LANE_LEFT available, LANE_RIGHT available)."""
    available = env.unwrapped.action_type.get_available_actions()
    return LANE_LEFT in available, LANE_RIGHT in available


def synchronize(env, n):
    """Synchronizing sequence: LANE_LEFT x (n - 1) reaches L0 from any lane."""
    for _ in range(n - 1):
        env.step(LANE_LEFT)


def drive_to(env, n, k):
    """Synchronize to L0, then press LANE_RIGHT k times to reach Lk."""
    synchronize(env, n)
    for _ in range(k):
        env.step(LANE_RIGHT)
    assert lane(env) == k, f"could not reach L{k}"


# Initial state -------------------------------------------------------------------

@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_highway_initial_state_set_by_initial_lane_id(k):
    """Highway with initial_lane_id = k starts in Lk."""
    env = new_env(HIGHWAY, initial_lane_id=k)
    assert lane(env) == k


@pytest.mark.parametrize("seed", range(10))
def test_highway_random_initial_state_is_a_model_state(seed):
    """Highway without initial_lane_id starts in one of L0..L3, chosen by the seed."""
    env = new_env(HIGHWAY)
    env.reset(seed=seed)
    assert lane(env) in range(LANES[HIGHWAY])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_merge_initial_state_is_l1(seed):
    """Merge always starts in L1 (right main lane), whatever the seed."""
    env = new_env(MERGE)
    env.reset(seed=seed)
    assert lane(env) == 1


# Synchronizing sequence ----------------------------------------------------------

@pytest.mark.parametrize("env_id, start", [
    pytest.param(e, k, id=f"{e}-L{k}") for e in ENVS for k in range(LANES[e])
])
def test_synchronizing_sequence_reaches_l0(env_id, start):
    """LANE_LEFT x (n - 1) from any lane ends in L0."""
    n = LANES[env_id]
    env = new_env(env_id)
    drive_to(env, n, start)
    synchronize(env, n)
    assert lane(env) == 0


# Transitions (one test per table cell) -------------------------------------------

@pytest.mark.parametrize("env_id, current, action, nxt", ALL_TRANSITIONS)
def test_transition(env_id, current, action, nxt):
    """From lane `current`, input `action` leads to lane `nxt`."""
    env = new_env(env_id)
    drive_to(env, LANES[env_id], current)
    env.step(action)
    assert lane(env) == nxt


# Output: available lane actions per state ----------------------------------------

@pytest.mark.parametrize("env_id, k", [
    pytest.param(e, k, id=f"{e}-L{k}") for e in ENVS for k in range(LANES[e])
])
def test_available_lane_actions(env_id, k):
    """LANE_LEFT is available except in L0; LANE_RIGHT except in L(n-1)."""
    n = LANES[env_id]
    env = new_env(env_id)
    drive_to(env, n, k)
    assert lane_actions_available(env) == (k > 0, k < n - 1)


# Transition tours ----------------------------------------------------------------

# (input, expected next lane), each starting from L0. Together each environment's tours
# cover all its transitions. Merge uses two short tours: its episode ends once the ego
# passes the ramp (about 12 steps).
TOURS = {
    HIGHWAY: {
        "A": [(LANE_LEFT, 0), (IDLE, 0), (FASTER, 0), (SLOWER, 0), (LANE_RIGHT, 1),
              (IDLE, 1), (FASTER, 1), (SLOWER, 1), (LANE_LEFT, 0), (LANE_RIGHT, 1),
              (LANE_RIGHT, 2), (IDLE, 2), (FASTER, 2), (SLOWER, 2), (LANE_LEFT, 1),
              (LANE_RIGHT, 2), (LANE_RIGHT, 3), (IDLE, 3), (FASTER, 3), (SLOWER, 3),
              (LANE_RIGHT, 3), (LANE_LEFT, 2)],
    },
    MERGE: {
        "A": [(LANE_LEFT, 0), (IDLE, 0), (FASTER, 0), (SLOWER, 0), (LANE_RIGHT, 1)],
        "B": [(LANE_RIGHT, 1), (IDLE, 1), (FASTER, 1), (SLOWER, 1), (LANE_RIGHT, 1),
              (LANE_LEFT, 0)],
    },
}
ALL_TOURS = [pytest.param(e, t, id=f"{e}-{t}") for e in TOURS for t in TOURS[e]]


@pytest.mark.parametrize("env_id", ENVS)
def test_tours_cover_every_transition(env_id):
    """Together, an environment's tours exercise each (state, input) pair at least once."""
    n, visited = LANES[env_id], set()
    for tour in TOURS[env_id].values():
        current = 0
        for action, nxt in tour:
            assert next_lane(current, action, n) == nxt
            visited.add((current, action))
            current = nxt
    assert visited == {(k, a) for k in range(n) for a in INPUTS}


@pytest.mark.parametrize("env_id, tour", ALL_TOURS)
def test_transition_tour(env_id, tour):
    """A continuous input sequence from L0; state checked after every step."""
    env = new_env(env_id)
    synchronize(env, LANES[env_id])
    for i, (action, nxt) in enumerate(TOURS[env_id][tour], start=1):
        _, _, terminated, truncated, _ = env.step(action)
        assert not (terminated or truncated), f"episode ended at step {i}"
        assert lane(env) == nxt, f"step {i}: {NAME[action]}"
