"""Reproduce each HighwayEnv-SQE defect (D001-D017) and save its output to a text file.

Run from the project root:
    python scripts_sqe/reproduce_defects.py            # all defects
    python scripts_sqe/reproduce_defects.py D001 D017  # selected defects

Each defect writes docs_sqe/defects/defect_NNN_output.txt containing the environment
details, the input, the expected behavior, the observed behavior, and any warnings
or traceback, exactly as produced by the library.
"""
import contextlib
import datetime
import io
import math
import platform
import subprocess
import sys
import traceback
import warnings
from pathlib import Path

import gymnasium as gym
import highway_env  # noqa: F401  (registers the environments)

OUT_DIR = Path("docs_sqe") / "defects"
IDLE, LANE_LEFT, LANE_RIGHT, FASTER, SLOWER = 1, 0, 2, 3, 4


def make(env_id, **config):
    env = gym.make(env_id, config=config)
    env.reset(seed=0)
    return env


def speeds(v, **config):
    return {"action": {"type": "DiscreteMetaAction", "target_speeds": list(v)}, **config}


def times_after_one_step(env):
    env.step(IDLE)
    u = env.unwrapped
    return u.time, u.steps / u.config["simulation_frequency"]


def steps_until_end(env, max_steps=200):
    for k in range(1, max_steps + 1):
        _, _, terminated, truncated, _ = env.step(IDLE)
        if terminated or truncated:
            return k
    return None


# Each defect: (title, input description, expected behavior, function printing observations)
DEFECTS = {}


def defect(id_, title, inputs, expected):
    def register(fn):
        DEFECTS[id_] = (title, inputs, expected, fn)
        return fn
    return register


@defect("D001", "Single target speed raises IndexError",
        "highway-v0, action.target_speeds = [25]",
        "Constant target speed of 25 m/s; FASTER and SLOWER have no effect (S6.2)")
def d001():
    make("highway-v0", **speeds([25]))
    print("Environment created without error.")


@defect("D002", "Merge reward exceeds 1 with three or more lanes",
        "merge-generic-v1, lanes_count = 3, vehicles_count = 0, action IDLE for 5 steps",
        "Reward within [0, 1] (S3.4)")
def d002():
    env = make("merge-generic-v1", lanes_count=3, vehicles_count=0)
    print("Ego lane index:", env.unwrapped.vehicle.lane_index)
    rewards = [round(float(env.step(IDLE)[1]), 4) for _ in range(5)]
    print("Rewards per step:", rewards)
    print("Maximum reward:", max(rewards))


@defect("D003", "vehicles_density = 0 raises ZeroDivisionError",
        "highway-v0, vehicles_density = 0",
        "Rejected with an error identifying vehicles_density (S2.2)")
def d003():
    make("highway-v0", vehicles_density=0)
    print("Environment created without error.")


@defect("D004", "Negative vehicles_density accepted; vehicles stacked behind the ego vehicle",
        "highway-v0, vehicles_density = -1, vehicles_count = 5",
        "Rejected (S2.1)")
def d004():
    env = make("highway-v0", vehicles_density=-1, vehicles_count=5)
    xs = [round(float(v.position[0]), 1) for v in env.unwrapped.road.vehicles]
    print("Environment created without error.")
    print("Ego position (m):", xs[0])
    print("Other vehicle positions (m):", xs[1:])
    print("Vehicles behind the ego vehicle:", sum(x < xs[0] for x in xs[1:]), "of", len(xs) - 1)


@defect("D005", "policy_frequency = 0 raises ZeroDivisionError",
        "highway-v0, policy_frequency = 0, one step",
        "Rejected with an error identifying policy_frequency (S5.1)")
def d005():
    env = make("highway-v0", policy_frequency=0)
    print("Environment created without error; stepping once.")
    env.step(IDLE)
    print("Step completed without error.")


@defect("D006", "Physics time falls behind episode time when 15 mod f != 0",
        "highway-v0, policy_frequency = 2, one step",
        "Physics time matches elapsed episode time (S5.3)")
def d006():
    clock, simulated = times_after_one_step(make("highway-v0", policy_frequency=2, vehicles_count=0))
    print(f"Episode time after one step:  {clock:.4f} s")
    print(f"Physics time after one step:  {simulated:.4f} s")
    print(f"Difference per step:          {clock - simulated:.4f} s")


@defect("D007", "policy_frequency > 15 simulates no physics",
        "highway-v0, policy_frequency = 20, one step",
        "Physics time matches elapsed episode time (S5.4)")
def d007():
    clock, simulated = times_after_one_step(make("highway-v0", policy_frequency=20, vehicles_count=0))
    print(f"Episode time after one step:  {clock:.4f} s")
    print(f"Physics time after one step:  {simulated:.4f} s")


@defect("D008", "Non-increasing target speeds accepted; FASTER lowers the target speed",
        "highway-v0, action.target_speeds = [30, 25, 20], vehicles_count = 0, FASTER x 3",
        "Rejected (S6.5)")
def d008():
    env = make("highway-v0", **speeds([30, 25, 20], vehicles_count=0))
    vehicle = env.unwrapped.vehicle
    print("Environment created without error.")
    targets = [float(vehicle.target_speed)]
    for _ in range(3):
        env.step(FASTER)
        targets.append(float(vehicle.target_speed))
    print("Target speed initially, then after each FASTER:", targets)


@defect("D009", "Unevenly spaced target speeds: FASTER gets stuck",
        "highway-v0, action.target_speeds = [20, 21, 30], vehicles_count = 0, SLOWER x 5 then FASTER x 6",
        "FASTER moves to the next higher speed, reaching 30 m/s (S6.4)")
def d009():
    env = make("highway-v0", **speeds([20, 21, 30], vehicles_count=0))
    vehicle = env.unwrapped.vehicle
    for _ in range(5):
        env.step(SLOWER)
    print("Target speed after SLOWER x 5:", float(vehicle.target_speed))
    targets = []
    for _ in range(6):
        env.step(FASTER)
        targets.append(float(vehicle.target_speed))
    print("Target speed after each FASTER:", targets)


@defect("D010", "Highway vehicles placed beyond the end of the 10,000 m road",
        "highway-v0, vehicles_count = 2000",
        "2000 other vehicles, all on the road (S1.3)")
def d010():
    env = make("highway-v0", vehicles_count=2000)
    vehicles = env.unwrapped.road.vehicles
    print("Other vehicles created:", len(vehicles) - 1)
    print("Vehicles off the road:", sum(not v.on_road for v in vehicles))
    print(f"Front vehicle position: {max(float(v.position[0]) for v in vehicles):.1f} m (road length 10,000 m)")


@defect("D011", "Merge silently drops vehicles above road capacity",
        "merge-generic-v1, vehicles_count = 50",
        "50 other vehicles on the road, excluding the ramp vehicle (S1.3)")
def d011():
    env = make("merge-generic-v1", vehicles_count=50)
    print("Other vehicles created (excluding ego and ramp vehicle):",
          len(env.unwrapped.road.vehicles) - 2, "of 50 requested; no error raised")


@defect("D012", "Negative vehicles_count accepted silently",
        "highway-v0, vehicles_count = -1",
        "Rejected with an error identifying vehicles_count (S1.1)")
def d012():
    env = make("highway-v0", vehicles_count=-1)
    print("Environment created without error.")
    print("Other vehicles created:", len(env.unwrapped.road.vehicles) - 1)


@defect("D013", "lanes_count <= 0 gives misleading errors (different in Highway and Merge)",
        "highway-v0 and merge-generic-v1, lanes_count = 0",
        "Rejected with an error identifying lanes_count (S3.1)")
def d013():
    for env_id in ("highway-v0", "merge-generic-v1"):
        print(f"--- {env_id} ---")
        try:
            make(env_id, lanes_count=0)
            print("Environment created without error.")
        except Exception as error:  # report each environment's error, then continue
            print(f"{type(error).__name__}: {error}")


@defect("D014", "duration <= 0 accepted; episode ends after one step",
        "highway-v0, duration = 0",
        "Rejected (S4.1)")
def d014():
    env = make("highway-v0", duration=0, vehicles_count=0)
    print("Environment created without error.")
    print("Steps until the episode ended:", steps_until_end(env))


@defect("D015", "Negative policy_frequency accepted; episode time runs backward",
        "highway-v0, policy_frequency = -1, one step",
        "Rejected with an error identifying policy_frequency (S5.1)")
def d015():
    env = make("highway-v0", policy_frequency=-1, vehicles_count=0)
    print("Environment created without error.")
    env.step(IDLE)
    print("Episode time after one step:", env.unwrapped.time, "s")


@defect("D016", "Empty target speeds raise IndexError",
        "highway-v0, action.target_speeds = []",
        "Rejected with an error identifying target_speeds (S6.1)")
def d016():
    make("highway-v0", **speeds([]))
    print("Environment created without error.")


@defect("D017", "Floating-point clock accumulation adds one extra step",
        "highway-v0, duration = 1, policy_frequency = 10 (and 15)",
        "Episode ends after ceil(t * f) steps: 10 (and 15) (S4.3)")
def d017():
    for f in (10, 15):
        env = make("highway-v0", duration=1, policy_frequency=f, vehicles_count=0)
        steps = steps_until_end(env)
        print(f"f = {f}: expected {math.ceil(1 * f)} steps, episode ended after {steps} steps; "
              f"episode time = {env.unwrapped.time!r} s")
    total = 0.0
    for _ in range(10):
        total += 1 / 10
    print(f"Sum of 1/10 ten times = {total!r} (< 1.0, so the episode continues one more step)")


def commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


def run(id_):
    title, inputs, expected, fn = DEFECTS[id_]
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
        with warnings.catch_warnings():
            warnings.simplefilter("always")
            warnings.showwarning = lambda m, c, f, l, file=None, line=None: print(
                warnings.formatwarning(m, c, f, l, line), end="")
            try:
                fn()
            except Exception:
                traceback.print_exc(file=buffer)
    header = (
        f"{id_}: {title}\n"
        f"Generated: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n"
        f"Commit:    {commit()}\n"
        f"Platform:  {platform.platform()}, Python {platform.python_version()}, "
        f"gymnasium {gym.__version__}\n"
        f"Input:     {inputs}\n"
        f"Expected:  {expected}\n"
        f"{'-' * 78}\nObserved:\n"
    )
    path = OUT_DIR / f"defect_{id_[1:]}_output.txt"
    path.write_text(header + buffer.getvalue(), encoding="utf-8")
    return path


def main():
    selected = [a.upper() for a in sys.argv[1:]] or list(DEFECTS)
    unknown = [d for d in selected if d not in DEFECTS]
    if unknown:
        sys.exit(f"Unknown defect ID(s): {', '.join(unknown)}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for id_ in selected:
        print(f"{id_}: {run(id_)}")


if __name__ == "__main__":
    main()
