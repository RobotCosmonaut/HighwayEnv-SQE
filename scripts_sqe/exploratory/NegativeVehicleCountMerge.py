import gymnasium as gym, highway_env
env = gym.make("merge-generic-v1", config={"vehicles_count": -1})
env.reset(seed=0)
print(len(env.unwrapped.road.vehicles) - 2)  # minus ego and ramp vehicle