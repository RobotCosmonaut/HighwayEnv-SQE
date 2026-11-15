import gymnasium as gym
import highway_env

spec = gym.spec("merge-generic-v1")
print(spec.id, spec.entry_point)
# merge-generic-v1 highway_env.envs.merge_env:ConnectedLaneMergeGenericEnv

ids = [k for k in gym.registry if str(gym.spec(k).entry_point).startswith("highway_env")]
print(len(ids))   # 32