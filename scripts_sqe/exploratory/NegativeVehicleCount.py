import gymnasium
import highway_env
from matplotlib import pyplot as plt

# D012: negative vehicles_count is accepted silently and treated as 0
for env_id, extra in [("highway-v0", 1), ("merge-generic-v1", 2)]:  # extra = ego (+ ramp vehicle)
    env = gymnasium.make(env_id, render_mode="rgb_array",
                         config={"vehicles_count": -14, "lanes_count": 3})
    env.reset(seed=0)
    for _ in range(3):
        env.step(env.unwrapped.action_type.actions_indexes["IDLE"])
    others = len(env.unwrapped.road.vehicles) - extra
    print(f"{env_id}: environment created without error; other vehicles = {others}")
    plt.imshow(env.render()); plt.title(env_id); plt.show()