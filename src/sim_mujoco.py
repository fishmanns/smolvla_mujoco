import mujoco.viewer
from numpy import random
from lerobot.envs import make_env
from mujoco import MjData, MjModel
import mujoco.viewer
from .world.env import _World, SO101Env


def getEnv():
    env_suite, = make_env("./world", trust_remote_code=True).values()
    env, = env_suite.values()
    return env

def main():
    env_list = getEnv()
    env: SO101Env = env_list.envs[0]
    env.reset()

    mj_model: MjModel = env._world.model
    mj_data: MjData = env._world.data

    with mujoco.viewer.launch_passive(mj_model, mj_data) as viewer:
        while viewer.is_running():

            action = env.action_space.sample()
            env.step(action)

            viewer.sync()


if __name__ == "__main__":
    main()
