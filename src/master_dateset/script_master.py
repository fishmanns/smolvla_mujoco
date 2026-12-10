import mujoco
from world.env import _World, SO101Env
from mujoco import MjData, MjModel

PATH_TO_XML = "/home/zzz/code/smolvla_mujoco/src/world/robotstudio_so101/so101.xml"

class scriptMaster:

    inv_kinematic = None
    JOINT_NAMES = [
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_roll",
    ]

    def __init__(self, world: _World | None = None):
        self.world: _World | None = world
        self.mjmodel: MjData | None = None
        self.mjdata: MjModel | None = None

    def getIK(self):
        if not scriptMaster.inv_kinematic:
            model = mujoco.MjModel.from_xml_path(PATH_TO_XML)
            data = mujoco.MjData(model)

        return scriptMaster.inv_kinematic



if  __name__ == "__main__":
    master = scriptMaster()
    master.getIK()