import mujoco.viewer
import time

from ..world import WORLD_PATH
from ..world.env import _World, SO101Env
from mujoco import MjData, MjModel
from lerobot.envs import  make_env
import numpy as np



def getEnv():
    env_suite, = make_env(WORLD_PATH, trust_remote_code=True).values()
    env_list, = env_suite.values()
    return env_list

class scriptMaster:

    JOINT_NAMES = [
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_roll",
    ]

    CUBE_DICT: dict | None = None

    CUBE_BODIES = ["red cube", "green cube", "blue cube", "yellow cube"]

    GRASPER = 30

    def __init__(self, env: SO101Env)-> None:
        self.env = env
        self.reset()
        self.world: _World | None = env._world

        assert self.world is not None
        self.mjmodel: MjModel = self.world.model
        self.mjdata: MjData = self.world.data
        self.ikdata = mujoco.MjData(self.mjmodel)

        self.cube_idx = self.world.cube_bodies
        self.CUBE_DICT = dict(zip(self.CUBE_BODIES, self.cube_idx))

        self.ee_id = mujoco.mj_name2id(
            self.mjmodel,
            mujoco.mjtObj.mjOBJ_BODY,
            "gripper"
        )
        self.ee_pos = None
        self.ee_rot = None

        self.tcp_id = mujoco.mj_name2id(
            self.mjmodel,
            mujoco.mjtObj.mjOBJ_SITE,
            "gripperframe"
        )

        self.joint_pos = None

        self.act_list: list = []

        self.ik_step = 15
        self.hold_step = 5

    def getCubePos(self, cube_id)-> tuple[np.ndarray, np.ndarray]:
        return self.mjdata.xpos[cube_id].copy(), self.mjdata.xmat[cube_id].copy()

    def scriptEpisode(self, cube_id)-> None:
        cube_pos, cube_rot = self.getCubePos(cube_id)

        self.getEndPos()
        self.getJointPos()

        ## step.1 hover 悬垂于正上方
        hover_pos = cube_pos.copy()
        hover_pos[2] += 0.052

        joint_pos_target, success, pos_err, rot_err, iteration = self.solveIK(hover_pos, np.eye(3))

        if not success:
            raise RuntimeError(
                f"IK failed: pos_error={pos_err:.6f}, rot_err={rot_err:.6f}, iterations={iteration}"
            )

        joint_pos_target = np.rad2deg(joint_pos_target)

        if self.act_list:
            prev = self.act_list[-1]
        else:
            prev = np.append(np.rad2deg(self.joint_pos), self.GRASPER)

        for i in range(1, self.ik_step + 1):  # 关节空间线性插值
            a = i / self.ik_step
            self.act_list.append(prev + (np.append(joint_pos_target, self.GRASPER) - prev) * a)
        for _ in range(self.hold_step):  # 驻留
            self.act_list.append(np.append(joint_pos_target, self.GRASPER))
        


        # self.act_list.append(np.append(np.rad2deg(joint_pos_target), 100))
        #
        # ## step.2 grasp
        #
        # self.getEndPos()
        # self.getJointPos()
        #
        # grasp_pos = cube_pos.copy()
        # joint_pos_target, success, pos_err, rot_err, iteration = self.solveIK(grasp_pos, cube_rot)
        #
        # if not success:
        #     raise RuntimeError(
        #         f"IK failed: pos_error={pos_err:.6f}, rot_err={rot_err:.6f}, iterations={iteration}"
        #     )
        #
        # self.act_list.append(np.append(np.rad2deg(joint_pos_target), 100))

        ## step.3 transport

        ## step.4 place

    def solveIK(
            self,
            target_pos,
            target_rot,
            max_iter=100,
            tol_pos=1e-4,
            tol_rot=1e-3,
            damping=0.05,
            orientation_scale=0.1,
    ):
        # 复制真实仿真状态，IK 只修改 ikdata
        mujoco.mj_copyData(
            self.ikdata,
            self.mjmodel,
            self.mjdata,
        )

        qpos_addrs = []
        dof_addrs = []

        for name in self.JOINT_NAMES:
            joint_id = mujoco.mj_name2id(
                self.mjmodel,
                mujoco.mjtObj.mjOBJ_JOINT,
                name,
            )

            if joint_id < 0:
                raise ValueError(f"Joint not found: {name}")

            qpos_addrs.append(
                self.mjmodel.jnt_qposadr[joint_id]
            )
            dof_addrs.append(
                self.mjmodel.jnt_dofadr[joint_id]
            )

        qpos_addrs = np.array(qpos_addrs)
        dof_addrs = np.array(dof_addrs)

        q = np.asarray(
            self.joint_pos,
            dtype=float,
        ).copy()

        target_pos = np.asarray(target_pos, dtype=float)
        target_rot = np.asarray(target_rot, dtype=float)

        if q.shape != (5,):
            raise ValueError("Expected q_current shape (5,)")

        if target_pos.shape != (3,):
            raise ValueError("Expected target_pos shape (3,)")

        if target_rot.shape != (3, 3):
            raise ValueError(f"Expected target_rot shape (3, 3), get{target_rot.shape}")

        # Jacobian 缓冲区
        jacp = np.zeros((3, self.mjmodel.nv))
        jacr = np.zeros((3, self.mjmodel.nv))

        # 将位置和旋转误差组合成 6 维误差
        # 旋转误差乘以尺度，使其与位置误差具有相近的数值尺度
        W = np.diag([
            1.0, 1.0, 1.0,
            orientation_scale,
            orientation_scale,
            orientation_scale,
        ])

        for iteration in range(max_iter):

            # 设置当前关节角度
            self.ikdata.qpos[qpos_addrs] = q

            # 更新正运动学
            mujoco.mj_forward(
                self.mjmodel,
                self.ikdata,
            )

            # 当前末端位置和旋转矩阵
            current_pos = self.ikdata.site_xpos[
                self.tcp_id
            ].copy()

            current_rot = self.ikdata.xmat[
                self.ee_id
            ].reshape(3, 3).copy()

            # 位置误差
            error_pos = target_pos - current_pos
            error_pos_norm = np.linalg.norm(error_pos)

            # 旋转误差（世界坐标系）
            # 这是一个局部有效的旋转误差表达式
            error_rot = 0.5 * (
                    np.cross(current_rot[:, 0], target_rot[:, 0])
                    + np.cross(current_rot[:, 1], target_rot[:, 1])
                    + np.cross(current_rot[:, 2], target_rot[:, 2])
            )

            error_rot_norm = np.linalg.norm(error_rot)

            # 判断位置和姿态是否同时收敛
            if (
                    error_pos_norm < tol_pos
                    and error_rot_norm < tol_rot
            ):
                return (
                    q.copy(),
                    True,
                    error_pos_norm,
                    error_rot_norm,
                    iteration + 1,
                )

            # 计算位置和旋转 Jacobian
            mujoco.mj_jacSite(
                self.mjmodel,
                self.ikdata,
                jacp,
                jacr,
                self.tcp_id,
            )

            # 只提取五个机械臂关节对应的列
            Jp = jacp[:, dof_addrs]
            Jr = jacr[:, dof_addrs]

            # 组合成 6x5 Jacobian
            J = np.vstack((Jp, Jr))

            # 组合成 6 维误差
            error = np.concatenate((
                error_pos,
                error_rot,
            ))

            # 对位置和姿态误差进行尺度加权
            J_weighted = W @ J
            error_weighted = W @ error

            # Damped Least Squares
            A = (
                    J_weighted @ J_weighted.T
                    + damping ** 2 * np.eye(6)
            )

            dq = (
                    J_weighted.T
                    @ np.linalg.solve(A, error_weighted)
            )

            # 限制单次关节变化量
            dq = np.clip(dq, -0.05, 0.05)

            # 更新关节角度
            q += dq

        return (
            q.copy(),
            False,
            error_pos_norm,
            error_rot_norm,
            max_iter,
        )

    def getEndPos(self)-> None:
        self.ee_pos = self.mjdata.xpos[self.ee_id].copy()
        self.ee_rot = self.mjdata.xmat[self.ee_id].reshape(3, 3).copy()

    def getJointPos(self)-> None:
        q = []

        for name in self.JOINT_NAMES:
            joint_id = mujoco.mj_name2id(
                self.mjmodel,
                mujoco.mjtObj.mjOBJ_JOINT,
                name,
            )

            qpos_addr = self.mjmodel.jnt_qposadr[joint_id]
            q.append(self.mjdata.qpos[qpos_addr])

        self.joint_pos = np.array(q)

    def reset(self)-> None:
        self.env.reset()
        self.act_list = []


if  __name__ == "__main__":
    DEBUG_MODE = False

    env_list = getEnv()
    env: SO101Env = env_list.envs[0]
    master = scriptMaster(env)

    if not DEBUG_MODE:
        with mujoco.viewer.launch_passive(master.mjmodel, master.mjdata) as viewer:
            while viewer.is_running():
                master.reset()
                master.scriptEpisode(master.CUBE_DICT["blue cube"])
                master.scriptEpisode(master.CUBE_DICT["red cube"])
                master.scriptEpisode(master.CUBE_DICT["green cube"])
                master.scriptEpisode(master.CUBE_DICT["yellow cube"])
                for action in master.act_list:
                        env.step(action)
                        viewer.sync()
