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

    # 夹爪开合（env 单位 0-100，0 = 闭合，100 = 张开）
    GRIPPER_OPEN = 30    # 两爪间隙约 48mm，对 30mm 的方块两侧各留约 9mm
    GRIPPER_CLOSED = 0   # 闭合到间隙约 3mm，靠位置控制把方块夹紧

    # gripperframe 相对"方块应处位置"的偏移：夹爪沿 x 开合，固定爪在 body x = -8.1mm，
    # 方块贴到固定爪上时中心在 body x = 6.9mm，而 gripperframe 在 x = 12mm
    TCP_OFFSET = np.array([-0.0038, 0.0, 0.0])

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

    def getCubePos(self, cube_id)-> tuple[np.ndarray, np.ndarray]:
        return self.mjdata.xpos[cube_id].copy(), self.mjdata.xmat[cube_id].copy()

    def scriptEpisode(self, cube_id)-> None:
        """生成"抓起一个方块放进绿盒子"的完整动作序列，追加到 self.act_list。

        阶段顺序：hover -> descend -> grasp -> lift -> transport -> lower -> release -> retreat
        每个阶段由 appendPhase 完成：IK 求关节目标 -> 关节空间线性插值 -> 到位后驻留。
        """
        cube_pos, _ = self.getCubePos(cube_id)
        box_pos = self.mjdata.xpos[self.world.box_body].copy()

        self.getEndPos()
        self.getJointPos()

        # 所有 TCP 目标都带同一个偏移，使方块落在两爪之间且贴近固定爪
        cube_target = cube_pos + self.TCP_OFFSET
        box_target = box_pos + self.TCP_OFFSET

        ## step.1 hover 悬垂于方块正上方 5.2cm，夹爪张开，给下探留出余量
        self.appendPhase("hover", cube_target + np.array([0.0, 0.0, 0.052]), self.GRIPPER_OPEN, n_move=30, n_hold=5)

        ## step.2 descend 竖直下探到方块中心高度，夹爪保持张开，让两爪跨在方块两侧
        self.appendPhase("descend", cube_target, self.GRIPPER_OPEN, n_move=20, n_hold=5)

        ## step.3 grasp 位置不动，夹爪闭合夹紧方块；多驻留几拍等夹爪到位
        self.appendPhase("grasp", cube_target, self.GRIPPER_CLOSED, n_move=10, n_hold=15)

        ## step.4 lift 夹着方块竖直抬升 6cm 脱离桌面（再高 wrist_flex 会超出 ±95° 限位）
        self.appendPhase("lift", cube_target + np.array([0.0, 0.0, 0.06]), self.GRIPPER_CLOSED, n_move=20, n_hold=5)

        ## step.5 transport 平移到绿盒子正上方 z+6.5cm：方块底面约 5cm，高于 3.5cm 的盒壁
        self.appendPhase("transport", box_target + np.array([0.0, 0.0, 0.065]), self.GRIPPER_CLOSED, n_move=35, n_hold=5)

        ## step.6 lower 下放到盒口高度：方块底面约 4.5cm，仍高于盒壁
        self.appendPhase("lower", box_target + np.array([0.0, 0.0, 0.06]), self.GRIPPER_CLOSED, n_move=20, n_hold=5)

        ## step.7 release 位置不动，夹爪张开，方块落入盒中
        self.appendPhase("release", box_target + np.array([0.0, 0.0, 0.06]), self.GRIPPER_OPEN, n_move=10, n_hold=12)

        ## step.8 retreat 抬回 z+6.5cm 离开盒子，为抓下一个方块让出空间
        self.appendPhase("retreat", box_target + np.array([0.0, 0.0, 0.065]), self.GRIPPER_OPEN, n_move=20, n_hold=0)

    def appendPhase(
            self,
            name: str,
            tcp_target: np.ndarray,
            gripper: float,
            n_move: int,
            n_hold: int = 0,
    ) -> None:
        """追加一个阶段的动作：IK 求关节目标 -> 关节空间线性插值 n_move 步 -> 原地驻留 n_hold 步。

        关节与夹爪同步插值；IK 以上一阶段的终点为初值，保证相邻阶段的解连续、不跳变。
        目标姿态固定为单位阵：夹爪竖直向下，两爪沿世界 x 轴开合（方块默认无偏航）。
        """
        joint_pos_target, success, pos_err, rot_err, iteration = self.solveIK(
            tcp_target, np.eye(3), max_iter=300
        )

        if not success:
            raise RuntimeError(
                f"IK failed at {name}: pos_error={pos_err:.6f}, rot_err={rot_err:.6f}, iterations={iteration}"
            )

        target = np.append(np.rad2deg(joint_pos_target), gripper)
        # 插值起点：已有动作则接着上一阶段末尾，否则取当前实测状态
        prev = self.act_list[-1] if self.act_list else self.world.joint_state()

        for i in range(1, n_move + 1):  # 关节空间线性插值
            a = i / n_move
            self.act_list.append(prev + (target - prev) * a)
        for _ in range(n_hold):  # 驻留
            self.act_list.append(target.copy())

        self.joint_pos = joint_pos_target  # 下一阶段 IK 的初值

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
                cube = input("Select Cube: ")
                cube += " cube"
                master.scriptEpisode(master.CUBE_DICT[cube])
                for action in master.act_list:
                        env.step(action)
                        viewer.sync()
