"""用脚本专家采集示范数据，写入 LeRobotDataset。

每局流程：随机种子重置场景 -> 随机挑一个颜色的方块 -> 脚本专家规划整段抓放动作
-> 逐帧记录 (观测, 动作) -> 只保留方块最终落在绿盒子里的回合，失败回合整段丢弃。

用法：
    python -m src.master_dataset.script_dataset --episodes 100 --repo-id <user>/so101-tabletop-scripted --push
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import numpy as np

from ..world.env import BOX_INNER_HALF, IN_BOX_MAX_HEIGHT
from .script_master import getEnv, scriptMaster

JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def build_features(image_hw: tuple[int, int], cameras: tuple[str, ...]) -> dict:
    """数据集特征定义：6 维关节状态 + 6 维动作 + 每路相机一段视频。"""
    feats = {
        "observation.state": {"dtype": "float32", "shape": (6,), "names": JOINT_NAMES},
        "action": {"dtype": "float32", "shape": (6,), "names": JOINT_NAMES},
    }
    for cam in cameras:
        feats[f"observation.images.{cam}"] = {
            "dtype": "video",
            "shape": (image_hw[0], image_hw[1], 3),
            "names": ["height", "width", "channels"],
        }
    return feats


def cube_in_box(world, cube_body: int) -> bool:
    """方块是否静置在绿盒子里（与 env 的 cubes_in_box 同一判定，只是只看一个方块）。"""
    center = world.data.xpos[world.box_body]
    rotation = world.data.xmat[world.box_body].reshape(3, 3)
    local = (world.data.xpos[cube_body] - center) @ rotation
    return bool(np.all(np.abs(local[:2]) < BOX_INNER_HALF) and local[2] < IN_BOX_MAX_HEIGHT)


def record(
    repo_id: str,
    n_episodes: int,
    root: Path | None = None,
    seed: int = 0,
    overwrite: bool = False,
    push: bool = False,
    private: bool | None = None,
):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    # 目标目录已存在时必须显式覆盖，避免误删已有数据集
    if root is not None and Path(root).exists():
        if overwrite:
            shutil.rmtree(root)
        else:
            raise FileExistsError(f"{root} exists; pass --overwrite to replace it")

    # 采样器只决定"每局用哪个种子、哪个颜色"，场景本身的随机化由 env 完成
    rng = np.random.default_rng(seed)
    env = getEnv().envs[0]
    master = scriptMaster(env)
    world = master.world
    cameras = tuple(env.cameras)

    ds = LeRobotDataset.create(
        repo_id=repo_id,
        fps=int(env.fps),
        features=build_features((env.height, env.width), cameras),
        root=root,
        robot_type="so_follower",
        use_videos=True,
        video_backend="pyav",  # torchcodec 在部分平台上依赖 FFmpeg 动态库
    )

    cube_names = list(master.CUBE_DICT)
    kept, attempts, t0 = 0, 0, time.perf_counter()
    while kept < n_episodes:
        attempts += 1

        # 本局随机种子与方块颜色
        episode_seed = int(rng.integers(0, 2**31 - 1))
        cube_name = cube_names[int(rng.integers(0, len(cube_names)))]
        cube_body = master.CUBE_DICT[cube_name]

        # 按种子重置场景，并清空上一局的动作序列
        obs, _ = env.reset(seed=episode_seed)
        master.act_list = []

        # 脚本专家根据重置后的场景规划整段动作；IK 失败的回合直接跳过
        try:
            master.scriptEpisode(cube_body)
        except RuntimeError as exc:
            print(f"  DISCARDED episode (attempt {attempts}, seed {episode_seed}, {cube_name}): {exc}")
            continue

        # 逐帧记录：先写当前观测和将要执行的动作，再推进仿真拿到下一帧观测
        task = f"Pick up the {cube_name} and place it in the green box."
        for action in master.act_list:
            frame = {
                "observation.state": obs["agent_pos"],
                "action": np.asarray(action, dtype=np.float32),
                "task": task,
            }
            for cam in cameras:
                frame[f"observation.images.{cam}"] = obs["pixels"][cam]
            ds.add_frame(frame)
            obs, _, _, _, _ = env.step(action)

        # 只保留方块真正进盒的回合，失败回合清空缓冲并丢弃
        if cube_in_box(world, cube_body):
            ds.save_episode()
            kept += 1
            if kept % 10 == 0 or kept == n_episodes:
                rate = (time.perf_counter() - t0) / kept
                print(f"  saved {kept}/{n_episodes} episodes ({rate:.1f}s/ep)")
        else:
            ds.clear_episode_buffer()
            final = world.data.xpos[cube_body]
            print(f"  DISCARDED failed episode (attempt {attempts}, seed {episode_seed}, {cube_name}): "
                  f"cube at {np.round(final, 3).tolist()}")

    # 收尾：写完 parquet 的 footer 元数据，否则数据集无效
    ds.finalize()
    dt = time.perf_counter() - t0
    print(f"\nDone: {kept} episodes ({attempts - kept} discarded) in {dt / 60:.1f} min -> {ds.root}")

    # 推送必须在 finalize 之后，否则上传的 parquet 缺少 footer 元数据
    if push:
        ds.push_to_hub(private=private)
        print(f"pushed -> https://huggingface.co/datasets/{repo_id}")

    return ds


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--repo-id", type=str, default="local/so101-tabletop-scripted")
    ap.add_argument("--root", type=str, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--push", action="store_true", help="采集完成后推送到 Hugging Face Hub")
    ap.add_argument("--private", action="store_true", help="推送时把仓库设为私有")
    args = ap.parse_args()
    record(
        repo_id=args.repo_id,
        n_episodes=args.episodes,
        root=Path(args.root) if args.root else None,
        seed=args.seed,
        overwrite=args.overwrite,
        push=args.push,
        private=True if args.private else None,
    )
