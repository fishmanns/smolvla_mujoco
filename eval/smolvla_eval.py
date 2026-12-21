"""SmolVLA 本地 MuJoCo 仿真评估脚本（SO-101 桌面抓放）。

默认加载 `notebook/colab_finetune.ipynb` 中微调并推送到 Hugging Face Hub 的模型仓库：
- 正式模型：`BabaOriley/so101_tabletop_smolvla`
- 冒烟模型：`BabaOriley/so101_tabletop_smolvla_smoke`（传 `--smoke` 切换）

支持自动解析根目录已发布的最终模型，或在训练尚未跑满时自动回退至 Hub 上的最新中间断点
`checkpoints/<step>/pretrained_model`（也可通过 `--checkpoint 004000` 或 `--checkpoint latest` 显式指定）。

常用用法：
    # 1. 无头批量评估（推荐先跑，保存双视角对比视频与统计结果）
    uv run python -m eval.smolvla_eval --episodes 8 --save-video-dir eval/videos

    # 2. 打开 MuJoCo 交互窗口实时观看（macOS 需使用 mjpython）
    uv run mjpython -m eval.smolvla_eval --viewer --episodes 4

    # 3. 评估指定颜色方块或指定中间断点
    uv run python -m eval.smolvla_eval --cube red --checkpoint 004000 --episodes 5

    # 4. 评估本地目录或冒烟仓库
    uv run python -m eval.smolvla_eval --smoke --episodes 4
    uv run python -m eval.smolvla_eval --repo-id /path/to/pretrained_model --episodes 4
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# 允许直接 `python eval/smolvla_eval.py` 或 `python -m eval.smolvla_eval` 两种方式运行
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import av
import mujoco
import mujoco.viewer
import numpy as np
import torch
from huggingface_hub import HfApi, snapshot_download
from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.utils import preprocess_observation
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from PIL import Image, ImageDraw

from src.world.env import BOX_INNER_HALF, DEFAULTS, IN_BOX_MAX_HEIGHT, SO101Env, _World

# 与 notebook/colab_finetune.ipynb 保持一致的默认 Hub 仓库与相机映射
DEFAULT_MODEL_REPO = "BabaOriley/so101_tabletop_smolvla"
SMOKE_MODEL_REPO = "BabaOriley/so101_tabletop_smolvla_smoke"
DEFAULT_RENAME_MAP: dict[str, str] = {
    "observation.images.front": "observation.images.camera1",
    "observation.images.wrist": "observation.images.camera2",
}

# 与 src/master_dataset/script_dataset.py 采集数据时完全一致的 4 个方块定义
CUBE_SPECS: dict[str, tuple[str, str]] = {
    "red": ("red_cube", "red cube"),
    "green": ("green_cube", "green cube"),
    "blue": ("blue_cube", "blue cube"),
    "yellow": ("yellow_cube", "yellow cube"),
}
CUBE_ORDER = tuple(CUBE_SPECS.keys())


@dataclass
class EpisodeResult:
    episode: int
    seed: int
    cube: str
    task: str
    success: bool
    steps: int
    max_steps: int
    elapsed_s: float
    step_hz: float
    final_dist_xy_m: float
    other_cubes_in_box: list[str]
    video_path: str | None = None


def make_task_prompt(cube_color: str) -> str:
    _, cube_label = CUBE_SPECS[cube_color]
    return f"Pick up the {cube_label} and place it in the green box."


def select_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _find_hub_checkpoints(files: set[str]) -> dict[int, str]:
    """在 Hub 仓库文件列表中扫描所有完整的 checkpoints/<step>/pretrained_model 断点。"""
    candidates: dict[int, str] = {}
    for file_path in files:
        if not file_path.startswith("checkpoints/"):
            continue
        parts = file_path.split("/")
        if len(parts) < 4 or not parts[1].isdigit() or parts[2] != "pretrained_model":
            continue
        step_dir = parts[1]
        prefix = f"checkpoints/{step_dir}/pretrained_model"
        if f"{prefix}/config.json" in files and f"{prefix}/model.safetensors" in files:
            candidates[int(step_dir)] = step_dir
    return candidates


def resolve_pretrained_path(
    repo_id_or_path: str,
    checkpoint: str | None = None,
    revision: str | None = None,
    local_files_only: bool = False,
) -> tuple[str | Path, str]:
    """解析最终用于加载的模型路径（支持本地目录、Hub 根目录或 Hub 中间断点）。

    Returns:
        (resolved_path, description)
    """
    local_path = Path(repo_id_or_path).expanduser()
    if local_path.is_dir():
        if checkpoint is not None:
            ckpts_root = local_path / "checkpoints"
            if checkpoint == "latest":
                step_dirs = sorted(
                    [p for p in ckpts_root.iterdir() if p.is_dir() and p.name.isdigit()],
                    key=lambda p: int(p.name),
                )
                if not step_dirs:
                    raise FileNotFoundError(f"本地目录中未找到 checkpoints/<step>: {ckpts_root}")
                target = step_dirs[-1] / "pretrained_model"
            else:
                step_dir = checkpoint.zfill(6) if checkpoint.isdigit() else checkpoint
                target = ckpts_root / step_dir / "pretrained_model"
                if not target.is_dir():
                    target = ckpts_root / checkpoint / "pretrained_model"
            if not target.is_dir():
                raise FileNotFoundError(f"本地断点目录不存在: {target}")
            return target, f"local:{target}"

        if (local_path / "config.json").is_file():
            return local_path, f"local:{local_path}"
        if (local_path / "pretrained_model" / "config.json").is_file():
            pm = local_path / "pretrained_model"
            return pm, f"local:{pm}"
        raise FileNotFoundError(f"本地目录缺少 config.json: {local_path}")

    # Hugging Face Hub 仓库
    if local_files_only and checkpoint is None:
        return repo_id_or_path, f"hub:{repo_id_or_path} (local cache)"

    api = HfApi()
    files: set[str] | None = None
    if not local_files_only:
        try:
            files = set(api.list_repo_files(repo_id=repo_id_or_path, repo_type="model", revision=revision))
        except Exception as exc:
            if checkpoint is not None:
                raise RuntimeError(
                    f"无法列出 Hub 仓库 {repo_id_or_path} 的文件以定位断点 {checkpoint!r}: {exc}"
                ) from exc
            print(f"[警告] 无法访问 Hub API ({exc})，将尝试直接从本地缓存加载 {repo_id_or_path}")
            return repo_id_or_path, f"hub:{repo_id_or_path} (cache fallback)"

    if checkpoint is None:
        assert files is not None
        if "config.json" in files and "model.safetensors" in files:
            return repo_id_or_path, f"hub:{repo_id_or_path}" + (f"@{revision}" if revision else "")

        hub_ckpts = _find_hub_checkpoints(files)
        if not hub_ckpts:
            raise FileNotFoundError(
                f"Hub 仓库 {repo_id_or_path} 根目录缺少 model.safetensors/config.json，"
                "且未找到任何 checkpoints/<step>/pretrained_model 断点。"
            )
        latest_step = max(hub_ckpts)
        step_dir = hub_ckpts[latest_step]
        print(
            f"[Hub] {repo_id_or_path} 根目录尚未发布最终模型，"
            f"自动选用最新断点: checkpoints/{step_dir}/pretrained_model"
        )
    else:
        if files is not None:
            hub_ckpts = _find_hub_checkpoints(files)
            if not hub_ckpts:
                raise FileNotFoundError(f"Hub 仓库 {repo_id_or_path} 中未找到任何完整断点。")
            if checkpoint == "latest":
                step_dir = hub_ckpts[max(hub_ckpts)]
            else:
                step_int = int(checkpoint) if checkpoint.isdigit() else None
                if step_int is not None and step_int in hub_ckpts:
                    step_dir = hub_ckpts[step_int]
                elif checkpoint in hub_ckpts.values():
                    step_dir = checkpoint
                else:
                    available = sorted(hub_ckpts.values())
                    raise FileNotFoundError(
                        f"在 {repo_id_or_path} 中未找到断点 {checkpoint!r}，可用断点: {available}"
                    )
        else:
            if checkpoint == "latest":
                raise ValueError("--local-files-only 模式下不能使用 --checkpoint latest，请指定具体步数。")
            step_dir = checkpoint.zfill(6) if checkpoint.isdigit() else checkpoint

    snapshot_dir = Path(
        snapshot_download(
            repo_id=repo_id_or_path,
            repo_type="model",
            revision=revision,
            allow_patterns=f"checkpoints/{step_dir}/pretrained_model/*",
            local_files_only=local_files_only,
        )
    )
    resolved = snapshot_dir / "checkpoints" / step_dir / "pretrained_model"
    if not (resolved / "config.json").is_file():
        raise FileNotFoundError(f"下载后的断点目录不完整: {resolved}")
    return resolved, f"hub:{repo_id_or_path}/checkpoints/{step_dir}/pretrained_model"


def load_policy_and_processors(
    pretrained_path: str | Path,
    device: torch.device,
    rename_map: dict[str, str],
    revision: str | None = None,
    local_files_only: bool = False,
    n_action_steps: int | None = None,
):
    """加载 SmolVLAPolicy 及配套的 pre/post processor，并覆盖为本地推理设备。"""
    is_local_dir = Path(pretrained_path).is_dir()
    hub_revision = None if is_local_dir else revision

    policy_cfg = PreTrainedConfig.from_pretrained(
        pretrained_path,
        revision=hub_revision,
        local_files_only=local_files_only,
    )
    policy_cfg.device = str(device)
    if getattr(policy_cfg, "use_amp", False) and device.type != "cuda":
        policy_cfg.use_amp = False

    if n_action_steps is not None:
        chunk_size = int(getattr(policy_cfg, "chunk_size", n_action_steps))
        if not (1 <= n_action_steps <= chunk_size):
            raise ValueError(f"--n-action-steps 必须在 [1, {chunk_size}] 范围内，当前为 {n_action_steps}")
        policy_cfg.n_action_steps = n_action_steps

    policy = SmolVLAPolicy.from_pretrained(
        pretrained_path,
        config=policy_cfg,
        revision=hub_revision,
        local_files_only=local_files_only,
    )
    policy.to(device)
    policy.eval()

    preprocessor_overrides: dict[str, Any] = {
        "device_processor": {"device": str(device)},
    }
    if rename_map:
        preprocessor_overrides["rename_observations_processor"] = {"rename_map": rename_map}

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=pretrained_path,
        pretrained_revision=hub_revision,
        preprocessor_overrides=preprocessor_overrides,
    )
    return policy, preprocessor, postprocessor


def cube_in_box(world: _World, cube_body: int) -> bool:
    """判定指定方块是否静置在绿盒子里（与 script_dataset.py 判定逻辑完全一致）。"""
    center = world.data.xpos[world.box_body]
    rotation = world.data.xmat[world.box_body].reshape(3, 3)
    local = (world.data.xpos[cube_body] - center) @ rotation
    return bool(np.all(np.abs(local[:2]) < BOX_INNER_HALF) and local[2] < IN_BOX_MAX_HEIGHT)


def cube_dist_xy_to_box(world: _World, cube_body: int) -> float:
    delta = world.data.xpos[cube_body, :2] - world.data.xpos[world.box_body, :2]
    return float(np.linalg.norm(delta))


def build_eval_env(max_steps: int, randomize: bool) -> SO101Env:
    env_kwargs: dict[str, Any] = {
        "cameras": dict(DEFAULTS["cameras"]),
        "randomize": DEFAULTS["randomize"] if randomize else {},
        "episode_length": max_steps,
    }
    return SO101Env(**env_kwargs)


def compose_video_frame(
    obs: dict[str, Any],
    episode: int,
    step: int,
    max_steps: int,
    task: str,
    in_box: bool,
) -> np.ndarray:
    """将 front 与 wrist 画面并排拼接，并在顶部叠加状态信息栏。"""
    front = obs["pixels"]["front"]
    wrist = obs["pixels"]["wrist"]
    combined = np.concatenate([front, wrist], axis=1)
    h, w, _ = combined.shape
    header_h = 34
    canvas = Image.new("RGB", (w, h + header_h), color=(24, 24, 28))
    canvas.paste(Image.fromarray(combined), (0, header_h))

    draw = ImageDraw.Draw(canvas)
    status = "IN BOX" if in_box else "RUNNING"
    status_color = (80, 220, 120) if in_box else (235, 235, 240)
    draw.text((8, 4), f"Ep {episode} | Step {step:03d}/{max_steps} | {status}", fill=status_color)
    draw.text((8, 18), task[:72], fill=(195, 200, 210))
    return np.asarray(canvas, dtype=np.uint8)


def save_video_mp4(frames: list[np.ndarray], output_path: Path, fps: int) -> None:
    """使用 PyAV 将 RGB 帧序列编码为 MP4 文件。"""
    if not frames:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    h, w, _ = frames[0].shape
    # 保证宽高为偶数，满足 yuv420p 编码要求
    pad_h = h % 2
    pad_w = w % 2

    codec_candidates = ("libx264", "h264", "mpeg4")
    last_exc: Exception | None = None
    for codec in codec_candidates:
        try:
            with av.open(str(output_path), mode="w") as container:
                stream = container.add_stream(codec, rate=fps)
                stream.width = w + pad_w
                stream.height = h + pad_h
                stream.pix_fmt = "yuv420p"
                if codec == "libx264":
                    stream.options = {"crf": "23", "preset": "veryfast"}
                for frame in frames:
                    if pad_h or pad_w:
                        frame = np.pad(frame, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
                    video_frame = av.VideoFrame.from_ndarray(frame, format="rgb24")
                    for packet in stream.encode(video_frame):
                        container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)
            return
        except Exception as exc:
            last_exc = exc
            if output_path.exists():
                output_path.unlink(missing_ok=True)
    raise RuntimeError(f"无法编码视频 {output_path}: {last_exc}")


def run_episode(
    env: SO101Env,
    policy: SmolVLAPolicy,
    preprocessor,
    postprocessor,
    episode_idx: int,
    episode_seed: int,
    cube_color: str,
    task: str,
    max_steps: int,
    settle_steps: int,
    device: torch.device,
    use_amp: bool,
    viewer=None,
    realtime: bool = False,
    record_video: bool = False,
) -> tuple[EpisodeResult, list[np.ndarray], bool]:
    """执行单个评估回合。返回 (EpisodeResult, frames, viewer_closed)。"""
    policy.reset()
    preprocessor.reset()
    postprocessor.reset()

    obs, _ = env.reset(seed=episode_seed)
    world = env._world
    assert world is not None

    cube_body_ids = {
        color: mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        for color, (body_name, _) in CUBE_SPECS.items()
    }
    target_body = cube_body_ids[cube_color]

    if viewer is not None:
        viewer.sync()

    frames: list[np.ndarray] = []
    if record_video:
        frames.append(compose_video_frame(obs, episode_idx, 0, max_steps, task, False))

    in_box_streak = 0
    success = False
    viewer_closed = False
    steps_taken = 0
    step_period = 1.0 / env.fps
    amp_ctx = torch.autocast(device_type=device.type) if (use_amp and device.type == "cuda") else nullcontext()

    t_ep_start = time.perf_counter()
    for step in range(1, max_steps + 1):
        if viewer is not None and not viewer.is_running():
            viewer_closed = True
            break

        t_step_start = time.perf_counter()

        batch = preprocess_observation(obs)
        batch["task"] = [task]
        batch = preprocessor(batch)

        with torch.inference_mode(), amp_ctx:
            action_tensor = policy.select_action(batch)
        action_tensor = postprocessor(action_tensor)
        action = action_tensor.squeeze(0).detach().cpu().numpy().astype(np.float32)

        obs, _, _, _, _ = env.step(action)
        steps_taken = step

        target_in_box = cube_in_box(world, target_body)
        in_box_streak = in_box_streak + 1 if target_in_box else 0

        if viewer is not None:
            viewer.sync()
            if realtime:
                sleep_s = step_period - (time.perf_counter() - t_step_start)
                if sleep_s > 0:
                    time.sleep(sleep_s)

        if record_video:
            frames.append(compose_video_frame(obs, episode_idx, step, max_steps, task, target_in_box))

        if in_box_streak >= settle_steps:
            success = True
            break

    elapsed_s = time.perf_counter() - t_ep_start
    other_in_box = [
        color
        for color, body_id in cube_body_ids.items()
        if color != cube_color and cube_in_box(world, body_id)
    ]
    result = EpisodeResult(
        episode=episode_idx,
        seed=episode_seed,
        cube=cube_color,
        task=task,
        success=success,
        steps=steps_taken,
        max_steps=max_steps,
        elapsed_s=round(elapsed_s, 2),
        step_hz=round(steps_taken / max(elapsed_s, 1e-6), 2),
        final_dist_xy_m=round(cube_dist_xy_to_box(world, target_body), 4),
        other_cubes_in_box=other_in_box,
    )
    return result, frames, viewer_closed


def plan_cube_schedule(cube_arg: str, n_episodes: int, rng: np.random.Generator) -> list[str]:
    if cube_arg in CUBE_SPECS:
        return [cube_arg] * n_episodes
    if cube_arg == "all":
        return [CUBE_ORDER[i % len(CUBE_ORDER)] for i in range(n_episodes)]
    if cube_arg == "random":
        return [CUBE_ORDER[int(rng.integers(0, len(CUBE_ORDER)))] for _ in range(n_episodes)]
    raise ValueError(f"不支持的 --cube 参数: {cube_arg!r}")


def print_summary(results: list[EpisodeResult], model_desc: str, device: torch.device) -> None:
    if not results:
        print("\n未完成任何评估回合。")
        return

    n_total = len(results)
    n_success = sum(r.success for r in results)
    avg_hz = float(np.mean([r.step_hz for r in results]))
    succ_steps = [r.steps for r in results if r.success]

    print("\n" + "=" * 68)
    print(f"SmolVLA 本地仿真评估汇总 | 模型: {model_desc} | 设备: {device}")
    print("-" * 68)
    print(f"总成功率: {n_success}/{n_total} ({n_success / n_total * 100:.1f}%)")
    if succ_steps:
        print(f"成功回合平均步数: {np.mean(succ_steps):.1f} 步（{np.mean(succ_steps) / 30.0:.2f} s @ 30fps）")
    print(f"平均仿真+推理速度: {avg_hz:.2f} steps/s")
    print("分颜色统计:")
    for color in CUBE_ORDER:
        sub = [r for r in results if r.cube == color]
        if not sub:
            continue
        sub_succ = sum(r.success for r in sub)
        print(f"  - {color:<6s}: {sub_succ}/{len(sub)} ({sub_succ / len(sub) * 100:.1f}%)")
    print("=" * 68)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="基于 Hugging Face Hub 仓库的 SmolVLA 本地 MuJoCo 评估脚本（SO-101 桌面抓放）"
    )
    ap.add_argument(
        "--repo-id",
        type=str,
        default=DEFAULT_MODEL_REPO,
        help=f"HF Hub 模型仓库 ID 或本地模型目录（默认: {DEFAULT_MODEL_REPO}）",
    )
    ap.add_argument(
        "--smoke",
        action="store_true",
        help=f"使用 notebook 中的冒烟模型仓库（{SMOKE_MODEL_REPO}）",
    )
    ap.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="可选：指定 checkpoints/<step>/pretrained_model（例如 004000、4000 或 latest）",
    )
    ap.add_argument("--revision", type=str, default=None, help="可选：HF Hub 分支/tag/commit")
    ap.add_argument("--local-files-only", action="store_true", help="仅使用本地缓存，不请求网络")
    ap.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cuda", "mps", "cpu"),
        help="推理设备（默认 auto：cuda -> mps -> cpu）",
    )
    ap.add_argument(
        "--n-action-steps",
        type=int,
        default=None,
        help="可选：覆盖每次 action chunk 执行的步数（默认使用模型配置，通常为 50）",
    )
    ap.add_argument("--episodes", type=int, default=8, help="评估回合数（默认: 8）")
    ap.add_argument(
        "--cube",
        type=str,
        default="all",
        choices=("all", "random", *CUBE_ORDER),
        help="目标方块颜色：all=四色轮换，random=每局随机，或指定单色（默认: all）",
    )
    ap.add_argument(
        "--task",
        type=str,
        default=None,
        help="可选：自定义自然语言指令（默认使用训练时的 'Pick up the <color> cube and place it in the green box.'）",
    )
    ap.add_argument("--max-steps", type=int, default=300, help="单局最大步数（30fps，默认 300 步 = 10s）")
    ap.add_argument(
        "--settle-steps",
        type=int,
        default=15,
        help="判定成功前目标方块需连续稳定留在绿盒内的步数（默认: 15 步 = 0.5s）",
    )
    ap.add_argument("--seed", type=int, default=42, help="评估随机种子（默认: 42）")
    ap.add_argument("--no-randomize", action="store_true", help="关闭场景重置随机化，使用固定 XML 初始位姿")
    ap.add_argument(
        "--viewer",
        action="store_true",
        help="打开 MuJoCo 3D 窗口实时观看（macOS 需通过 `uv run mjpython -m eval.smolvla_eval --viewer` 运行）",
    )
    ap.add_argument(
        "--no-realtime",
        action="store_true",
        help="在 --viewer 模式下不做 30fps 限速，全速播放",
    )
    ap.add_argument(
        "--save-video-dir",
        type=Path,
        default=None,
        help="可选：保存每局 front+wrist 双视角 MP4 视频的目录（例如 eval/videos）",
    )
    ap.add_argument(
        "--save-json",
        type=Path,
        default=None,
        help="可选：将详细评估结果保存为 JSON 文件（例如 eval/results.json）",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    repo_id = SMOKE_MODEL_REPO if args.smoke else args.repo_id
    device = select_device(args.device)

    print(f"[配置] 目标仓库: {repo_id} | checkpoint: {args.checkpoint or 'auto'} | device: {device}")
    resolved_path, model_desc = resolve_pretrained_path(
        repo_id_or_path=repo_id,
        checkpoint=args.checkpoint,
        revision=args.revision,
        local_files_only=args.local_files_only,
    )
    print(f"[加载模型] {model_desc}")
    t_load = time.perf_counter()
    policy, preprocessor, postprocessor = load_policy_and_processors(
        pretrained_path=resolved_path,
        device=device,
        rename_map=DEFAULT_RENAME_MAP,
        revision=args.revision,
        local_files_only=args.local_files_only,
        n_action_steps=args.n_action_steps,
    )
    print(
        f"[加载完成] 耗时 {time.perf_counter() - t_load:.1f}s | "
        f"chunk_size={policy.config.chunk_size} | n_action_steps={policy.config.n_action_steps}"
    )

    env = build_eval_env(max_steps=args.max_steps, randomize=not args.no_randomize)
    # 预先构建 MuJoCo world，确保 viewer 拿到已编译的 model/data
    env.reset(seed=args.seed)
    assert env._world is not None

    rng = np.random.default_rng(args.seed)
    cube_schedule = plan_cube_schedule(args.cube, args.episodes, rng)
    episode_seeds = [int(rng.integers(0, 2**31 - 1)) for _ in range(args.episodes)]
    use_amp = bool(getattr(policy.config, "use_amp", False))

    results: list[EpisodeResult] = []
    viewer_cm = nullcontext(None)
    if args.viewer:
        try:
            viewer_cm = mujoco.viewer.launch_passive(env._world.model, env._world.data)
        except RuntimeError as exc:
            env.close()
            if "mjpython" in str(exc):
                raise SystemExit(
                    "[提示] macOS 下打开 MuJoCo Viewer 需要使用 mjpython 运行：\n"
                    "  uv run mjpython -m eval.smolvla_eval --viewer"
                ) from exc
            raise

    try:
        with viewer_cm as viewer:
            for idx, (cube_color, ep_seed) in enumerate(zip(cube_schedule, episode_seeds), start=1):
                task = args.task or make_task_prompt(cube_color)
                print(f"\n[Episode {idx}/{args.episodes}] seed={ep_seed} | cube={cube_color} | task={task!r}")
                result, frames, viewer_closed = run_episode(
                    env=env,
                    policy=policy,
                    preprocessor=preprocessor,
                    postprocessor=postprocessor,
                    episode_idx=idx,
                    episode_seed=ep_seed,
                    cube_color=cube_color,
                    task=task,
                    max_steps=args.max_steps,
                    settle_steps=args.settle_steps,
                    device=device,
                    use_amp=use_amp,
                    viewer=viewer,
                    realtime=args.viewer and not args.no_realtime,
                    record_video=args.save_video_dir is not None,
                )

                if args.save_video_dir is not None and frames:
                    tag = "PASS" if result.success else "FAIL"
                    video_file = args.save_video_dir / f"ep{idx:03d}_{cube_color}_{tag}_seed{ep_seed}.mp4"
                    save_video_mp4(frames, video_file, fps=int(env.fps))
                    result.video_path = str(video_file)

                results.append(result)
                status = "PASS" if result.success else "FAIL"
                extra = f" | 误入盒方块={result.other_cubes_in_box}" if result.other_cubes_in_box else ""
                print(
                    f"  -> {status} | steps={result.steps}/{result.max_steps} | "
                    f"dist_xy={result.final_dist_xy_m:.3f}m | {result.step_hz:.2f} steps/s{extra}"
                )
                if result.video_path:
                    print(f"  -> video: {result.video_path}")

                if viewer_closed:
                    print("[提示] MuJoCo Viewer 已关闭，提前结束评估。")
                    break
    finally:
        env.close()

    print_summary(results, model_desc=model_desc, device=device)

    if args.save_json is not None:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": model_desc,
            "repo_id": repo_id,
            "checkpoint": args.checkpoint,
            "device": str(device),
            "n_episodes": len(results),
            "n_success": sum(r.success for r in results),
            "success_rate": (sum(r.success for r in results) / len(results)) if results else 0.0,
            "episodes": [asdict(r) for r in results],
        }
        args.save_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[保存结果] {args.save_json}")


if __name__ == "__main__":
    main()
