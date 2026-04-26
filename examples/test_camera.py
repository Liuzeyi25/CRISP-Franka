#!/usr/bin/env python3

import argparse
import importlib
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np


def _add_repo_package_paths() -> Path:
    repo_root = Path(__file__).resolve().parents[1]
    for package_root in ("serl_robot_infra", "serl_launcher"):
        path = repo_root / package_root
        path_str = str(path)
        if path.is_dir() and path_str not in sys.path:
            sys.path.insert(0, path_str)
    return repo_root


REPO_ROOT = _add_repo_package_paths()

from franka_env.camera.rs_capture import RSCapture
from franka_env.camera.video_capture import VideoCapture


def _ensure_cuda_root_default() -> None:
    """
    JAX 0.4.35 in this workspace may fail during import unless CUDA_ROOT is set
    explicitly to the packaged nvcc location. Set a safe default if available.
    """
    if os.environ.get("CUDA_ROOT"):
        return

    candidate = (
        Path(sys.prefix)
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
        / "nvidia"
        / "cuda_nvcc"
    )
    if candidate.is_dir():
        os.environ["CUDA_ROOT"] = str(candidate)


def load_env_config(exp_name: str):
    _ensure_cuda_root_default()
    module = importlib.import_module(f"experiments.{exp_name}.config")
    if not hasattr(module, "EnvConfig"):
        raise AttributeError(f"experiments.{exp_name}.config 中没有 EnvConfig")
    return module.EnvConfig


def draw_label(image: np.ndarray, label: str) -> np.ndarray:
    canvas = image.copy()
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(
        canvas,
        label,
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return canvas


def tile_images(images: list[np.ndarray], tile_size: tuple[int, int]) -> np.ndarray:
    if not images:
        raise ValueError("没有可显示的图像")
    width, height = tile_size
    resized = [cv2.resize(image, (width, height)) for image in images]
    return np.concatenate(resized, axis=1)


def main():
    parser = argparse.ArgumentParser(
        description="实时查看 insert_the_stick 实验配置中的相机裁剪结果。"
    )
    parser.add_argument(
        "--exp_name",
        default="insert_the_stick",
        choices=["insert_the_stick"],
        help="实验名，对应 examples/experiments/<exp_name>/config.py",
    )
    parser.add_argument(
        "--show_raw",
        action="store_true",
        help="额外显示原始画面与裁剪后画面的对比窗口。",
    )
    parser.add_argument(
        "--tile_width",
        type=int,
        default=256,
        help="拼接窗口中每个相机块的宽度。",
    )
    parser.add_argument(
        "--tile_height",
        type=int,
        default=256,
        help="拼接窗口中每个相机块的高度。",
    )
    parser.add_argument(
        "--max_frames",
        type=int,
        default=0,
        help="最多显示多少帧。0 表示一直运行，直到按 q 或 ESC。",
    )
    args = parser.parse_args()

    _ensure_cuda_root_default()
    EnvConfig = load_env_config(args.exp_name)
    config = EnvConfig()

    print(f"repo_root: {REPO_ROOT}")
    print(f"exp_name: {args.exp_name}")
    print(f"CUDA_ROOT: {os.environ.get('CUDA_ROOT', '(未设置)')}")
    print("相机配置:")
    for cam_name, cam_kwargs in config.REALSENSE_CAMERAS.items():
        print(f"  {cam_name}: {cam_kwargs}")
    print("")
    print("按键说明:")
    print("  q / ESC: 退出")
    print("  s: 保存当前拼接画面到 examples/camera_debug_<timestamp>.png")

    captures = {}
    try:
        for cam_name, cam_kwargs in config.REALSENSE_CAMERAS.items():
            captures[cam_name] = VideoCapture(RSCapture(name=cam_name, **cam_kwargs))

        frame_idx = 0
        window_name = f"{args.exp_name} cropped camera preview"
        raw_window_name = f"{args.exp_name} raw vs cropped"

        while True:
            cropped_tiles = []
            compare_tiles = []

            for cam_name, cap in captures.items():
                raw = cap.read()
                crop_fn = config.IMAGE_CROP.get(cam_name)
                cropped = crop_fn(raw) if crop_fn is not None else raw

                cropped_tiles.append(draw_label(cropped, cam_name))

                if args.show_raw:
                    raw_labeled = draw_label(raw, f"{cam_name} raw")
                    cropped_labeled = draw_label(cropped, f"{cam_name} cropped")
                    compare_tile = np.concatenate(
                        [
                            cv2.resize(raw_labeled, (args.tile_width, args.tile_height)),
                            cv2.resize(cropped_labeled, (args.tile_width, args.tile_height)),
                        ],
                        axis=1,
                    )
                    compare_tiles.append(compare_tile)

            preview = tile_images(
                cropped_tiles,
                tile_size=(args.tile_width, args.tile_height),
            )
            cv2.imshow(window_name, preview)

            if args.show_raw:
                compare_preview = np.concatenate(compare_tiles, axis=1)
                cv2.imshow(raw_window_name, compare_preview)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                save_path = REPO_ROOT / "examples" / f"camera_debug_{timestamp}.png"
                cv2.imwrite(str(save_path), preview)
                print(f"已保存截图: {save_path}")

            frame_idx += 1
            if args.max_frames > 0 and frame_idx >= args.max_frames:
                break

    finally:
        for cap in captures.values():
            try:
                cap.close()
            except Exception:
                pass
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
