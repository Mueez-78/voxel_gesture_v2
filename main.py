"""Voxel Gesture - hand-controlled 3D voxel drawing.

Examples
--------
    python main.py                       # default webcam
    python main.py --camera 1            # second webcam
    python main.py --video clip.mp4      # run the pipeline on a local video file
    python main.py --no-camera           # UI only; draw with the mouse
"""
from __future__ import annotations

import argparse
import sys

from config import AppConfig


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Voxel Gesture - draw 3D voxels with your hands")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--camera", type=int, default=0, metavar="INDEX", help="webcam index (default 0)")
    src.add_argument("--video", metavar="FILE", help="local video file to use instead of a webcam")
    src.add_argument("--no-camera", action="store_true", help="start without any video input (mouse only)")
    p.add_argument("--loop", action="store_true", help="loop the video file")
    p.add_argument("--no-mirror", action="store_true", help="do not mirror the camera image")
    p.add_argument("--no-tracking", action="store_true", help="show video but skip hand tracking")
    p.add_argument("--model", metavar="PATH", help="path to hand_landmarker.task")
    p.add_argument("--size", metavar="WxH", help="window size, e.g. 1360x820")
    return p.parse_args(argv)


def build_config(args: argparse.Namespace) -> AppConfig:
    cfg = AppConfig()
    cfg.camera.mirror = not args.no_mirror
    if args.camera is not None and not args.video:
        cfg.camera.index = args.camera
    if args.model:
        from pathlib import Path
        cfg.model_path = Path(args.model)
    if args.size:
        try:
            w, h = (int(v) for v in args.size.lower().split("x"))
            cfg.ui.window_width, cfg.ui.window_height = w, h
        except ValueError:
            raise SystemExit(f"--size must look like 1360x820, got {args.size!r}")
    return cfg


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = build_config(args)
    try:
        from core.application import VoxelGestureApp
    except ImportError as e:
        print(f"Missing dependency: {e}\nInstall with:  pip install -r requirements.txt", file=sys.stderr)
        return 2
    source = args.video if args.video else cfg.camera.index
    app = VoxelGestureApp(cfg, source, loop_video=args.loop, use_camera=not args.no_camera,
                          use_tracking=not args.no_tracking)
    app.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
