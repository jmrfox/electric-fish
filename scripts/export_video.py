"""Render a stretch of a recording in the video viewer's layout to a shareable MP4.

    uv run --group viz python scripts/export_video.py RECORDING START END [-o OUT.mp4]
        [--speed 1] [--step N]

START and END are seconds (``75.5``), ``mm:ss.ms`` (``1:15.5``) or frame numbers (``3775f``).
The clip shows the same panels as ``video_viewer.py`` (video with every fish's skeleton, the
stacked voltage of the nearest EOD, the amplitude timeline with its cursor) plus the recording
name and time burned into the top-left corner. The output is H.264 / yuv420p with even
dimensions, which plays in browsers, QuickTime, PowerPoint and Slack.

``--speed 4`` plays four times faster than real time; frames are skipped so the output stays at
or below 50 frames/s (``--step`` overrides the skip). Rendering is offscreen with wgpu and needs
no window. ffmpeg comes from the ``imageio-ffmpeg`` package, no system install needed.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from video_viewer import VideoViewer

from electric_fish.clip import format_clock, parse_time, plan_clip, timeline_window

LABEL_SCALE = 0.75
LABEL_THICKNESS = 2


def burn_label(rgb: np.ndarray, text: str) -> None:
    """Draw ``text`` in white on a dark box in the top-left corner, in place."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (w, h), baseline = cv2.getTextSize(text, font, LABEL_SCALE, LABEL_THICKNESS)
    x, y, pad = 12, 32 + h, 6  # just below the panel titles
    cv2.rectangle(rgb, (x - pad, y - h - pad), (x + w + pad, y + baseline + pad), (0, 0, 0), -1)
    cv2.putText(rgb, text, (x, y), font, LABEL_SCALE, (255, 255, 255), LABEL_THICKNESS, cv2.LINE_AA)


def render_rgb(viewer: VideoViewer) -> np.ndarray:
    """Draw the figure and return it as RGB, cropped to even width and height for yuv420p."""
    rgba = np.asarray(viewer.fig.canvas.draw())
    h, w = rgba.shape[:2]
    return np.ascontiguousarray(rgba[: h - h % 2, : w - w % 2, :3])


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("recording", help="recording timestamp, e.g. 2024-02-20T12_56_22")
    parser.add_argument("start", help="seconds, mm:ss.ms, or frame with an f suffix")
    parser.add_argument("end", help="same forms as START; the end frame is not included")
    parser.add_argument("-o", "--output", type=Path, help="default: <recording>_<start>-<end>.mp4")
    parser.add_argument("--speed", type=float, default=1.0, help="playback speed (default 1)")
    parser.add_argument("--step", type=int, help="render every Nth frame (default: from speed)")
    parser.add_argument(
        "--full-timeline",
        action="store_true",
        help="show the whole session in the amplitude timeline (default: zoom to the clip)",
    )
    parser.add_argument("--quality", type=float, default=7, help="0-10, ffmpeg quality (7)")
    args = parser.parse_args()

    t0 = time.perf_counter()
    viewer = VideoViewer(args.recording, canvas="offscreen")
    viewer.show()
    fps = viewer.video.fps or 50.0
    plan = plan_clip(
        parse_time(args.start, fps),
        parse_time(args.end, fps),
        len(viewer.video),
        speed=args.speed,
        step=args.step,
        fps=fps,
    )
    for subplot in viewer.fig:
        subplot.toolbar = False  # the imgui buttons mean nothing in a video
    if not args.full_timeline:
        viewer.fig["EOD amplitude"].x_range = timeline_window(
            plan.start, plan.stop, len(viewer.video), fps
        )
    out = args.output or Path(f"{args.recording}_{plan.start}-{plan.stop}.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    speed_tag = "" if plan.speed == 1 else f"  ({plan.speed:g}x)"
    print(
        f"{args.recording}: frames {plan.start}-{plan.stop} step {plan.step} "
        f"({format_clock(plan.start, fps)}-{format_clock(plan.stop, fps)}, "
        f"{plan.source_seconds:.1f} s) -> {plan.n_frames} frames at {plan.output_fps:g} fps, "
        f"{plan.output_seconds:.1f} s of video",
        file=sys.stderr,
    )

    writer = None
    t1 = time.perf_counter()
    for i, frame in enumerate(plan.frames, 1):
        viewer.cursor.selection = frame  # moves the cursor and updates every panel
        rgb = render_rgb(viewer)
        burn_label(rgb, f"{args.recording}  {format_clock(frame, fps)}{speed_tag}")
        if writer is None:
            writer = imageio_ffmpeg.write_frames(
                str(out),
                (rgb.shape[1], rgb.shape[0]),
                fps=plan.output_fps,
                codec="libx264",
                pix_fmt_out="yuv420p",
                quality=args.quality,
                macro_block_size=2,
                output_params=["-movflags", "+faststart"],
            )
            writer.send(None)
        writer.send(rgb)
        if i % 25 == 0 or i == plan.n_frames:
            rate = i / (time.perf_counter() - t1)
            eta = (plan.n_frames - i) / rate
            print(
                f"\r  {i}/{plan.n_frames} frames  {rate:.1f} frames/s  ETA {eta:4.0f} s ",
                end="",
                file=sys.stderr,
                flush=True,
            )
    writer.close()
    total = time.perf_counter() - t0
    print(
        f"\nWrote {out} ({out.stat().st_size / 1e6:.1f} MB) in {total:.0f} s "
        f"({plan.n_frames / (time.perf_counter() - t1):.1f} frames/s rendering)",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
