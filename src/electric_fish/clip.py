"""Frame-range and timing math for exporting clips of a recording (no rendering here).

Times are given on the command line as seconds (``75.5``), ``mm:ss.ms`` (``1:15.5``) or a
frame number with an ``f`` suffix (``3775f``). They resolve to video frame indices, which a
:class:`ClipPlan` turns into the frames to render and the output frame rate.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

SOURCE_FPS = 50.0  # every session is filmed at 50 frames/s
MAX_OUTPUT_FPS = 50.0  # higher rates play badly in browsers, PowerPoint and Slack

_CLOCK_RE = re.compile(r"^(?:(\d+):)?(\d+):(\d+(?:\.\d*)?)$")


def parse_time(text: str, fps: float = SOURCE_FPS) -> int:
    """Frame index for ``"75.5"``, ``"75.5s"``, ``"1:15.5"``, ``"0:01:15.5"`` or ``"3775f"``."""
    s = text.strip().lower()
    if s.endswith("f"):
        frame = int(s[:-1])
    else:
        if m := _CLOCK_RE.match(s):
            hours, minutes, seconds = m.groups()
            secs = int(hours or 0) * 3600 + int(minutes) * 60 + float(seconds)
        else:
            try:
                secs = float(s.removesuffix("s"))
            except ValueError:
                raise ValueError(
                    f"Can't read time {text!r}: use seconds (75.5), mm:ss.ms (1:15.5) "
                    "or a frame number (3775f)"
                ) from None
        frame = round(secs * fps)
    if frame < 0:
        raise ValueError(f"Time {text!r} is negative")
    return frame


def format_clock(frame: int, fps: float = SOURCE_FPS) -> str:
    """Frame index as recording time ``mm:ss.mmm`` (``h:mm:ss.mmm`` past an hour)."""
    ms = round(frame * 1000 / fps)
    hours, ms = divmod(ms, 3_600_000)
    minutes, ms = divmod(ms, 60_000)
    seconds, ms = divmod(ms, 1000)
    clock = f"{minutes:02d}:{seconds:02d}.{ms:03d}"
    return f"{hours}:{clock}" if hours else clock


def timeline_window(
    start: int, stop: int, n_video_frames: int, fps: float = SOURCE_FPS, min_seconds: float = 30.0
) -> tuple[int, int]:
    """Frame range for the amplitude timeline: the clip plus half its length on each side.

    At least ``min_seconds`` wide, so the cursor of a short clip still has context, and kept
    inside the video where it fits.
    """
    width = max(2 * (stop - start), round(min_seconds * fps))
    lo = (start + stop) // 2 - width // 2
    lo = max(0, min(lo, n_video_frames - width))
    return lo, lo + width


def auto_step(speed: float, fps: float = SOURCE_FPS, max_fps: float = MAX_OUTPUT_FPS) -> int:
    """Smallest frame step that keeps ``speed``x playback at or below ``max_fps``."""
    return max(1, math.ceil(fps * speed / max_fps - 1e-9))


@dataclass(frozen=True)
class ClipPlan:
    """Which source frames to render and how fast to play them.

    ``start`` is inclusive and ``stop`` exclusive (video frame indices). Every ``step``-th
    frame is rendered, and played at ``output_fps`` so that the clip runs ``speed`` times
    faster than the recording.
    """

    start: int
    stop: int
    step: int
    speed: float
    source_fps: float = SOURCE_FPS

    @property
    def frames(self) -> range:
        return range(self.start, self.stop, self.step)

    @property
    def n_frames(self) -> int:
        return len(self.frames)

    @property
    def output_fps(self) -> float:
        return self.source_fps * self.speed / self.step

    @property
    def source_seconds(self) -> float:
        return (self.stop - self.start) / self.source_fps

    @property
    def output_seconds(self) -> float:
        return self.n_frames / self.output_fps


def plan_clip(
    start: int,
    stop: int,
    n_video_frames: int,
    speed: float = 1.0,
    step: int | None = None,
    fps: float = SOURCE_FPS,
    max_fps: float = MAX_OUTPUT_FPS,
) -> ClipPlan:
    """Check a requested range and pick the frame step.

    ``stop`` is clipped to the end of the video. Without ``step`` the smallest step that keeps
    the output at or below ``max_fps`` is used (1 at real time, 4 at 4x speed).
    """
    if speed <= 0:
        raise ValueError(f"Speed must be positive, got {speed}")
    if step is not None and step < 1:
        raise ValueError(f"Frame step must be at least 1, got {step}")
    stop = min(stop, n_video_frames)
    if start >= stop:
        raise ValueError(
            f"Empty range: start frame {start} is not before end frame {stop} "
            f"(the video has {n_video_frames} frames)"
        )
    plan = ClipPlan(start, stop, step or auto_step(speed, fps, max_fps), speed, fps)
    if plan.output_fps > max_fps * 1.2:
        raise ValueError(
            f"{plan.output_fps:g} frames/s is too fast for most players; "
            f"use a frame step of {auto_step(speed, fps, max_fps)} or more"
        )
    return plan


def parse_span(text: str, fps: float = SOURCE_FPS) -> tuple[int, int]:
    """Frame range for ``"START-END"`` (END exclusive), or one frame for a single time.

    Both ends take the forms :func:`parse_time` reads: ``"333.9-334.1"``, ``"5:06.5-5:07"``,
    ``"16695f-16705f"``.
    """
    if "-" not in text:
        start = parse_time(text, fps)
        return start, start + 1
    a, b = text.split("-", 1)
    start, stop = parse_time(a, fps), parse_time(b, fps)
    if stop <= start:
        raise ValueError(f"Span {text!r} ends before it starts")
    return start, stop


def ring(points, pad: float = 20.0, n: int = 48):
    """Closed circle around the finite (x, y) ``points``, ``pad`` px beyond the farthest one.

    Returns an ``(n + 1, 2)`` array (first point repeated at the end), or ``None`` when no
    point is finite.
    """
    p = np.asarray(points, float).reshape(-1, 2)
    p = p[np.isfinite(p).all(axis=1)]
    if not len(p):
        return None
    center = (p.min(axis=0) + p.max(axis=0)) / 2
    radius = np.linalg.norm(p - center, axis=1).max() + pad
    angle = np.linspace(0, 2 * np.pi, n + 1)
    return center + radius * np.c_[np.cos(angle), np.sin(angle)]
