import numpy as np
import pytest

from electric_fish.clip import (
    auto_step,
    format_clock,
    parse_span,
    parse_time,
    plan_clip,
    ring,
    timeline_window,
)


@pytest.mark.parametrize(
    "text, frame",
    [
        ("0", 0),
        ("75.5", 3775),
        ("75.5s", 3775),
        (" 1:15.5 ", 3775),
        ("08:15", 24750),
        ("0:08:15", 24750),
        ("1:00:00", 180_000),
        ("3775f", 3775),
        ("0.01", 0),  # rounds to the nearest frame
        ("0.03", 2),
    ],
)
def test_parse_time(text, frame):
    assert parse_time(text) == frame


def test_parse_time_other_fps():
    assert parse_time("2", fps=25) == 50
    assert parse_time("7f", fps=25) == 7


@pytest.mark.parametrize("text", ["abc", "1:2:3:4", "-1", "-5f", ""])
def test_parse_time_rejects(text):
    with pytest.raises(ValueError):
        parse_time(text)


@pytest.mark.parametrize(
    "frame, clock",
    [(0, "00:00.000"), (1, "00:00.020"), (3775, "01:15.500"), (180_049, "1:00:00.980")],
)
def test_format_clock(frame, clock):
    assert format_clock(frame) == clock


def test_format_clock_round_trips():
    for frame in (0, 49, 24750, 59999):
        assert parse_time(format_clock(frame)) == frame


@pytest.mark.parametrize("speed, step", [(1, 1), (0.5, 1), (1.5, 2), (2, 2), (4, 4), (10, 10)])
def test_auto_step(speed, step):
    assert auto_step(speed) == step


def test_plan_real_time():
    plan = plan_clip(24750, 25500, 60000)
    assert plan.frames == range(24750, 25500)
    assert plan.n_frames == 750
    assert plan.output_fps == 50
    assert plan.source_seconds == plan.output_seconds == 15


def test_plan_speed_skips_frames_to_keep_fps():
    plan = plan_clip(0, 3000, 60000, speed=4)  # one minute at 4x -> 15 s
    assert plan.step == 4
    assert plan.output_fps == 50
    assert plan.n_frames == 750
    assert plan.output_seconds == 15


def test_plan_explicit_step_real_time():
    plan = plan_clip(0, 1000, 60000, step=5)  # every 5th frame, still real time
    assert plan.output_fps == 10
    assert plan.n_frames == 200
    assert plan.output_seconds == plan.source_seconds == 20


def test_plan_uneven_range():
    plan = plan_clip(0, 11, 100, step=3)
    assert list(plan.frames) == [0, 3, 6, 9]


def test_plan_clips_to_video_end():
    plan = plan_clip(90, 500, 100)
    assert plan.stop == 100
    assert plan.n_frames == 10


@pytest.mark.parametrize(
    "start, stop, kwargs",
    [
        (100, 100, {}),
        (200, 100, {}),
        (150, 300, {}),  # starts after the end of a 100-frame video
        (0, 10, {"speed": 0}),
        (0, 10, {"step": 0}),
        (0, 10, {"speed": 4, "step": 1}),  # 200 fps
    ],
)
def test_plan_rejects(start, stop, kwargs):
    with pytest.raises(ValueError):
        plan_clip(start, stop, 100, **kwargs)


def test_timeline_window():
    assert timeline_window(24750, 25500, 60000) == (24375, 25875)  # 30 s minimum
    assert timeline_window(10000, 13000, 60000) == (8500, 14500)  # clip + half each side
    assert timeline_window(0, 100, 60000) == (0, 1500)  # kept inside the video
    assert timeline_window(59900, 60000, 60000) == (58500, 60000)
    assert timeline_window(0, 100, 1000) == (0, 1500)  # video shorter than the window


@pytest.mark.parametrize(
    "text, span",
    [
        ("333.9-334.1", (16695, 16705)),
        ("16695f-16705f", (16695, 16705)),
        ("0:10", (500, 501)),
        ("5:06.5-5:07", (15325, 15350)),
        ("10", (500, 501)),
    ],
)
def test_parse_span(text, span):
    assert parse_span(text) == span


@pytest.mark.parametrize("text", ["12-10", "5-5", "1-2-3", "a-b"])
def test_parse_span_rejects(text):
    with pytest.raises(ValueError):
        parse_span(text)


def test_ring_encloses_points():
    pts = np.array([[100, 100], [200, 100], [np.nan, np.nan], [150, 180]])
    r = ring(pts, pad=10, n=32)
    assert r.shape == (33, 2)
    np.testing.assert_allclose(r[0], r[-1])
    center = r[:-1].mean(axis=0)
    radius = np.linalg.norm(r - center, axis=1)
    finite = pts[np.isfinite(pts).all(axis=1)]
    assert np.linalg.norm(finite - center, axis=1).max() + 10 == pytest.approx(radius.min())


def test_ring_no_points():
    assert ring(np.full((5, 2), np.nan)) is None
