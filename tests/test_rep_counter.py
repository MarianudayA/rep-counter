"""Tests for rep counting.

The counter only ever sees a joint angle and a timestamp, so a whole workout
can be replayed here as a list of numbers -- including the awkward ones: pauses
at the bottom, jitter on the threshold, and half-reps.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "p05_rep_counter"))

from exercises import (EXERCISES, LEFT, RIGHT, RepCounter, check_curl,  # noqa: E402
                       check_pushup, check_squat, pick_side)

from common.pose import (LEFT_ANKLE, LEFT_ELBOW, LEFT_HIP, LEFT_KNEE,  # noqa: E402
                         LEFT_SHOULDER, LEFT_WRIST, RIGHT_ELBOW,
                         RIGHT_SHOULDER, RIGHT_WRIST, Pose)

CURL = EXERCISES["curl"]
PRESS = EXERCISES["press"]
N_LANDMARKS = 33
DT = 1 / 30


def feed(counter: RepCounter, angles, dt: float = DT, start: float = 0.0) -> float:
    """Replay a sequence of angles at a fixed frame rate."""
    t = start
    for angle in angles:
        counter.update(float(angle), t)
        t += dt
    return t


def ramp(a: float, b: float, frames: int) -> list[float]:
    return list(np.linspace(a, b, frames))


def curl_cycle(bottom: float = 35.0, top: float = 170.0, frames: int = 12) -> list[float]:
    """One full curl: straight arm, bend, straighten."""
    return ramp(top, bottom, frames) + ramp(bottom, top, frames)


def make_pose(points: dict[int, tuple[float, float]], visibility: dict[int, float] | None = None):
    pts = np.zeros((N_LANDMARKS, 2), dtype=np.float32)
    vis = np.zeros(N_LANDMARKS, dtype=np.float32)
    for idx, xy in points.items():
        pts[idx] = xy
        vis[idx] = 1.0
    for idx, v in (visibility or {}).items():
        vis[idx] = v
    return Pose(pts=pts, vis=vis, norm=np.zeros((N_LANDMARKS, 3), dtype=np.float32))


# -- counting ------------------------------------------------------------
def test_one_curl_counts_one_rep():
    counter = RepCounter(CURL)
    feed(counter, curl_cycle())
    assert counter.count == 1


def test_three_curls_count_three():
    counter = RepCounter(CURL)
    feed(counter, curl_cycle() * 3)
    assert counter.count == 3


def test_pausing_at_the_bottom_still_counts_one():
    """The naive `if angle < 90` version counts one rep per frame here."""
    counter = RepCounter(CURL)
    feed(counter, ramp(170, 35, 10) + [35.0] * 60 + ramp(35, 170, 10))
    assert counter.count == 1


def test_jitter_on_the_threshold_counts_nothing():
    """An arm held half-bent wobbles across one threshold constantly."""
    counter = RepCounter(CURL)
    feed(counter, [55.0, 65.0] * 40)
    assert counter.count == 0


def test_barely_bending_is_not_a_rep_at_all():
    """Never reaching the bent state means nothing happened to count."""
    counter = RepCounter(CURL)
    feed(counter, ramp(170, 120, 12) + ramp(120, 170, 12))
    assert counter.count == 0
    assert counter.partials == 0


def test_shallow_rep_counts_but_is_flagged():
    """It happened -- refusing to count it just annoys the person training."""
    counter = RepCounter(CURL)
    feed(counter, ramp(170, 55, 12) + ramp(55, 170, 12))
    assert counter.count == 1
    assert counter.partials == 1
    assert counter.reps[0].shallow
    assert "go deeper" in counter.reps[0].note


def test_rep_that_stops_short_of_lockout_is_flagged():
    counter = RepCounter(CURL)
    feed(counter, ramp(155, 30, 12) + ramp(30, 152, 12))
    assert counter.count == 1
    assert "finish the rep" in counter.reps[0].note


def test_clean_rep_has_no_complaints():
    counter = RepCounter(CURL)
    feed(counter, curl_cycle(bottom=35, top=175, frames=15))
    assert counter.count == 1
    assert counter.reps[0].shallow is False
    assert counter.reps[0].note == ""


def test_impossibly_fast_rep_is_rejected():
    """Two frames of tracker noise should not become a repetition."""
    counter = RepCounter(CURL, min_rep_seconds=0.5)
    feed(counter, [170.0, 30.0, 170.0], dt=0.03)
    assert counter.count == 0
    assert "too fast" in counter.last_message


def test_slow_deliberate_rep_is_accepted():
    counter = RepCounter(CURL, min_rep_seconds=0.5)
    feed(counter, curl_cycle(frames=45))
    assert counter.count == 1
    assert counter.reps[0].seconds > 0.5


def test_rep_records_range_and_duration():
    counter = RepCounter(CURL)
    feed(counter, curl_cycle(bottom=30, top=175, frames=20))
    rep = counter.reps[0]
    assert rep.min_angle == pytest.approx(30, abs=2)
    assert rep.max_angle == pytest.approx(175, abs=2)
    assert rep.rom > 140
    # The rep closes when the arm passes the extension threshold, a few frames
    # before the ramp ends -- so it is a little shorter than the full sequence.
    assert 0.9 < rep.seconds < 40 * DT


def test_stage_follows_the_movement():
    counter = RepCounter(CURL)
    feed(counter, ramp(170, 35, 12))
    assert counter.stage == "down"
    feed(counter, ramp(35, 170, 12), start=1.0)
    assert counter.stage == "up"


# -- which end of the movement counts ------------------------------------
def test_press_counts_on_the_way_down():
    """A press starts and ends at the shoulders, so the rep closes when bent."""
    counter = RepCounter(PRESS)
    feed(counter, ramp(60, 175, 15) + ramp(175, 60, 15))
    assert counter.count == 1


def test_press_does_not_count_at_the_top():
    counter = RepCounter(PRESS)
    feed(counter, ramp(60, 175, 15))
    assert counter.count == 0


def test_starting_position_does_not_score_a_free_rep():
    """A press begins already bent, which naively trips the counter at t=0."""
    counter = RepCounter(PRESS)
    feed(counter, [60.0] * 30)
    assert counter.count == 0


# -- stats ---------------------------------------------------------------
def test_summary_reports_averages():
    counter = RepCounter(CURL)
    feed(counter, curl_cycle(frames=20) * 3)
    assert counter.count == 3
    assert counter.average_rom > 100
    assert "3 reps" in counter.summary()


def test_reset_clears_everything():
    counter = RepCounter(CURL)
    feed(counter, curl_cycle() * 2)
    counter.reset()
    assert counter.count == 0
    assert counter.partials == 0
    assert counter.summary().endswith("no reps")


# -- side selection ------------------------------------------------------
def test_picks_the_better_seen_side():
    pose = make_pose(
        {LEFT_SHOULDER: (100, 100), LEFT_ELBOW: (100, 200), LEFT_WRIST: (100, 300),
         RIGHT_SHOULDER: (300, 100), RIGHT_ELBOW: (300, 200), RIGHT_WRIST: (300, 300)},
        visibility={LEFT_ELBOW: 0.2},
    )
    assert pick_side(pose, CURL) == RIGHT


def test_ties_go_to_the_left():
    pose = make_pose(
        {LEFT_SHOULDER: (100, 100), LEFT_ELBOW: (100, 200), LEFT_WRIST: (100, 300),
         RIGHT_SHOULDER: (300, 100), RIGHT_ELBOW: (300, 200), RIGHT_WRIST: (300, 300)})
    assert pick_side(pose, CURL) == LEFT


def test_angle_is_measured_at_the_middle_joint():
    """A straight arm is 180 degrees, a folded one much less."""
    straight = make_pose({LEFT_SHOULDER: (100, 100), LEFT_ELBOW: (100, 200),
                          LEFT_WRIST: (100, 300)})
    folded = make_pose({LEFT_SHOULDER: (100, 100), LEFT_ELBOW: (100, 200),
                        LEFT_WRIST: (100, 105)})
    assert CURL.angle(straight, LEFT) == pytest.approx(180, abs=1)
    assert CURL.angle(folded, LEFT) < 20


# -- form checks ---------------------------------------------------------
def test_curl_flags_a_swinging_elbow():
    tucked = make_pose({LEFT_HIP: (100, 400), LEFT_SHOULDER: (100, 200),
                        LEFT_ELBOW: (105, 300), LEFT_WRIST: (105, 260)})
    swung = make_pose({LEFT_HIP: (100, 400), LEFT_SHOULDER: (100, 200),
                       LEFT_ELBOW: (220, 250), LEFT_WRIST: (220, 210)})
    assert check_curl(tucked, LEFT) == []
    assert "elbow swinging" in check_curl(swung, LEFT)


def test_curl_form_check_is_skipped_when_the_hip_is_hidden():
    pose = make_pose({LEFT_HIP: (100, 400), LEFT_SHOULDER: (100, 200),
                      LEFT_ELBOW: (220, 250), LEFT_WRIST: (220, 210)},
                     visibility={LEFT_HIP: 0.1})
    assert check_curl(pose, LEFT) == []


def test_pushup_flags_sagging_hips():
    straight = make_pose({LEFT_SHOULDER: (100, 200), LEFT_HIP: (250, 205),
                          LEFT_KNEE: (400, 210)})
    sagging = make_pose({LEFT_SHOULDER: (100, 200), LEFT_HIP: (250, 320),
                         LEFT_KNEE: (400, 210)})
    assert check_pushup(straight, LEFT) == []
    assert "hips sagging" in check_pushup(sagging, LEFT)


def test_squat_flags_a_folded_back():
    upright = make_pose({LEFT_HIP: (200, 400), LEFT_SHOULDER: (205, 200)})
    folded = make_pose({LEFT_HIP: (200, 400), LEFT_SHOULDER: (450, 250)})
    assert check_squat(upright, LEFT) == []
    assert "back too far forward" in check_squat(folded, LEFT)
