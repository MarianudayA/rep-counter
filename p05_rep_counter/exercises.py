"""Exercise definitions and rep counting.

A rep is a round trip of one joint angle: bend, then straighten. Counting it
sounds like `if angle < 90: count += 1`, which in practice counts thirty reps
while you pause at the bottom. What actually works is a state machine with
three guards:

* hysteresis, so an angle hovering at the threshold cannot flicker;
* a minimum duration, so tracker noise cannot flash through a whole rep;
* depth targets, so a rep that technically happened but was cut short still
  counts, and still gets told off.

The two angle pairs are doing different jobs. `flexed_below` / `extended_above`
decide whether a rep happened at all; `target_flex` / `target_extend` decide
whether it was any good. Making one pair do both jobs does not work: the state
thresholds have to be lenient enough to trigger, which makes them useless as a
quality bar.

The exercise table is data, so adding a movement means adding a row, not a
branch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from common.filters import Schmitt
from common.geometry import inclination, joint_angle
from common.pose import (LEFT_ANKLE, LEFT_ELBOW, LEFT_HIP, LEFT_KNEE,
                         LEFT_SHOULDER, LEFT_WRIST, RIGHT_ANKLE, RIGHT_ELBOW,
                         RIGHT_HIP, RIGHT_KNEE, RIGHT_SHOULDER, RIGHT_WRIST,
                         Pose)

# Landmarks come in left/right pairs; specs are written for the left side and
# mirrored through this table.
MIRROR = {
    LEFT_SHOULDER: RIGHT_SHOULDER, LEFT_ELBOW: RIGHT_ELBOW, LEFT_WRIST: RIGHT_WRIST,
    LEFT_HIP: RIGHT_HIP, LEFT_KNEE: RIGHT_KNEE, LEFT_ANKLE: RIGHT_ANKLE,
}

LEFT, RIGHT = "left", "right"

EXTEND, FLEX = "extend", "flex"     # which end of the movement completes a rep
UP, DOWN = "up", "down"


def mirrored(idx: int, side: str) -> int:
    return MIRROR[idx] if side == RIGHT else idx


# -- form checks ---------------------------------------------------------
# Each returns a list of complaints, or [] when the movement looks clean.

def check_curl(pose: Pose, side: str) -> list[str]:
    """The upper arm should hang still; swinging it turns a curl into a heave."""
    shoulder = pose.pts[mirrored(LEFT_SHOULDER, side)]
    elbow = pose.pts[mirrored(LEFT_ELBOW, side)]
    hip = pose.pts[mirrored(LEFT_HIP, side)]
    if not pose.visible(mirrored(LEFT_HIP, side), threshold=0.4):
        return []
    return ["elbow swinging"] if joint_angle(hip, shoulder, elbow) > 35 else []


def check_squat(pose: Pose, side: str) -> list[str]:
    hip = pose.pts[mirrored(LEFT_HIP, side)]
    shoulder = pose.pts[mirrored(LEFT_SHOULDER, side)]
    return ["back too far forward"] if inclination(hip, shoulder) > 50 else []


def check_pushup(pose: Pose, side: str) -> list[str]:
    """Shoulder, hip and knee should form a straight line."""
    shoulder = pose.pts[mirrored(LEFT_SHOULDER, side)]
    hip = pose.pts[mirrored(LEFT_HIP, side)]
    knee = pose.pts[mirrored(LEFT_KNEE, side)]
    if not pose.visible(mirrored(LEFT_KNEE, side), threshold=0.4):
        return []
    return ["hips sagging"] if joint_angle(shoulder, hip, knee) < 155 else []


def check_press(pose: Pose, side: str) -> list[str]:
    """At the top the wrist belongs above the shoulder, not in front of it."""
    wrist = pose.pts[mirrored(LEFT_WRIST, side)]
    shoulder = pose.pts[mirrored(LEFT_SHOULDER, side)]
    return [] if wrist[1] < shoulder[1] else ["press higher"]


@dataclass(frozen=True)
class Exercise:
    """One movement: which joint to watch, and what counts as a rep."""

    key: str
    name: str
    joints: tuple[int, int, int]    # left-side landmark triple, angle at the middle
    flexed_below: float             # degrees: bent enough to have started a rep
    extended_above: float           # degrees: straight enough to have finished one
    target_flex: float              # how deep a good rep goes
    target_extend: float            # how straight a good rep finishes
    counts_on: str = EXTEND         # rep completes on returning to this end
    form: Callable[[Pose, str], list[str]] | None = None
    hint: str = ""

    def angle(self, pose: Pose, side: str) -> float:
        a, b, c = (mirrored(j, side) for j in self.joints)
        return joint_angle(pose.pts[a], pose.pts[b], pose.pts[c])

    def visible(self, pose: Pose, side: str, threshold: float = 0.5) -> bool:
        return pose.visible(*(mirrored(j, side) for j in self.joints), threshold=threshold)

    def confidence(self, pose: Pose, side: str) -> float:
        return float(min(pose.vis[mirrored(j, side)] for j in self.joints))


EXERCISES: dict[str, Exercise] = {
    "curl": Exercise(
        key="curl", name="Bicep curl",
        joints=(LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST),
        flexed_below=60, extended_above=150, target_flex=45, target_extend=160,
        counts_on=EXTEND, form=check_curl,
        hint="stand side-on, arm fully down between reps",
    ),
    "squat": Exercise(
        key="squat", name="Squat",
        joints=(LEFT_HIP, LEFT_KNEE, LEFT_ANKLE),
        flexed_below=100, extended_above=160, target_flex=90, target_extend=168,
        counts_on=EXTEND, form=check_squat,
        hint="stand back so hips and knees stay in frame",
    ),
    "pushup": Exercise(
        key="pushup", name="Push-up",
        joints=(LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST),
        flexed_below=95, extended_above=155, target_flex=85, target_extend=165,
        counts_on=EXTEND, form=check_pushup,
        hint="camera at floor level, side-on",
    ),
    "press": Exercise(
        key="press", name="Shoulder press",
        joints=(LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST),
        flexed_below=80, extended_above=160, target_flex=70, target_extend=168,
        counts_on=FLEX, form=check_press,
        hint="rep counts when you come back down to your shoulders",
    ),
}


@dataclass
class Rep:
    """One completed repetition."""

    index: int
    seconds: float
    min_angle: float
    max_angle: float
    shallow: bool = False       # happened, but did not reach the depth target
    note: str = ""

    @property
    def rom(self) -> float:
        return self.max_angle - self.min_angle


def pick_side(pose: Pose, exercise: Exercise) -> str:
    """Whichever side of the body the camera can see better."""
    return LEFT if exercise.confidence(pose, LEFT) >= exercise.confidence(pose, RIGHT) else RIGHT


class RepCounter:
    """Counts reps of one exercise from a stream of joint angles."""

    MIN_REP_SECONDS = 0.5

    def __init__(self, exercise: Exercise, min_rep_seconds: float | None = None):
        self.exercise = exercise
        self.min_rep_seconds = (self.MIN_REP_SECONDS if min_rep_seconds is None
                                else min_rep_seconds)
        # Schmitt is True while the joint is bent.
        self._bent = Schmitt(low=exercise.flexed_below, high=exercise.extended_above)
        self.reps: list[Rep] = []
        self.partials = 0
        self.stage = UP
        self._min_angle = 180.0
        self._max_angle = 0.0
        self._started: float | None = None
        self.last_message = ""

    @property
    def count(self) -> int:
        return len(self.reps)

    def reset(self) -> None:
        self.__init__(self.exercise, self.min_rep_seconds)

    def update(self, angle: float, now: float) -> Rep | None:
        """Feed one frame's joint angle; returns the Rep when one completes."""
        bent = self._bent(angle)
        self.stage = DOWN if bent else UP

        if self._started is None:
            self._started = now
        self._min_angle = min(self._min_angle, angle)
        self._max_angle = max(self._max_angle, angle)

        completed = self._bent.fell if self.exercise.counts_on == EXTEND else self._bent.rose
        if not completed:
            return None

        seconds = now - self._started
        min_angle, max_angle = self._min_angle, self._max_angle
        self._restart(now)

        if seconds < self.min_rep_seconds:
            # Faster than any real repetition: almost certainly tracker noise.
            self.last_message = "too fast to count"
            return None

        faults = []
        if min_angle > self.exercise.target_flex:
            faults.append("go deeper")
        if max_angle < self.exercise.target_extend:
            faults.append("finish the rep")

        rep = Rep(index=len(self.reps) + 1, seconds=seconds,
                  min_angle=min_angle, max_angle=max_angle,
                  shallow=bool(faults), note=", ".join(faults))
        self.reps.append(rep)
        if rep.shallow:
            self.partials += 1
        self.last_message = (f"rep {rep.index} - {rep.note}" if rep.shallow
                             else f"rep {rep.index} - {rep.seconds:.1f}s, {rep.rom:.0f} deg")
        return rep

    def _restart(self, now: float) -> None:
        self._started = now
        self._min_angle = 180.0
        self._max_angle = 0.0

    # -- session stats ---------------------------------------------------
    @property
    def average_seconds(self) -> float:
        return (sum(r.seconds for r in self.reps) / len(self.reps)) if self.reps else 0.0

    @property
    def average_rom(self) -> float:
        return (sum(r.rom for r in self.reps) / len(self.reps)) if self.reps else 0.0

    def summary(self) -> str:
        if not self.reps:
            return f"{self.exercise.name}: no reps"
        return (f"{self.exercise.name}: {self.count} reps, "
                f"{self.average_seconds:.1f}s each, "
                f"{self.average_rom:.0f} deg average range"
                + (f", {self.partials} shallow" if self.partials else ""))
