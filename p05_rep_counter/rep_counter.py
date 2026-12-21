"""Project 5 -- Exercise Rep Counter.

Counts curls, squats, push-ups and shoulder presses from the webcam, times each
rep, and complains when one is cut short.

    python p05_rep_counter/rep_counter.py
    python p05_rep_counter/rep_counter.py --exercise squat

Stand side-on where the working joint is clearly visible. The counter picks the
better-seen side of your body automatically and shows the joint angle it is
tracking, so when a rep does not register you can see why.

Keys:  q / ESC quit  |  1-4 exercise  |  r reset  |  b beep  |  d debug
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from exercises import EXERCISES, RepCounter, mirrored, pick_side  # noqa: E402

from common.camera import CameraStream  # noqa: E402
from common.hud import (AMBER, BLUE, FpsMeter, GREEN, GREY, RED, WHITE, bar, lines, panel,  # noqa: E402
                        save_shot, status_bar, text)
from common.pose import PoseTracker  # noqa: E402

ORDER = ["curl", "squat", "pushup", "press"]


def beep(ok: bool = True) -> None:
    try:
        import winsound

        winsound.Beep(660 if ok else 300, 90)
    except Exception:
        pass


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Count exercise reps")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--exercise", default="curl", choices=ORDER)
    ap.add_argument("--model", default="pose_landmarker_full.task",
                    choices=["pose_landmarker_lite.task", "pose_landmarker_full.task",
                             "pose_landmarker_heavy.task"],
                    help="full is slower but tracks limbs more steadily")
    ap.add_argument("--beep", action="store_true", help="sound on each rep")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--selftest", type=int, default=0, metavar="N")
    ap.add_argument("--shot", metavar="PATH",
                    help="save one composed frame, overlay included, to PATH and exit")
    args = ap.parse_args(argv)
    # --shot reuses the selftest path, which builds exactly the frame imshow
    # would receive; 30 frames lets meters and state text settle first.
    if args.shot:
        args.selftest = args.selftest or 30
        if "camera" in vars(args):
            args.camera = -1     # synthetic backdrop: no webcam, nobody's room
    return args


def draw_angle_gauge(frame, pose, exercise, side, angle) -> None:
    """Mark the tracked joint and draw the angle as an arc on the limb."""
    a, b, c = (mirrored(j, side) for j in exercise.joints)
    pa, pb, pc = pose.pts[a], pose.pts[b], pose.pts[c]
    for start, end in ((pa, pb), (pb, pc)):
        cv2.line(frame, tuple(np.int32(start)), tuple(np.int32(end)), AMBER, 3, cv2.LINE_AA)

    radius = int(max(30, np.linalg.norm(pa - pb) * 0.35))
    start_angle = float(np.degrees(np.arctan2(pa[1] - pb[1], pa[0] - pb[0])))
    cv2.ellipse(frame, tuple(np.int32(pb)), (radius, radius), start_angle,
                0, angle, WHITE, 2, cv2.LINE_AA)
    cv2.circle(frame, tuple(np.int32(pb)), 8, WHITE, -1, cv2.LINE_AA)
    text(frame, f"{angle:3.0f}", (pb[0] + radius + 8, pb[1]), 0.7, WHITE, 2)


def main(argv=None) -> int:
    args = parse_args(argv)
    exercise = EXERCISES[args.exercise]
    counter = RepCounter(exercise)
    sound = args.beep
    debug = args.debug
    fps_meter = FpsMeter()
    flash = ("", 0.0, GREEN)
    faults: list[str] = []

    with CameraStream(args.camera, args.width, args.height) as cam, \
            PoseTracker(model=args.model) as tracker:
        window = "Rep Counter"
        if not args.selftest:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)

        rendered = 0
        while True:
            frame = cam.read()
            if frame is None:
                continue
            h, w = frame.shape[:2]
            now = time.time()
            fps = fps_meter.tick()

            pose = tracker.process(frame)
            angle = None
            side = None
            if pose is not None:
                side = pick_side(pose, exercise)
                if exercise.visible(pose, side, threshold=0.4):
                    angle = exercise.angle(pose, side)
                    rep = counter.update(angle, now)
                    faults = exercise.form(pose, side) if exercise.form else []
                    if rep is not None:
                        flash = (f"{counter.count}", now, AMBER if rep.shallow else GREEN)
                        if sound:
                            beep(ok=not rep.shallow)

            if pose is not None:
                tracker.draw(frame, pose, GREEN if angle is not None else GREY)
                if angle is not None:
                    draw_angle_gauge(frame, pose, exercise, side, angle)

            # -- count, big ------------------------------------------------
            panel(frame, 0, 0, 300, 130, alpha=0.5)
            text(frame, str(counter.count), (24, 100), 3.0, WHITE, 5)
            text(frame, exercise.name, (24, 32), 0.7, GREY)
            text(frame, counter.stage.upper(), (170, 60), 0.8,
                 AMBER if counter.stage == "down" else GREEN, 2)
            if counter.partials:
                text(frame, f"{counter.partials} shallow", (170, 90), 0.5, AMBER)

            # -- range of motion for the rep in progress -------------------
            if angle is not None:
                span = max(1.0, exercise.extended_above - exercise.flexed_below)
                progress = 1 - (angle - exercise.flexed_below) / span
                bar(frame, 24, 150, 240, 14, float(np.clip(progress, 0, 1)),
                    color=BLUE if counter.stage == "down" else GREY)
                text(frame, f"target {exercise.target_flex:.0f}"
                            f"-{exercise.target_extend:.0f} deg", (24, 144), 0.45, GREY)

            # -- coaching --------------------------------------------------
            if faults:
                text(frame, " / ".join(faults).upper(), (24, h - 110), 0.7, RED, 2)
            if counter.last_message:
                text(frame, counter.last_message, (24, h - 82), 0.55, GREY)

            note, when, colour = flash
            if note and now - when < 0.6:
                size = cv2.getTextSize(note, cv2.FONT_HERSHEY_SIMPLEX, 4.0, 8)[0]
                text(frame, note, ((w - size[0]) // 2, (h + size[1]) // 2), 4.0, colour, 8)

            if pose is None:
                for i, (s, sc) in enumerate((("step into frame", 0.8), (exercise.hint, 0.6))):
                    tw = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, sc, 1)[0][0]
                    text(frame, s, ((w - tw) // 2, 60 + i * 30), sc, WHITE if i == 0 else AMBER)
            elif angle is None:
                text(frame, f"{exercise.hint}", (320, 40), 0.6, AMBER)

            menu = [f"{i + 1} {EXERCISES[k].name}" for i, k in enumerate(ORDER)]
            lines(frame, menu, x=w - 210, y=40, scale=0.5, line_h=20,
                  color=WHITE)
            if debug and angle is not None:
                lines(frame, [
                    f"side      {side}",
                    f"angle     {angle:6.1f}",
                    f"state     {counter.stage}",
                    f"avg rep   {counter.average_seconds:.1f}s",
                    f"avg range {counter.average_rom:.0f} deg",
                ], x=w - 210, y=150, scale=0.45, line_h=18, color=GREY)

            status_bar(frame, fps, f"{exercise.name}   1-4 switch   r reset   "
                                   f"b beep[{'on' if sound else 'off'}]")

            rendered += 1
            if args.selftest:
                if rendered >= args.selftest:
                    print(f"selftest ok: {rendered} frames, {fps:.1f} FPS, "
                          f"exercise={exercise.key}, angle="
                          f"{'none' if angle is None else f'{angle:.0f}'}, "
                          f"reps={counter.count}")
                    if args.shot:
                        save_shot(args.shot, frame)
                    break
                continue

            cv2.imshow(window, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in (ord("1"), ord("2"), ord("3"), ord("4")):
                exercise = EXERCISES[ORDER[key - ord("1")]]
                counter = RepCounter(exercise)
                faults = []
            if key == ord("r"):
                counter.reset()
            if key == ord("b"):
                sound = not sound
            if key == ord("d"):
                debug = not debug
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break

    print(counter.summary())
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
