# Rep Counter

Counts curls, squats, push-ups and shoulder presses from the webcam, times each
rep, and complains when one is cut short.

## Try it — no coding needed (Windows)

1. Install [Python 3.12](https://www.python.org/downloads/release/python-31210/).
   During install, tick **"Add python.exe to PATH"**.
2. On this page, click **Code → Download ZIP**, then unzip it.
3. Double-click **`Start.bat`**. The first run sets everything up (a few
   minutes, once); after that it opens straight away.

You need a webcam. Everything runs on your computer — nothing is uploaded.

## Setup for developers (any OS)

```
git clone https://github.com/MarianudayA/rep-counter.git
cd rep-counter
python -m venv .venv
.venv\Scripts\activate          # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
python setup_models.py pose_landmarker_lite.task
python p05_rep_counter/rep_counter.py
```

Tests: `pip install pytest && pytest -q`

## About

    python p05_rep_counter/rep_counter.py
    python p05_rep_counter/rep_counter.py --exercise squat

Stand side-on where the working joint is clearly visible. The counter picks the
better-seen side of your body automatically and shows the joint angle it is
tracking, so when a rep does not register you can see why.

Keys:  q / ESC quit  |  1-4 exercise  |  r reset  |  b beep  |  d debug

## The interface

<img src="p05_rep_counter/output/ui.png" width="640" alt="Project 5 — Exercise Rep Counter on screen">

Captured with `--shot`, which renders the real display over a
synthetic backdrop — no camera, and nobody's room in the frame.
Point it at a live session with `--camera 0 --shot mine.png`.

## Run

```
python p05_rep_counter/rep_counter.py
```

<details><summary>Options</summary>

```
usage: rep_counter.py [-h] [--camera CAMERA] [--width WIDTH] [--height HEIGHT]
                      [--exercise {curl,squat,pushup,press}]
                      [--model {pose_landmarker_lite.task,pose_landmarker_full.task,pose_landmarker_heavy.task}]
                      [--beep] [--debug] [--selftest N] [--shot PATH]

Count exercise reps

options:
  -h, --help            show this help message and exit
  --camera CAMERA
  --width WIDTH
  --height HEIGHT
  --exercise {curl,squat,pushup,press}
  --model {pose_landmarker_lite.task,pose_landmarker_full.task,pose_landmarker_heavy.task}
                        full is slower but tracks limbs more steadily
  --beep                sound on each rep
  --debug
  --selftest N
  --shot PATH           save one composed frame, overlay included, to PATH and
                        exit
```

</details>

## Files

| File | Role |
| --- | --- |
| `exercises.py` | Exercise definitions and rep counting |
| `rep_counter.py` | Project 5 — Exercise Rep Counter |

## License

MIT — see [LICENSE](LICENSE).
