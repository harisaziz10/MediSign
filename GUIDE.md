# MediSign — the practical guide

`README.md` explains *what* MediSign is. This file is the runbook: where everything lives, how to
get it running, how to train it from nothing, how to share it with a teammate, and how to show it
to an examiner.

Read it top to bottom once. After that, use the jump list.

1. [Where everything lives](#1-where-everything-lives)
2. [First-time setup](#2-first-time-setup)
3. [Running the app](#3-running-the-app)
4. [Training, from zero to a working model](#4-training-from-zero-to-a-working-model)
5. [Reading the results honestly](#5-reading-the-results-honestly)
6. [Tuning the live recognition](#6-tuning-the-live-recognition)
7. [Working as a team with Git](#7-working-as-a-team-with-git)
8. [Showcase: the demo](#8-showcase-the-demo)
9. [Troubleshooting](#9-troubleshooting)
10. [What to change when](#10-what-to-change-when)
11. [Submission checklist](#11-submission-checklist)

All commands assume you are **inside the project folder** (`MediSign`, or `medisign` on the
machine where it was first built) unless stated otherwise:

```powershell
cd path\to\MediSign
```

Commands are PowerShell. In **Git Bash** the only difference that matters is activating the
environment: `source .venv/Scripts/activate`.

---

## 1. Where everything lives

```
medisign/
├── config.py              shim so `import config` works from the root
├── requirements.txt       pinned Python dependencies
├── pyproject.toml         makes `pip install -e .` and pytest paths work
├── LICENSE                licence for our own code
│
├── src/medisign/          ← THE PIPELINE. Everything else imports this.
│   ├── config.py          ★ single source of truth: sign list, 30 frames, 227 features, paths,
│   │                        smoothing + segmentation thresholds. Change settings HERE, nowhere else.
│   ├── landmarks.py       MediaPipe output → one 227-value frame
│   ├── normalise.py       remove position and body size from the numbers
│   ├── segment.py         resample to 30 frames; detect when a sign starts/stops live
│   ├── augment.py         training-time augmentation (mirror, time stretch, dropout, …)
│   ├── dataset.py         metadata.csv, signer-grouped folds, the leaky random split
│   ├── models.py          BiLSTM / GRU / 1-D CNN
│   ├── baselines.py       RandomForest / SVM / MLP on a static summary vector
│   ├── train.py           the training loop
│   ├── inference.py       serving: ONNX if present, else the PyTorch checkpoint
│   ├── smoothing.py       the gate that stops the output flickering
│   └── reference.py       medoid clip per sign → the animations the app draws
│
├── scripts/               ← THE THINGS YOU RUN. One job each, all have --help.
│   ├── check_env.py                does this machine work at all?
│   ├── check_vocab.py              is our word list actually in WLASL?
│   ├── download_wlasl.py           fetch only the videos we need
│   ├── extract_wlasl_landmarks.py  video → (30, 227) clips + metadata.csv
│   ├── record_own_data.py          record idle + unseen-signer test clips (CLI)
│   ├── ingest_collected.py         fold clips collected through the app into the dataset
│   ├── train.py                    train one model, save checkpoint + label map + references
│   ├── evaluate.py                 the three numbers, confusion matrices, idle false positives
│   ├── export_onnx.py              checkpoint → medisign.onnx
│   └── benchmark_fps.py            FPS and latency on THIS machine
│
├── backend/app.py         FastAPI: /health /signs /config /reference/{sign} /recognize
│                          /feedback /collect  +  WS /ws/recognize
│
├── frontend/src/
│   ├── pages/             Learn, Practice, Quiz, Translate, Record, Progress, About
│   ├── components/        Layout, CameraStage, SkeletonPlayer, ui primitives
│   ├── hooks/             useLandmarkStream (camera + MediaPipe), useRecognizer (WebSocket),
│   │                      useTake (timed capture for Practice and Quiz)
│   └── lib/               api, landmarks, skeleton drawing, local progress store, constants
│                          ★ lib/constants.ts mirrors src/medisign/config.py — keep them in step
│
├── data/                  ← only data/models/ is committed. The rest is never pushed.
│   ├── raw/               you put WLASL_v0.3.json here                        (not committed)
│   ├── videos/            downloaded WLASL clips                              (not committed)
│   ├── landmarks/         extracted .npy clips + metadata.csv                 (not committed)
│   ├── own/               your own recordings, feedback clips, collected clips (not committed)
│   ├── models/            .pt checkpoint, label_map.json, references.json, medisign.onnx
│   │                      ← COMMITTED, so a fresh clone can run the app
│   └── reports/           download report, results.json, confusion matrices   (not committed)
│
├── tests/                 pytest: pipeline invariants + backend (no camera needed)
├── docs/DEMO.md           the demo script and backup-video checklist
├── docs/images/           screenshots used by the README
├── PROGRESS.md            decisions made, what is measured, what is still open
└── README.md              the overview
```

**The one rule:** if a number like the sign list, the clip length or a threshold appears in two
places, the copy in `src/medisign/config.py` wins. The frontend's `lib/constants.ts` is the only
deliberate duplicate, and only for the feature layout.

---

## 2. First-time setup

### 2.1 Python — use 3.11 or 3.12

MediaPipe 0.10.21 (pinned in `requirements.txt`) has no builds for Python 3.13 or newer. On 3.14,
`pip install -r requirements.txt` fails with *"Could not find a version that satisfies the
requirement mediapipe==0.10.21"*. Use **3.12** (or 3.11) for this project. You can keep a newer
Python installed for everything else, because the virtual environment only affects this folder.

See which versions Windows has:

```powershell
py -0
```

Create a clean virtual environment from 3.12:

```powershell
py -3.12 -m venv .venv
```

```powershell
.\.venv\Scripts\Activate.ps1
```

`python --version` should now say 3.12.x and the prompt should start with `(.venv)`. Then:

```powershell
pip install -r requirements.txt
```

```powershell
pip install -e .
```

The install can sit on "Installing collected packages" for several minutes (PyTorch is large). Do
not interrupt it. Keep at least 5 GB free, and pause OneDrive syncing if the project lives inside
OneDrive.

If PowerShell refuses to run the activate script, allow it for this session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Every new terminal needs the activate step again, otherwise `python` falls back to the system
Python.

> 📸 **SCREENSHOT:** `python --version` showing 3.12.x inside `(.venv)`.
> Save as `docs/images/setup_python.png`
>
>
>

### 2.2 Check the machine before you build anything on it

```powershell
python scripts/check_env.py --webcam
```

You want to see every package marked `ok`, and then live landmark shapes `(33, 3)`, `(21, 3)`,
`(21, 3)` with a `(227,)` feature vector. Press `q` to close the preview window.

If packages are missing it tells you which. If the camera fails, fix that now — nothing downstream
works without it.

> 📸 **SCREENSHOT:** output of `check_env.py --webcam`.
> Save as `docs/images/check_env.png`
>
>
>

### 2.3 Node

```powershell
cd frontend; npm install; cd ..
```

### 2.4 Run the tests

```powershell
python -m pytest -q
```

Expect all tests to pass; one test is skipped when no trained model is present. If these fail,
stop and fix it before training anything — they check the invariants everything else assumes.

---

## 3. Running the app

Two terminals, both inside the project folder.

**Terminal 1 — backend** (with `.venv` active):

```powershell
python -m uvicorn backend.app:app --reload --port 8000
```

Check it: http://127.0.0.1:8000/health should return JSON, and http://127.0.0.1:8000/docs gives you
an interactive page for every endpoint.

**Terminal 2 — frontend:**

```powershell
cd frontend; npm run dev
```

Open **http://localhost:5173**.

### What works before you have a model

| page | without a trained model |
| --- | --- |
| Learn | works — placeholder skeleton animations, marked `placeholder` |
| About / Progress | fully works |
| Record | fully works — this is how you collect training data |
| Practice / Quiz / Translate | camera and skeleton work; recognition says no model is loaded |

The header badge tells you which state you are in: **Backend offline** / **No model trained** /
**Model ready (torch** or **onnx)**.

A fresh clone already contains the trained model in `data/models/`, so the badge should say
**Model ready (onnx)** straight away.

> 📸 **SCREENSHOT:** the app with the header badge reading "Model ready (onnx)".
> Save as `docs/images/model_ready.png`
>
>
>

---

## 4. Training, from zero to a working model

Do these in order; each one checks the previous one's work. You only need this if you want to
retrain — the repository already contains a trained model.

### Step 1 — get the annotation file

Download `WLASL_v0.3.json` from the official WLASL repository (https://github.com/dxli94/WLASL)
and put it at:

```
data/raw/WLASL_v0.3.json
```

WLASL is **academic and computational use only**. Do not commit it, do not redistribute the videos.

### Step 2 — verify the word list

```powershell
python scripts/check_vocab.py --suggest 30
```

This prints, for each of our 20 candidate words, how many videos exist and how many **distinct
signers**. Words marked `THIN` or `NOT IN WLASL` must be replaced — pick from the suggestion list at
the bottom, then edit `SIGNS` and `CATEGORIES` in `src/medisign/config.py` and run it again.

Do not skip this. The vocabulary in the config is a *candidate* list; the dataset decides.

### Step 3 — download the videos

See what you are about to fetch first:

```powershell
python scripts/download_wlasl.py --dry-run
```

Then do it:

```powershell
python scripts/download_wlasl.py
```

Expect heavy losses — a lot of WLASL URLs are dead, and YouTube-hosted entries are skipped on
purpose. The script keeps going and ends with a per-sign table plus the reasons things failed.
Anything under 8 videos / 4 signers gets flagged `TOO THIN`. **Swap those words out and re-run
steps 2–3.** A word with four videos from two people cannot be learned, and pretending otherwise
is how you get a result you cannot defend.

Report lands in `data/reports/download_report.json`.

### Step 4 — extract landmarks

```powershell
python scripts/extract_wlasl_landmarks.py
```

Each video is trimmed to its `frame_start`/`frame_end`, run through MediaPipe, normalised and
resampled to exactly 30 frames. Output: `.npy` clips under `data/landmarks/` and the index at
`data/landmarks/metadata.csv`. It ends with the clips-and-signers-per-word table — that table is
your dataset, so screenshot it for the report.

Try a few first if you want to check it works:

```powershell
python scripts/extract_wlasl_landmarks.py --limit 10
```

> 📸 **SCREENSHOT:** the clips-and-signers-per-word table printed at the end.
> Save as `docs/images/dataset_table.png`
>
>
>

### Step 5 — record your own data

WLASL has **no idle class**, and its official split is **not signer-independent**. Both gaps have to
be filled by you. Two ways, same result:

**In the app** (easier, has a consent checkbox and a delete list): open the **Record** page, enter a
signer code like `S01`, tick consent, pick a label, record.

**Or the CLI:**

```powershell
python scripts/record_own_data.py --signer S01 --label idle --takes 20
```

```powershell
python scripts/record_own_data.py --signer S01 --label water --takes 5
```

```powershell
python scripts/record_own_data.py --signer S01 --list
```

What to aim for:

- **Idle: lots of it.** Hands down, talking, adjusting your hair, reaching for a pen, scratching
  your nose. The idle class is what stops the system shouting "EMERGENCY" at an empty desk.
- **More people is worth more than more clips.** Ten clips from five signers teach the model more
  than fifty from one. Each person records on their own signer code, signing each word several
  times, with some left-handed takes.
- **Vary the setup:** distance, lighting, background, speed. Close Teams/Zoom and keep the light in
  front of you.
- One person = one code, always. The code is the grouping key for the signer-independent split, so
  reusing a code across two people silently corrupts your headline number.

Then fold them into the index:

```powershell
python scripts/extract_wlasl_landmarks.py
```

### Step 6 — train

```powershell
python scripts/train.py --model cnn1d
```

To include your own webcam clips in training (this is what the demo model uses):

```powershell
python scripts/train.py --model cnn1d --own-in-train
```

With `--own-in-train` the validation set is WLASL signers only, so the number it prints says
nothing about how well the model reads *you*.

Options worth knowing:

| flag | default | why |
| --- | --- | --- |
| `--model` | `cnn1d` | also `bilstm`, `gru` |
| `--own-in-train` | off | put your own clips in training (demo model); validation stays WLASL-only |
| `--epochs` | 120 | early stopping usually fires first |
| `--hidden` | 128 | smaller if you are overfitting badly |
| `--no-augment` | off | run once with this to show what augmentation buys you |
| `--seed` | 42 | change it to check your result is not luck |
| `--device` | `cuda` if available | `--device cpu` to force CPU |

This writes `data/models/cnn1d.pt`, `label_map.json` (the class order travels *with* the model —
never infer it elsewhere) and `references.json` (the medoid animations the Learn page draws).

The accuracy it prints is a **validation** number used for early stopping. It is not a result. Do
not put it in the report.

> 📸 **SCREENSHOT:** terminal output of `train.py` (epochs, best validation accuracy).
> Save as `docs/images/train_output.png`
>
>
>

### Step 7 — evaluate (this is where results come from)

```powershell
python scripts/evaluate.py --models cnn1d bilstm gru --baselines
```

This takes a while — it retrains per fold, per model, on purpose. Faster sanity run:

```powershell
python scripts/evaluate.py --models cnn1d --folds 3 --epochs 40
```

### Step 8 — export and benchmark

```powershell
python scripts/export_onnx.py --model cnn1d
```

```powershell
python scripts/benchmark_fps.py --clips 200 --webcam
```

> ⚠️ **Always export after training.** The backend loads `medisign.onnx` first and only uses the
> `.pt` checkpoint if the ONNX file is missing. If you retrain but do not re-export, the app keeps
> running the **old** model.
>
> Always pass `--model cnn1d`. To confirm which architecture an ONNX file holds:
>
> ```powershell
> python -c "import onnx; m=onnx.load('data/models/medisign.onnx'); print(sorted({n.op_type for n in m.graph.node}))"
> ```
>
> `Conv` and `MaxPool` and no `LSTM`/`GRU` means cnn1d.

Restart the backend afterwards so it picks up the new model. The header badge should flip to
**Model ready (onnx)**.

If the export complains about `onnx` or `onnxscript`, install them — or skip it entirely. The
backend falls back to the `.pt` checkpoint automatically; it is slower but identical in behaviour.

---

## 5. Reading the results honestly

`evaluate.py` ends with this table:

```
model           random(leaky)    grouped CV   own webcam   idle FP
------------------------------------------------------------------------
cnn1d                   0.895         0.808        0.490         -
bilstm                  0.877         0.747        0.408         -
gru                     0.947         0.741        0.458         -
```

(Last full run. `-` means idle false positives were not measured.)

| column | what it means |
| --- | --- |
| **random (leaky)** | random split over clips. The same signer's other takes of the same word land in train *and* test. **Not a result.** It is there to show the size of the lie. |
| **grouped CV** | signer-grouped k-fold on WLASL. A signer is never in two folds. **This is the WLASL number.** |
| **own webcam** | trained on WLASL, tested on our own webcam clips from people who appear nowhere in training or tuning. **This is the number that matters for deployment.** |
| **idle FP** | fraction of true-idle clips that confidently fire a word. Low is good. |

Expect a large drop from column 1 to column 2, and another from 2 to 3. **That drop is your
finding.** Present it. An examiner who sees only a random-split number will assume you do not know
why it is high — and they will be right.

**Why the webcam number is low:** domain shift. The model learned mostly from WLASL web videos,
which differ from our webcam in camera, distance, framing, frame rate and signing style, and we
did not have enough signers or recordings to close the gap. All three architectures lose about
25–30 points, so the cause is the data, not the model. Chance with 21 classes is 4.8 %, so 49 % is
far above guessing.

**Which model to report:** cnn1d. It wins grouped CV by about 6 points. On webcam, GRU's 45.8 % vs
cnn1d's 49.0 % (this run) is a small difference over clips from very few people, so do not claim
one beats the other there.

**Baselines.** For the report and slides you need a baseline comparison. Run with `--baselines` and
read the classical-model numbers from `data/reports/results.json`. Random guessing (1/21 ≈ 4.8 %)
is the trivial baseline.

Also produced:

- `data/reports/results.json` — per-class precision/recall/F1 for everything
- `data/reports/confusion_grouped_<model>.png` and `confusion_own_<model>.png` — which signs get
  mixed up (needs `matplotlib`)
- `data/reports/benchmark.json` — latency and FPS, which you must quote **with the machine**

> 📸 **SCREENSHOT:** the final results table printed by `evaluate.py`.
> Save as `docs/images/results_table.png`
>
>
>

> 📸 **SCREENSHOT:** the two confusion matrices.
> Save as `docs/images/confusion_grouped.png` and `docs/images/confusion_own.png`
>
>
>

With ~14 videos per sign, do not chase the accuracy targets from the original proposal. Report what
the data supports and say why it is what it is.

---

## 6. Tuning the live recognition

The live pipeline is: landmarks → **segmentation** (decide when a sign starts and stops) →
**classifier** → **gate** (decide whether to show the word). Both the segmentation and the gate are
set in `src/medisign/config.py`.

### 6.1 The confidence gate — and why the threshold is 0.30

`SmoothingConfig` controls when a guess becomes a shown word:

| setting | meaning |
| --- | --- |
| `confidence_threshold` | the model's top guess must be at least this sure |
| `consecutive_k` | the same word must win this many times in a row |
| `cooldown_s` | quiet period after a word, so one sign is not reported twice |

`confidence_threshold` started at **0.80** and is now **0.30**.

**Why we lowered it.** The model learned mostly from WLASL videos, and we did not have enough
people or webcam recordings to make it accurate on our own camera (about 49 %). A model that is
right about half the time is rarely 80 % sure of anything, so correct guesses were being held back:
the Translate page showed *"Not sure. Best guess was X at 40 %"* even when X was right. The sign was
detected but never translated. At 0.30 those guesses are shown. With 21 classes, 30 % is about six
times better than chance.

**The trade-off.** More wrong words appear, and a still person is more likely to trigger a false
word. The idle false-positive rate has not been measured. The real fix is more training data from
more people, not a lower threshold.

How to read the amber box on the Translate page:

- Percentage **below the threshold** → the threshold is what is blocking it. Lower it, or collect
  more data.
- Percentage **above the threshold but still nothing** → the cause is `consecutive_k` or
  `cooldown_s`. If the backend calls the gate once per detected sign (not per frame), then
  `consecutive_k` must be 1.

> 📸 **SCREENSHOT:** the `SmoothingConfig` class in `src/medisign/config.py` with the current
> values. Save as `docs/images/config_threshold.png`
>
>
>

### 6.2 Segmentation — why the result sometimes arrives late

The app does not classify while you sign. It waits for the sign to end, then classifies. A sign
ends when motion stays below `motion_stop` for `stop_frames` frames in a row. If your hands never
settle (dropping them to rest, small tremors), the sign does not end until `max_frames` forces a
decision, which looks like a random delay.

`SegmentConfig` controls this:

| setting | effect |
| --- | --- |
| `motion_start` | motion needed to enter "signing" (lower → starts more easily) |
| `motion_stop` | motion below this counts as "still" (raise → ends more easily) |
| `stop_frames` | how many still frames end a sign (lower → ends sooner) |
| `max_frames` | the longest a sign can run before a decision is forced |
| `min_frames` | shorter bursts are treated as noise |

To make results arrive sooner: raise `motion_stop` a little, lower `stop_frames` and `max_frames`,
and lower `cooldown_s`. The cost is that a pause in the middle of a sign can end it early. In
practice, **finishing a sign and holding still for half a second** matters as much as any setting.
Check the frame rate with the debug overlay: at 10–15 FPS everything measured in frames takes twice
as long.

Tune on a validation recording, never on the test people (see the end of §10).

---

## 7. Working as a team with Git

### 7.1 What goes into the repository

| goes in | stays out |
| --- | --- |
| all code (`src`, `scripts`, `backend`, `frontend`, `tests`, `docs`) | `data/raw`, `data/videos` (WLASL licence) |
| `data/models/`: `cnn1d.pt`, `medisign.onnx`, `label_map.json`, `references.json` | `data/landmarks`, `data/own` (recordings of real people) |
| `requirements.txt`, `README.md`, `GUIDE.md`, `LICENSE` | `data/reports`, `.venv`, `node_modules`, `*.egg-info` |

`.gitignore` already does this. Before every commit, check what is staged:

```powershell
git add .
git status
```

You should see code and the model files, and **no** `.npy`, `.mp4` or `.csv` from `data/`. If
clips appear, do not commit — run `git rm -r --cached data`, then `git add .` again.

Commit and push:

```powershell
git commit -m "Describe what changed"
git push
```

If the push is rejected, someone else pushed first: `git pull --rebase`, then `git push`.

> 📸 **SCREENSHOT:** `git status` before a commit, showing only code and `data/models/` files.
> Save as `docs/images/git_status.png`
>
>
>

### 7.2 Getting a teammate running

```powershell
git clone https://github.com/harisaziz10/MediSign.git
cd MediSign
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
cd frontend; npm install; cd ..
```

Then start the backend and frontend as in §3. The header should say **Model ready (onnx)**. After
you retrain and push, the teammate runs `git pull` and restarts the backend.

### 7.3 Collecting data from more people

A teammate records on his own laptop using the **Record** page, with **his own signer code** (not
one already in the data), and never edits `config.py` or the sign list.

He sends back **only his recordings**, not a trained model. Two trained models cannot be merged,
and a model trained on one person only knows that person.

```powershell
Compress-Archive -Path data\own -DestinationPath ..\S04-recordings.zip -Force
```

Send the zip privately (a OneDrive link, not a public one) and only with the signer's consent.
Then, on the main machine:

1. Unzip into `data\own\`, choosing **Skip** if Windows asks about replacing files.
2. Run `python scripts/extract_wlasl_landmarks.py` (or `scripts/ingest_collected.py` for clips
   collected through the app) to rebuild `metadata.csv`.
3. Check the table it prints: the new signer code appears, and the old counts are unchanged.
4. **Test the current model on the new person first** — they are the first truly unseen signer, so
   that number is worth more than their clips as training data.
5. Retrain with them included, re-export, restart the backend, commit and push the new model.

---

## 8. Showcase: the demo

`docs/DEMO.md` has the full demo script, the likely questions with answers, and the backup-video
checklist. The short version:

**Before you start:** backend up, badge says *Model ready*, camera free (close Teams/Zoom), light in
front of you not behind, debug toggle **off**, `results.json` open in another window, backup video on
the local disk. Present on the **same webcam you recorded on** — that removes most of the domain gap
for the demo, but say clearly that it is not the unseen-user result.

**The order:**

1. **The problem** (45 s) — Deaf patient, no interpreter for hours, the first thirty seconds.
2. **Learn page** (60 s) — play a card, scrub it. Say: *these are landmark coordinates from a
   representative training clip, not the dataset's video.*
3. **Practice page** (90 s) — orange ghost over your live skeleton; one good attempt, one sloppy one
   to show the "this looked like X" message.
4. **Translate page** (2 min) — the main event. `hello`, `water`, `doctor`, pausing between each.
   Then **stand still for five seconds and let nothing happen** — that is the idle class earning its
   keep. Finish with the "wrong prediction" correction to show the feedback loop. Show one **failure**
   too: the assignment asks for at least one successful and one unsuccessful case.
5. **Under the hood** (2 min) — landmarks only, one shared preprocessing implementation,
   segment-then-classify.
6. **The numbers** (90 s) — lead with the leakage gap, then webcam vs grouped CV (domain shift), then
   the baseline, then FPS.
7. **Limits** (45 s) — isolated signs, thin data, fairness, the lowered confidence threshold,
   **not a replacement for an interpreter**. Say it out loud; if you do not, the examiner will.

**Settings worth knowing during a demo** (Display menu, top right): dark mode, large text, high
contrast, mirror toggle, speak results, debug overlay with live FPS. The accessibility options are
part of the marking criteria — show them for ten seconds.

> 📸 **SCREENSHOTS for the slides and README** (save into `docs/images/`):
> Translate — success · Translate — "Not sure" failure · Learn · Practice · Quiz · Record
>
>
>
>

---

## 9. Troubleshooting

| symptom | cause and fix |
| --- | --- |
| `Error loading ASGI app. Could not import module "main"` | Wrong module name or wrong folder. It is `backend.app:app`, run from inside the project folder. |
| `TypeError: Router.__init__() got an unexpected keyword argument 'on_startup'` | Your `fastapi` and `starlette` versions are an incompatible pair. `pip install -U fastapi`, or work inside the venv from §2.1. |
| `Could not find a version that satisfies the requirement mediapipe==0.10.21` | Python is too new (3.13/3.14). Recreate the venv with `py -3.12 -m venv .venv` (§2.1). |
| `.\.venv\Scripts\Activate.ps1: command not found` in Git Bash | Git Bash cannot run `.ps1`. Use `source .venv/Scripts/activate`. |
| `pip install` seems frozen on "Installing collected packages" | It is unpacking PyTorch. Wait up to 15 minutes; check free disk space and pause OneDrive sync. |
| Header says **Backend offline** | The backend is not running, or not on port 8000. The frontend proxies `/api` → `127.0.0.1:8000` (see `frontend/vite.config.ts`). |
| Header says **No model trained** | `data/models/` has no model. After a fresh clone run `git pull` and check the four model files exist; otherwise train (§4 step 6). |
| App still behaves like the old model after retraining | You did not re-export. Run `python scripts/export_onnx.py --model cnn1d` and restart the backend (§4 step 8). |
| Translate shows "Not sure. Best guess was X" even when X is right | Confidence is below `confidence_threshold`. Lower it or collect more data (§6.1). |
| Translate result arrives late or at random times | The sign is not being detected as finished. See §6.2: raise `motion_stop`, lower `stop_frames`/`max_frames`, or hold still after the sign. |
| Quiz shows answer buttons but no animation or word, and clicks do nothing | Fixed in `Quiz.tsx`: the question was being cleared on first render. Pull the latest version and hard-refresh (Ctrl+Shift+R). If only the animation is blank, check `/reference/water` and `data/models/references.json`. |
| "Could not load the MediaPipe models" | The browser fetches them from a CDN on first run. Needs internet once; they are cached after. |
| Camera permission refused | Allow it in the browser's site settings, then press **Try again**. Chrome only grants camera on `localhost` or HTTPS. |
| "No hands detected" badge stuck on | Move closer, get light on your hands, check nothing else is using the camera. |
| On-screen hand feels reversed | Display menu → turn **Mirror the camera** off. |
| `metadata.csv not found` | Run `scripts/extract_wlasl_landmarks.py` first. |
| `Run scripts/download_wlasl.py first` | No `download_report.json` yet — do §4 step 3. |
| ONNX export fails | `pip install onnx onnxscript onnxruntime`, or skip it; the PyTorch fallback is automatic. |
| Recognition fires words at a still person | Not enough idle data, or the threshold is low. Record more idle (§4 step 5), and raise `confidence_threshold` / `consecutive_k` in `config.py`. |
| Recognition never fires | Lower `motion_start` in `SegmentConfig`, or `confidence_threshold` in `SmoothingConfig`. |
| `git status` shows `.npy`, `.mp4` or `.csv` files from `data/` | Do not commit. `git rm -r --cached data`, check `.gitignore`, `git add .` again (§7.1). |
| Everything is slow | `benchmark_fps.py --webcam` to find out *which* part is slow: MediaPipe or the model. Turn on the debug overlay for live FPS. |

---

## 10. What to change when

| you want to… | edit |
| --- | --- |
| add/remove/rename a sign | `SIGNS` + `CATEGORIES` + `DESCRIPTIONS` in `src/medisign/config.py`, then re-download, re-extract, re-train, re-export |
| make it less trigger-happy | `SmoothingConfig` — raise `confidence_threshold` or `consecutive_k` |
| make it show more guesses | `SmoothingConfig` — lower `confidence_threshold` (it is 0.30 now; see §6.1) |
| make it more responsive | `SmoothingConfig` — lower `consecutive_k` or `cooldown_s` |
| change when a sign starts/stops | `SegmentConfig` — `motion_start`, `motion_stop`, `stop_frames`, `max_frames` |
| tune these live, without restarting | the Translate page's socket accepts a `config` message; see `useRecognizer.configure` |
| change clip length or features | `SEQ_LEN` / `N_FEATURES` in config **and** `frontend/src/lib/constants.ts`, then re-extract everything |
| change augmentation strength | `AugmentConfig` in `src/medisign/augment.py` |
| add a model architecture | add a class to `src/medisign/models.py` and register it in `MODELS` |
| restyle the app | `frontend/tailwind.config.js` (the `brand` palette) and `frontend/src/styles/index.css` (the `.card`, `.btn-*` component classes) |

**Tune thresholds on a validation recording, never on the test set.** If you tune on the people in
the "own webcam" column, that column stops being an honest number and you have nothing left to
report. Report the first result; if you improve afterwards, show it as a before-and-after.

---

## 11. Submission checklist

From the course instructions (deadline **15 December 2026**).

**GitHub repository**

- [ ] Repository is **public** (the course requires it). Check `data/` on GitHub shows only
      `models`.
- [ ] README has all required sections (problem, AI technique, data with source and licence, runnable
      code, evaluation against a baseline, analysis, team contribution).
- [ ] A fresh clone has been installed and run on a second machine.
- [ ] `requirements.txt` and `LICENSE` are included.
- [ ] No passwords or API keys in the repository.
- [ ] A `final` tag points to the submitted commit:

  ```powershell
  git tag final
  git push origin final
  ```

**Presentation** — exactly 10 slides; slide 1 has names, reg. numbers, course, instructor, date and
the GitHub and YouTube links; results include a baseline; all sources credited.

**YouTube video** — about 5 minutes, public, every member speaks, 1080p, title
`AI Project: MediSign | 552577, 571332`, GitHub link on the first line of the description, checked
in a private window.

**LMS** — slides uploaded, both links provided, everything done before the deadline.