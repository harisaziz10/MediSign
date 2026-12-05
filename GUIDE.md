# MediSign — the practical guide

`README.md` explains *what* MediSign is. This file is the runbook: where everything lives, how to
get it running, how to train it from nothing, and how to show it to an examiner.

Read it top to bottom once. After that, use the jump list.

1. [Where everything lives](#1-where-everything-lives)
2. [First-time setup](#2-first-time-setup)
3. [Running the app](#3-running-the-app)
4. [Training, from zero to a working model](#4-training-from-zero-to-a-working-model)
5. [Reading the results honestly](#5-reading-the-results-honestly)
6. [Showcase: the demo](#6-showcase-the-demo)
7. [Troubleshooting](#7-troubleshooting)
8. [What to change when](#8-what-to-change-when)

All commands assume you are **inside the `medisign` folder** unless stated otherwise:

```powershell
cd C:\Users\aunab\OneDrive\Desktop\haris\medisign
```

---

## 1. Where everything lives

```
medisign/
├── config.py              shim so `import config` works from the root
├── requirements.txt       pinned Python dependencies
├── pyproject.toml         makes `pip install -e .` and pytest paths work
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
│   ├── hooks/             useLandmarkStream (camera + MediaPipe), useRecognizer (WebSocket)
│   └── lib/               api, landmarks, skeleton drawing, local progress store, constants
│                          ★ lib/constants.ts mirrors src/medisign/config.py — keep them in step
│
├── data/                  ← never committed. Created on first run.
│   ├── raw/               you put WLASL_v0.3.json here
│   ├── videos/            downloaded WLASL clips
│   ├── landmarks/         extracted .npy clips + metadata.csv
│   ├── own/               your own recordings, feedback clips, collected clips
│   ├── models/            .pt checkpoint, label_map.json, references.json, medisign.onnx
│   └── reports/           download report, results.json, confusion matrices, benchmark.json
│
├── tests/                 pytest: pipeline invariants + backend (no camera needed)
├── docs/DEMO.md           the demo script and backup-video checklist
├── PROGRESS.md            decisions made, what is measured, what is still open
└── README.md              the overview
```

**The one rule:** if a number like the sign list, the clip length or a threshold appears in two
places, the copy in `src/medisign/config.py` wins. The frontend's `lib/constants.ts` is the only
deliberate duplicate, and only for the feature layout.

---

## 2. First-time setup

### 2.1 Python

A clean virtual environment is strongly recommended — MediaPipe is fussy about Python and NumPy
versions, and your global install already has a broken FastAPI.

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\Activate.ps1
```

```powershell
pip install -r requirements.txt
```

```powershell
pip install -e .
```

If PowerShell refuses to run the activate script, allow it for this session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### 2.2 Check the machine before you build anything on it

```powershell
python scripts/check_env.py --webcam
```

You want to see every package marked `ok`, and then live landmark shapes `(33, 3)`, `(21, 3)`,
`(21, 3)` with a `(227,)` feature vector. Press `q` to close the preview window.

If packages are missing it tells you which. If the camera fails, fix that now — nothing downstream
works without it.

### 2.3 Node

```powershell
cd frontend; npm install; cd ..
```

### 2.4 Run the tests

```powershell
python -m pytest -q
```

Expect **42 passed, 1 skipped**. The skip is the one test that needs a trained model. If these fail,
stop and fix it before training anything — they check the invariants everything else assumes.

---

## 3. Running the app

Two terminals, both inside `medisign`.

**Terminal 1 — backend:**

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

---

## 4. Training, from zero to a working model

Five steps. Do them in order; each one checks the previous one's work.

### Step 1 — get the annotation file

Download `WLASL_v0.3.json` from the official WLASL repository and put it at:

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
- **At least 3 people** who appear nowhere in the WLASL training data, each with their own signer
  code, signing each word a few times. This is your honest test set.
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

Options worth knowing:

| flag | default | why |
| --- | --- | --- |
| `--model` | `cnn1d` | also `bilstm`, `gru` |
| `--epochs` | 120 | early stopping usually fires first |
| `--hidden` | 128 | smaller if you are overfitting badly |
| `--no-augment` | off | run once with this to show what augmentation buys you |
| `--seed` | 42 | change it to check your result is not luck |
| `--device` | `cuda` if available | `--device cpu` to force CPU |

This writes `data/models/cnn1d.pt`, `label_map.json` (the class order travels *with* the model —
never infer it elsewhere) and `references.json` (the medoid animations the Learn page draws).

The accuracy it prints is a **validation** number used for early stopping. It is not a result. Do
not put it in the report.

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
cnn1d                   0.xxx         0.xxx        0.xxx     0.xxx
```

| column | what it means |
| --- | --- |
| **random (leaky)** | random split over clips. The same signer's other takes of the same word land in train *and* test. **Not a result.** It is there to show the size of the lie. |
| **grouped CV** | signer-grouped k-fold on WLASL. A signer is never in two folds. **This is the WLASL number.** |
| **own webcam** | trained on all of WLASL, tested on people who appear nowhere in training or tuning. **This is the number that matters for deployment.** |
| **idle FP** | fraction of true-idle clips that confidently fire a word. Low is good. |

Expect a large drop from column 1 to column 2, and another from 2 to 3. **That drop is your
finding.** Present it. An examiner who sees only a random-split number will assume you do not know
why it is high — and they will be right.

Also produced:

- `data/reports/results.json` — per-class precision/recall/F1 for everything
- `data/reports/confusion_grouped_<model>.png` — which signs get mixed up (needs `matplotlib`)
- `data/reports/benchmark.json` — latency and FPS, which you must quote **with the machine**

With ~14 videos per sign, do not chase the accuracy targets from the original proposal. Report what
the data supports and say why it is what it is.

---

## 6. Showcase: the demo

`docs/DEMO.md` has the full nine-minute script, the likely questions with answers, and the
backup-video checklist. The short version:

**Before you start:** backend up, badge says *Model ready*, camera free (close Teams/Zoom), light in
front of you not behind, debug toggle **off**, `results.json` open in another window, backup video on
the local disk.

**The order:**

1. **The problem** (45 s) — Deaf patient, no interpreter for hours, the first thirty seconds.
2. **Learn page** (60 s) — play a card, scrub it. Say: *these are landmark coordinates from a
   representative training clip, not the dataset's video.*
3. **Practice page** (90 s) — orange ghost over your live skeleton; one good attempt, one sloppy one
   to show the "this looked like X" message.
4. **Translate page** (2 min) — the main event. `hello`, `water`, `doctor`, pausing between each.
   Then **stand still for five seconds and let nothing happen** — that is the idle class earning its
   keep. Finish with the "wrong prediction" correction to show the feedback loop.
5. **Under the hood** (2 min) — landmarks only, one shared preprocessing implementation,
   segment-then-classify.
6. **The numbers** (90 s) — lead with the leakage gap, then idle false positives, then FPS.
7. **Limits** (45 s) — isolated signs, thin data, fairness, **not a replacement for an interpreter**.
   Say it out loud; if you do not, the examiner will.

**Settings worth knowing during a demo** (Display menu, top right): dark mode, large text, high
contrast, mirror toggle, speak results, debug overlay with live FPS. The accessibility options are
part of the marking criteria — show them for ten seconds.

---

## 7. Troubleshooting

| symptom | cause and fix |
| --- | --- |
| `Error loading ASGI app. Could not import module "main"` | Wrong module name or wrong folder. It is `backend.app:app`, run from inside `medisign`. |
| `TypeError: Router.__init__() got an unexpected keyword argument 'on_startup'` | Your `fastapi` and `starlette` versions are an incompatible pair. `pip install -U fastapi`, or work inside the venv from §2.1. |
| Header says **Backend offline** | The backend is not running, or not on port 8000. The frontend proxies `/api` → `127.0.0.1:8000` (see `frontend/vite.config.ts`). |
| Header says **No model trained** | Expected until §4 step 6. Everything except recognition still works. |
| "Could not load the MediaPipe models" | The browser fetches them from a CDN on first run. Needs internet once; they are cached after. |
| Camera permission refused | Allow it in the browser's site settings, then press **Try again**. Chrome only grants camera on `localhost` or HTTPS. |
| "No hands detected" badge stuck on | Move closer, get light on your hands, check nothing else is using the camera. |
| On-screen hand feels reversed | Display menu → turn **Mirror the camera** off. |
| `metadata.csv not found` | Run `scripts/extract_wlasl_landmarks.py` first. |
| `Run scripts/download_wlasl.py first` | No `download_report.json` yet — do §4 step 3. |
| ONNX export fails | `pip install onnx onnxscript onnxruntime`, or skip it; the PyTorch fallback is automatic. |
| Recognition fires words at a still person | Not enough idle data. Record more (§4 step 5), and raise `confidence_threshold` / `consecutive_k` in `config.py`. |
| Recognition never fires | Lower `motion_start` in `SegmentConfig`, or `confidence_threshold` in `SmoothingConfig`. |
| Everything is slow | `benchmark_fps.py --webcam` to find out *which* part is slow: MediaPipe or the model. Turn on the debug overlay for live FPS. |

---

## 8. What to change when

| you want to… | edit |
| --- | --- |
| add/remove/rename a sign | `SIGNS` + `CATEGORIES` + `DESCRIPTIONS` in `src/medisign/config.py`, then re-download, re-extract, re-train |
| make it less trigger-happy | `SmoothingConfig` — raise `confidence_threshold` or `consecutive_k` |
| make it more responsive | `SmoothingConfig` — lower `consecutive_k` or `cooldown_s` |
| change when a sign starts/stops | `SegmentConfig` — `motion_start`, `motion_stop`, `stop_frames` |
| tune these live, without restarting | the Translate page's socket accepts a `config` message; see `useRecognizer.configure` |
| change clip length or features | `SEQ_LEN` / `N_FEATURES` in config **and** `frontend/src/lib/constants.ts`, then re-extract everything |
| change augmentation strength | `AugmentConfig` in `src/medisign/augment.py` |
| add a model architecture | add a class to `src/medisign/models.py` and register it in `MODELS` |
| restyle the app | `frontend/tailwind.config.js` (the `brand` palette) and `frontend/src/styles/index.css` (the `.card`, `.btn-*` component classes) |

**Tune thresholds on a validation recording, never on the test set.** If you tune on the people in
column 3, column 3 stops being an honest number and you have nothing left to report.
