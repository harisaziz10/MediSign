# MediSign

Real-time **American Sign Language word recognition** for hospital front desks and pharmacy
counters, plus an **interactive learning app** so hearing staff can learn and practise the same
signs.

| | |
| --- | --- |
| **Course** | Artificial Intelligence (3rd semester) |
| **Instructor** | Dr. Sohail Iqbal |
| **Team** | Muhammad Haris Aziz (552577), Muhammad Abdullah Wasim (571332) |
| **Repository** | https://github.com/harisaziz10/MediSign |
| **Demo video** | *(YouTube link — add after upload)* |
| **Submission date** | 15 December 2026 |

- Input: an ordinary webcam. No gloves, no depth camera.
- Features: MediaPipe landmarks only — 33 pose points + 21 points per hand = **75 points, no face**.
- Task: isolated signs, one word at a time. 20 hospital signs plus an **idle** class (21 classes).
- Output: on-screen text, optional text-to-speech.
- **Video never leaves the browser.** Only landmark coordinates reach the server.

> MediSign is a communication aid for the first thirty seconds at a desk. It is **not** a
> replacement for a qualified interpreter, and it does not understand ASL grammar,
> fingerspelling or continuous sentences.

---

## Contents

1. [Problem](#1-problem)
2. [AI technique](#2-ai-technique)
3. [Data and environment](#3-data-and-environment)
4. [Setup and running](#4-setup-and-running)
5. [Build the dataset and train](#5-build-the-dataset-and-train)
6. [Evaluation](#6-evaluation)
7. [Analysis](#7-analysis)
8. [Architecture](#8-architecture)
9. [The app](#9-the-app)
10. [Changes made during testing](#10-changes-made-during-testing)
11. [Known problems and honest limits](#11-known-problems-and-honest-limits)
12. [Team contribution](#12-team-contribution)
13. [Ethics, privacy and academic integrity](#13-ethics-privacy-and-academic-integrity)
14. [Licences and credits](#14-licences-and-credits)

---

## 1. Problem

A Deaf patient arrives at a hospital front desk or pharmacy counter and no interpreter is
available, sometimes for hours. The first thirty seconds decide a lot: *who is here, what do they
need, are they in pain, is it an emergency?*

**Who it is for:** Deaf and hard-of-hearing patients, and the hearing reception and pharmacy staff
who have to communicate with them.

**What MediSign does:** recognises a small hospital vocabulary signed into an ordinary webcam and
shows the word in large text, and teaches the same signs to hearing staff through Learn, Practice
and Quiz pages.


> **[SCREENSHOT — Translate page overview]**
><img width="1878" height="912" alt="Screenshot 2026-12-14 235351" src="https://github.com/user-attachments/assets/5ca3e9df-5a9d-4d9e-974c-982ba2ddc03a" />
>
>
>

## 2. AI technique

**Supervised classification with a neural network.** Each sign is turned into a fixed-size
sequence of body and hand landmarks, and a **1-D convolutional network (cnn1d)** classifies the
sequence into one of 21 classes (20 signs + idle).

Why this choice:

- Landmarks are tiny (227 numbers per frame) compared with video, so a small network trains in
  minutes on a laptop CPU and runs live.
- A 1-D CNN over time captures the motion pattern of a sign. We also trained a **BiLSTM** and a
  **GRU** for comparison; the CNN gave the best signer-independent result.
- Using landmarks instead of pixels removes background, clothing and lighting, and keeps video
  on the user's device (privacy).

Pipeline around the model: normalisation (remove position and body size), motion-based
segmentation (detect when a sign starts and stops), then the classifier, then a **confidence gate**
that stops the output flickering.

Classical baselines (RandomForest, SVM, MLP on a static summary vector) are in
`src/medisign/baselines.py` and run with `evaluate.py --baselines`.

## 3. Data and environment

| item | detail |
| --- | --- |
| **Main dataset** | **WLASL** (Word-Level American Sign Language), Li et al., WACV 2020. Source: https://github.com/dxli94/WLASL |
| **WLASL licence** | Academic and computational use only. Videos are **not** redistributed in this repository. |
| **Our own data** | Webcam recordings by the team: the signs plus a large **idle** class. Landmarks only, anonymous signer codes, consent recorded. |
| **Size (last full evaluation)** | 854 clips, 21 classes, 68 signers. 570 clips are our own recordings; the remaining ~284 come from WLASL. |
| **Clip shape** | `(30, 227)`: 30 frames, 227 features per frame |
| **Features** | 33 pose + 21 left-hand + 21 right-hand points, x y z each (225), plus 2 flags for hand present |
| **Preprocessing** | pose centred on the shoulder midpoint and scaled by shoulder width; each hand centred on its wrist and scaled by hand size; resampled to 30 frames |
| **Splits** | **signer-grouped**: a signer never appears in both train and test. WLASL's official split is *not* signer-independent, so it is ignored for reported results. |

The vocabulary (20 signs): hello, please, thank you, sorry, appointment, wait, pain, cough,
stomach, sick, headache, water, help, doctor, medicine, emergency, yes, no, understand, repeat.

`data/` is never committed (see §13). Only the trained model files in `data/models/` are in the
repository, so the app runs straight after cloning.

> **[SCREENSHOT — dataset table from `extract_wlasl_landmarks.py`]**
><img width="923" height="543" alt="Screenshot 2026-12-14 231136" src="https://github.com/user-attachments/assets/f25986bf-b645-41bf-8c2a-6f0249719cca" />

>
>
>

## 4. Setup and running

**Requirements:** Python **3.11 or 3.12** (MediaPipe 0.10.21 does not install on 3.13 or newer),
Node.js, and a webcam. Use a clean virtual environment.

```powershell
git clone https://github.com/harisaziz10/MediSign.git
cd MediSign
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
cd frontend; npm install; cd ..
```

(In Git Bash, activate with `source .venv/Scripts/activate` instead.)

Check the machine — versions, camera, and the live landmark shapes:

```powershell
python scripts/check_env.py --webcam
```

You should see `(33, 3)`, `(21, 3)`, `(21, 3)` and a `(227,)` feature vector.

**Run it** (two terminals, both inside the project folder):

```powershell
python -m uvicorn backend.app:app --reload --port 8000
```

```powershell
cd frontend; npm run dev
```

Open http://localhost:5173. The header badge should say **Model ready (onnx)**. The app proxies
`/api` to the backend, so there is one origin and no CORS trouble.

The trained model (`data/models/`) is included, so you do **not** need the dataset to run the app.
Without a model the app still runs: the Learn page shows placeholder animations and the header says
**No model trained**.

## 5. Build the dataset and train

Only needed to retrain. WLASL is licensed for **academic and computational use only**. Download
`WLASL_v0.3.json` yourself from the official repository and put it in `data/raw/`.

```powershell
python scripts/check_vocab.py --suggest 30
python scripts/download_wlasl.py --dry-run
python scripts/download_wlasl.py
python scripts/extract_wlasl_landmarks.py
```

Many WLASL URLs are dead. The downloader skips them and prints a per-sign table, flagging words
that are too thin to train honestly.

Record the idle class and extra signers yourself — WLASL has neither:

```powershell
python scripts/record_own_data.py --signer S01 --label idle --takes 20
```

or use the **Record** page in the app (consent checkbox, delete list). **One person = one signer
code, always** — the code is the grouping key for the signer-independent split.

Train, evaluate and export:

```powershell
python scripts/train.py --model cnn1d
python scripts/evaluate.py --models cnn1d bilstm gru --baselines
python scripts/export_onnx.py --model cnn1d
python scripts/benchmark_fps.py --clips 200 --webcam
```

> **Always re-export after retraining.** The backend loads `medisign.onnx` first and only falls
> back to the `.pt` checkpoint if the ONNX file is missing. Skipping the export means the app keeps
> running the old model.


> **[SCREENSHOT — `train.py` terminal output]**
><img width="940" height="726" alt="Screenshot 2026-12-14 133147" src="https://github.com/user-attachments/assets/4f7c9156-21a6-401c-a91e-10809f158ff0" />

>
>
>

## 6. Evaluation

`evaluate.py` reports three numbers per model, and the gap between them is the point.

| column | what it is | why it is there |
| --- | --- | --- |
| random (leaky) | random clip split | shows how much a random split flatters you |
| grouped CV | signer-grouped 5-fold on WLASL | the honest research number |
| own webcam | trained on WLASL, tested on 570 of our own webcam clips from people not in training | the honest end-to-end number |

**Results from the last full run** (`data/reports/results.json`):

| model | random (leaky) | **grouped CV** | **own webcam** |
| --- | --- | --- | --- |
| **cnn1d** | 0.895 | **0.808** (± 0.068 across folds) | **0.490** |
| bilstm | 0.877 | 0.747 | 0.408 |
| gru | 0.947 | 0.741 | 0.458 |
| *Baseline: random guessing (1 of 21 classes)* | 0.048 | 0.048 | 0.048 |
| *Baseline: classical models (RandomForest / SVM / MLP on a static summary vector)* | | | |

The last row is filled in from `python scripts/evaluate.py --baselines`; the numbers are in
`data/reports/results.json`. *(Fill in before submission.)*

Per-fold grouped CV for cnn1d: 0.679, 0.844, 0.806, 0.866, 0.846.

The **idle false-positive rate** (how often a still person makes the system fire a word) was
**not measured** in this run and is listed as a limitation.


> **[SCREENSHOT — results table from `evaluate.py`]**
><img width="967" height="327" alt="Screenshot 2026-12-14 141622" src="https://github.com/user-attachments/assets/059b8293-b734-421d-87df-99a21c700c6a" />

>
>
>



## 7. Analysis

**What worked**

- The pipeline is complete and runs live: webcam → landmarks → recognition → text, with a
  learning app around it.
- On signers it had not seen in WLASL, cnn1d reaches **80.8 %** over 21 classes (chance is 4.8 %).
- Signer-grouped evaluation exposed the leakage in a random split (89.5 % to 80.8 %).
- Normalisation, mirror augmentation and the confidence gate made live behaviour much steadier.

**What failed, and why**

- **Webcam accuracy is only 49.0 %.** The model learned mostly from WLASL web videos, which differ
  from our webcam in camera, distance, framing, frame rate and signing style (**domain shift**).
  All three models lose 25–30 points from grouped CV to webcam, so the cause is the data, not the
  model type.
- **Very few signers.** There are ~14 usable WLASL videos per sign from a handful of signers, plus
  a few team members. A model learns the signers it sees; with this few, it does not yet
  generalise to strangers.
- **Left-handed signing** was the weakest area; we added mirror augmentation, but a natural
  left-handed test set was not collected.
- **Confidence is low on our webcam.** The model rarely exceeded the original 0.80 confidence
  threshold, so correct guesses were shown as "Not sure". See §10.
- **Segmentation is motion-based**, so a hand that never settles delays the result.

**Possible improvements**

1. More signers and more webcam data across devices, lighting and rooms (the single biggest gain).
2. A proper idle false-positive measurement, and more idle data.
3. A natural left-handed test set.
4. Calibrating the model's confidence instead of hand-setting a threshold.
5. Signs that WLASL covers badly can be replaced using `check_vocab.py`.

## 8. Architecture

```
browser (React + MediaPipe Tasks Vision)
  camera ──► 33 pose + 21 + 21 hand landmarks ──► 227 floats per frame
                                                      │  landmarks only, never pixels
                                                      ▼
FastAPI  ── normalise.py ──► segment.py ──► model (ONNX / PyTorch) ──► smoothing.py
   /health  /signs  /reference/{sign}  /recognize  /feedback  /collect  WS /ws/recognize
                                                      │
                                                      ▼
                                       {sign, confidence, state: idle|signing|result}
```

The same `normalise.py` and `segment.py` run at training time and at serving time. That is
deliberate: a second implementation in JavaScript is the classic way to get a model that scores
well offline and fails live.

```
src/medisign/     config.py (single source of truth) · landmarks · normalise · segment
                  augment · dataset · models · baselines · train · inference · smoothing · reference
scripts/          check_env · check_vocab · download_wlasl · extract_wlasl_landmarks
                  record_own_data · ingest_collected · train · evaluate · export_onnx · benchmark_fps
backend/app.py    FastAPI service
frontend/src/     pages (Learn, Practice, Quiz, Translate, Record, Progress, About)
                  components · hooks · lib (api, landmarks, skeleton, store)
tests/            pipeline + API tests
docs/             DEMO.md, images
data/models/      trained model files (the only part of data/ in the repository)
```

### Feature layout (227 values per frame)

| range | content |
| --- | --- |
| `0 : 99` | 33 pose points, x y z |
| `99 : 162` | 21 left-hand points, x y z |
| `162 : 225` | 21 right-hand points, x y z |
| `225` | left hand detected (0/1) |
| `226` | right hand detected (0/1) |

A clip is `(30, 227)`.

## 9. The app

| page | what it does |
| --- | --- |
| **Learn** | the vocabulary by category, each card playing a skeleton of a real reference clip, with a "mark as learned" button |
| **Practice** | an orange ghost skeleton of the target over your own live skeleton; record an attempt and get the model's answer |
| **Quiz** | watch-and-choose, or see-a-word-and-sign-it; streaks, score and a review of mistakes |
| **Translate** | front-desk mode: large text, running history, confidence bar, idle indicator, TTS, and a "wrong prediction" button that saves a corrected clip |
| **Record** | guided data collection with countdown, signer code, consent checkbox and a delete list |
| **Progress** | learned signs, quiz and practice accuracy per sign, stored locally |
| **About** | privacy, limits, WLASL licence, credits |

Accessibility: dark mode, large text, high contrast, mirror toggle, speech, keyboard-reachable
controls with visible focus rings, `prefers-reduced-motion` respected, and a debug toggle that shows
live FPS.


> **[SCREENSHOT — Translate page, a successful recognition]**
><img width="1878" height="912" alt="Screenshot 2026-12-14 235351" src="https://github.com/user-attachments/assets/4db204b8-a06b-4fef-93bf-31a851c13f35" />

>
>
>
>
> **[SCREENSHOT — Translate page, an unsuccessful / "Not sure" case]**
><img width="1913" height="905" alt="Screenshot 2026-12-14 235113" src="https://github.com/user-attachments/assets/35123c1f-c90d-4d89-a993-8963d8e38d3d" />

>
>
>
>
> **[SCREENSHOT — Learn page]**
><img width="1743" height="902" alt="Screenshot 2026-12-14 235613" src="https://github.com/user-attachments/assets/02d1b0be-c967-4a11-8c6e-76f71b49ad49" />

>
>
>
>
> **[SCREENSHOT — Quiz page]**
><img width="1695" height="912" alt="Screenshot 2026-12-14 235724" src="https://github.com/user-attachments/assets/e0e0d9cd-c744-4643-9c36-80548769b1ef" />

>
>
>

## 10. Changes made during testing

These are the main changes after the first working version, and why.

### Confidence threshold lowered from 0.80 to 0.30

`SmoothingConfig.confidence_threshold` in `src/medisign/config.py` decides how sure the model must
be before a word is shown. It started at **0.80** and is now **0.30**.

**Why.** The model learned mostly from WLASL videos, and we did not have enough signers or webcam
recordings (only a few people) to make it accurate on our own camera — webcam accuracy is only
about 49 %. A model that is right about half the time is rarely 80 % sure of anything, so almost
every correct guess was held back as "Not sure. Best guess was X". The sign was being detected
correctly but never translated. Lowering the threshold lets those guesses through. With 21
classes, 30 % is still about six times better than chance (4.8 %).

**The trade-off.** More wrong words will be shown, and a still person is more likely to trigger a
false word. The idle false-positive rate was not measured, so this is a documented limitation. The
real fix is more training data from more people, not a lower threshold.


> **[SCREENSHOT — `SmoothingConfig` in `src/medisign/config.py`]**
><img width="905" height="191" alt="Screenshot 2026-12-14 234904" src="https://github.com/user-attachments/assets/17b2015e-4f61-42a4-9a00-0cd0209055c7" />

>
>
>

### Quiz page fix

The Quiz page showed answer buttons but no animation or word, and clicks did nothing. A reset
effect (`useEffect` on `mode`) also ran on the first render and cleared the question that another
effect had just picked. The reset now runs only when a mode button is clicked
(`frontend/src/pages/Quiz.tsx`).

### Other changes

- ONNX is re-exported after every retrain, because the backend prefers `medisign.onnx`.
- `scripts/ingest_collected.py` folds clips collected through the app into the dataset.
- The trained model files are committed (`data/models/`); all recordings stay out of Git.
- Setup is documented for Python 3.12, and for Git Bash as well as PowerShell.

## 11. Known problems and honest limits

- **Data is thin.** Roughly a dozen usable videos per sign after dead links, from few signers.
  The drop from the random split to the signer-grouped number to the webcam number is the finding,
  not a failure.
- **Webcam accuracy is about 49 %.** Not suitable for real clinical use. This is a university
  prototype.
- **WLASL's official split is not signer-independent**, so we build our own grouped splits and
  ignore `split_hint` for reported results.
- **Fairness.** Accuracy will be better for people who sign like the training signers.
- **Low confidence threshold (0.30)** trades more wrong words for fewer missed ones. Idle false
  positives are not measured.
- **Segmentation is motion-based**, so very slow signs or a fidgety idle pose can mis-trigger. The
  thresholds in `SegmentConfig` are the first thing to tune on a validation recording.
- **ONNX export needs `onnx` + `onnxscript`.** Without them the backend falls back to the PyTorch
  checkpoint automatically — slower, but correct.
- **Python 3.13 and newer are not supported** by the pinned MediaPipe. Use 3.11 or 3.12.

## 12. Team contribution

Both members understand and can explain the whole project.

The work is split evenly: each member owns one part of the machine-learning pipeline, one part of
the application, and one part of the deliverables.

| | **Muhammad Haris Aziz** (552577) | **Muhammad Abdullah Wasim** (571332) |
| --- | --- | --- |
| **ML task 1 (hard)** | Data pipeline: WLASL download, landmark extraction, normalisation, augmentation | Evaluation protocol: signer-grouped cross-validation, leakage analysis, classical baselines, confusion matrices |
| **ML task 2 (hard)** | cnn1d model: architecture, training, hyper-parameters, ONNX export | BiLSTM and GRU models, and live recognition tuning: segmentation and the confidence gate |
| **Application (hard)** | FastAPI backend: endpoints, WebSocket recognition, inference service | React front end: Learn, Practice, Quiz, Translate, Record, Progress |
| **Data and testing (lighter)** | Recording our own webcam data (signs and idle class), unit and API tests | Recording our own webcam data (more signers), setup testing on a second machine, live demo testing |
| **Deliverables** | GitHub repository, README and GUIDE, slides 1-5 | Demo recording, slides 6-10 |
| **Video** | Introduction, approach and results | Live demo, analysis and conclusion |

Both members understand and can explain the whole project. Shared by both: choosing the vocabulary,
recording data, reviewing results and presenting.

## 13. Ethics, privacy and academic integrity

- Landmarks only. No video, image or audio is stored, ever. No face landmarks are used.
- Every stored clip needs an explicit consent tick, carries an anonymous signer code rather than a
  name, and can be deleted by the person who recorded it.
- **No dataset or recording is committed.** `.gitignore` excludes `data/raw`, `data/videos`,
  `data/landmarks`, `data/own` and `data/reports`. Only the trained model files in `data/models/`
  are included, so the repository contains no WLASL videos.
- WLASL: academic and computational use only, no redistribution of its videos. The reference
  animations we serve are extracted landmark coordinates, not video.
- **Sources.** WLASL (dataset and paper), MediaPipe, PyTorch, ONNX Runtime, FastAPI, React and
  Tailwind CSS are existing libraries or datasets and are credited below. Other GitHub
  sign-language projects were read as design references only; no unlicensed code was copied. The
  pipeline, evaluation protocol, app and tuning in this repository are our own work.

## 14. Licences and credits

- **WLASL:** Dongxu Li, Cristian Rodriguez, Xin Yu, Hongdong Li. *Word-level Deep Sign Language
  Recognition from Video: A New Large-scale Dataset and Methods Comparison.* WACV 2020.
  https://github.com/dxli94/WLASL — academic and computational use only.
- **MediaPipe** (Google) — Apache-2.0.
- **PyTorch**, **ONNX Runtime**, **scikit-learn**, **FastAPI**, **React**, **Tailwind CSS**.
- Project code: see `LICENSE`. The WLASL data and any model trained on it stay under WLASL's own
  terms.

See `docs/DEMO.md` for the demo script and the backup-video checklist, `GUIDE.md` for the
step-by-step runbook, and `PROGRESS.md` for what is done and what is still open.
