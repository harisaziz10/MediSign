# MediSign

Real-time **American Sign Language word recognition** for hospital front desks and pharmacy
counters, plus an **interactive learning app** so hearing staff can learn and practise the same
signs.

- Input: an ordinary webcam. No gloves, no depth camera.
- Features: MediaPipe landmarks only — 33 pose points + 21 points per hand = **75 points, no face**.
- Task: isolated signs, one word at a time. ~20 hospital signs plus an **idle** class.
- Output: on-screen text, optional text-to-speech.
- **Video never leaves the browser.** Only landmark coordinates reach the server.

> MediSign is a communication aid for the first thirty seconds at a desk. It is **not** a
> replacement for a qualified interpreter, and it does not understand ASL grammar,
> fingerspelling or continuous sentences.

---

## 1. One-command setup

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -r requirements.txt; pip install -e .
```

```powershell
cd frontend; npm install; cd ..
```

Check the machine before anything else — versions, camera, and the live landmark shapes:

```powershell
python scripts/check_env.py --webcam
```

You should see `(33, 3)`, `(21, 3)`, `(21, 3)` and a `(227,)` feature vector.

## 2. Run it

Two terminals.

```powershell
uvicorn backend.app:app --reload --port 8000
```

```powershell
cd frontend; npm run dev
```

Open http://localhost:5173. The app proxies `/api` to the backend, so one origin, no CORS pain.

With no trained model the app still runs: the Learn page shows clearly-marked placeholder
animations and the header says **No model trained**.

## 3. Build the dataset

WLASL is licensed for **academic and computational use only**. Download
`WLASL_v0.3.json` yourself from the official WLASL repository and put it in `data/raw/`.
Videos are never committed and never redistributed.

```powershell
python scripts/check_vocab.py --suggest 30
```

```powershell
python scripts/download_wlasl.py --dry-run
```

```powershell
python scripts/download_wlasl.py
```

```powershell
python scripts/extract_wlasl_landmarks.py
```

Many WLASL URLs are dead. The downloader skips them, keeps going, and prints a per-sign table of
what survived, flagging any word that is too thin to train honestly. **Swap those words out** —
edit `SIGNS` in `src/medisign/config.py` and re-run. Extraction writes `(30, 227)` clips plus
`data/landmarks/metadata.csv`.

Record the idle class and an unseen-signer test set yourself — WLASL has neither:

```powershell
python scripts/record_own_data.py --signer S01 --label idle --takes 20
```

or use the **Record** page in the app, which does the same thing with a consent checkbox and a
delete list.

## 4. Train and evaluate

```powershell
python scripts/train.py --model cnn1d
```

```powershell
python scripts/evaluate.py --models cnn1d bilstm gru --baselines
```

```powershell
python scripts/export_onnx.py --model cnn1d
```

```powershell
python scripts/benchmark_fps.py --clips 200 --webcam
```

`evaluate.py` prints **three numbers**, and the gap between the first two is the point:

| column | what it is | why it is there |
| --- | --- | --- |
| random (leaky) | random clip split | shows how much a random split flatters you |
| grouped CV | signer-grouped k-fold on WLASL | **this is the real number** |
| own webcam | people never used in training or tuning | the honest end-to-end number |

It also reports per-class precision/recall/F1, confusion matrices and the **idle false-positive
rate** — how often a still person makes the system shout a word.

## 5. Tests

```powershell
python -m pytest -q
```

`tests/test_pipeline.py` covers shape, translation invariance, scale invariance, missing hands,
resampling, augmentation and the smoothing gate. `tests/test_api.py` drives the backend —
including the WebSocket — from recorded landmark streams, so no camera is needed in CI.

## 6. Architecture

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
                  record_own_data · train · evaluate · export_onnx · benchmark_fps
backend/app.py    FastAPI service
frontend/src/     pages (Learn, Practice, Quiz, Translate, Record, Progress, About)
                  components · hooks · lib (api, landmarks, skeleton, store)
tests/            pipeline + API tests
notebooks/        error_analysis.ipynb
docs/             the master prompt, DEMO.md
```

### Feature layout (227 values per frame)

| range | content |
| --- | --- |
| `0 : 99` | 33 pose points, x y z |
| `99 : 162` | 21 left-hand points, x y z |
| `162 : 225` | 21 right-hand points, x y z |
| `225` | left hand detected (0/1) |
| `226` | right hand detected (0/1) |

A clip is `(30, 227)`. Pose is centred on the shoulder midpoint and scaled by shoulder width; each
hand is centred on its wrist and scaled by hand size, with the wrist's body-relative position kept
in slot 0 so "hand near the chin" survives normalisation.

## 7. The app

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

## 8. Known problems and honest limits

- **Data is thin.** Roughly a dozen usable videos per sign after dead links, from few signers.
  Expect a large drop from the random split to the signer-grouped number. That drop is the finding,
  not a failure.
- **WLASL's official split is not signer-independent**, so we build our own grouped splits and
  ignore `split_hint` for reported results.
- **Fairness.** Accuracy will be better for people who sign like the training signers. Say so.
- **Segmentation is motion-based**, so very slow signs or a fidgety idle pose can mis-trigger. The
  thresholds in `SegmentConfig` are the first thing to tune on a validation recording.
- **ONNX export needs `onnx` + `onnxscript`.** Without them the backend falls back to the PyTorch
  checkpoint automatically — slower, but correct.
- The pinned versions in `requirements.txt` are the tested set. MediaPipe in particular is picky
  about Python and NumPy versions; if `pip install` fights you, create a clean 3.11 virtualenv.

## 9. Ethics and privacy

- Landmarks only. No video, image or audio is stored, ever. No face landmarks are used.
- Every stored clip needs an explicit consent tick, carries an anonymous signer code rather than a
  name, and can be deleted by the person who recorded it.
- WLASL: academic and computational use only, no redistribution of its videos. The reference
  animations we serve are extracted landmark coordinates, not video.
- Other GitHub sign-language projects were used as design references only; no unlicensed code was
  copied.

## 10. Licences and credits

WLASL (academic/computational use only) · MediaPipe (Apache-2.0) · PyTorch · ONNX Runtime ·
FastAPI · React · Tailwind CSS. Project code is for university coursework.

See `docs/DEMO.md` for the demo script and the backup-video checklist, and `PROGRESS.md` for what
is done, what is measured and what is still open.
