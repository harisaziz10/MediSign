# PROGRESS

Running log so a fresh session can pick up without re-reading everything.
**Rule: no number appears in this file unless a script produced it.**

---

## Status at a glance

| phase | state |
| --- | --- |
| 1 — foundation and data | code complete; **needs WLASL_v0.3.json and a download run on your machine** |
| 2 — models and own data | code complete; **needs real clips before any result is real** |
| 3 — backend and core app | complete and tested |
| 4 — learning features, evaluation, docs | complete; benchmarks need your machine |

Everything was built in one pass rather than phase by phase, at the user's request. The phase
structure survives in the scripts and in this file.

---

## What exists

**Core pipeline** (`src/medisign/`)
- `config.py` — the only place the sign list, `SEQ_LEN=30`, `N_FEATURES=227`, paths, smoothing and
  segmentation thresholds live.
- `landmarks.py` — MediaPipe output → the 227-value frame (75 points × xyz + 2 hand flags).
- `normalise.py` — shoulder-midpoint origin, shoulder-width scale, per-hand wrist/size
  normalisation, wrist kept body-relative.
- `segment.py` — `resample()` to exactly 30 frames (used by both training and live) and
  `LiveSegmenter`, a motion-energy state machine with a fixed-window fallback.
- `augment.py` — scale, shift, rotation, jitter, time stretch, frame dropout, hand dropout,
  mirroring with left/right hand swap.
- `dataset.py` — `metadata.csv` I/O, **signer-grouped folds**, and a deliberately leaky random
  split kept only for the comparison.
- `models.py` — BiLSTM, GRU, 1-D CNN. `baselines.py` — RandomForest / SVM / MLP on a static
  summary vector.
- `train.py`, `inference.py` (ONNX with a PyTorch fallback), `smoothing.py`, `reference.py`.

**Scripts** — `check_env`, `check_vocab`, `download_wlasl`, `extract_wlasl_landmarks`,
`record_own_data`, `train`, `evaluate`, `export_onnx`, `benchmark_fps`.

**Backend** — FastAPI: `/health`, `/signs`, `/config`, `/reference/{sign}`, `/recognize`,
`/feedback`, `/collect` (POST/GET/DELETE), `WS /ws/recognize`.

**Frontend** — React + TS + Vite + Tailwind, MediaPipe Tasks Vision in the browser. Pages: Learn,
Practice, Quiz, Translate, Record, Progress, About. Dark mode, large text, high contrast, mirror,
TTS, debug FPS overlay.

---

## Decisions made (and why)

1. **PyTorch + ONNX Runtime.** PyTorch is the easiest stack for a student team to read and defend;
   ONNX Runtime gives a fast CPU server with no PyTorch dependency. The backend falls back to the
   `.pt` checkpoint when ONNX is unavailable, so a missing `onnx` package never blocks a demo.
2. **One preprocessing implementation, in Python.** The browser only extracts landmarks; every
   normalisation and resampling step runs server-side, imported from the training package. No
   JavaScript reimplementation to drift.
3. **PoseLandmarker + HandLandmarker, not Holistic.** MediaPipe Tasks Vision (JS) does not ship a
   Holistic landmarker; two task models give the same 33 + 21 + 21 layout.
4. **Medoid reference clips.** The Learn/Practice animations are the medoid training clip's
   landmarks, so we show a typical example and never redistribute WLASL video.
5. **Wrist slot reused.** After centring, a hand's point 0 is all zeros, so it carries the wrist's
   body-relative position. Keeps 227 features while preserving "hand near the chin".
6. **Segment, then classify.** The live path classifies a whole detected segment rather than every
   frame, which matches how training clips were built (trimmed, resampled to 30).
7. **`-inf` initial cooldown** in `PredictionGate` — a test caught that starting at `0.0` swallowed
   the very first result.

---

## Results obtained so far

**None on real data.** No WLASL videos have been downloaded in this environment, so there is
nothing honest to report yet. The table in `README.md` section 4 is the shape the results will
take; it is empty until you run the pipeline.

What *has* been verified here, on this machine:

- `tests/test_pipeline.py` — 30 tests pass (invariances, resampling, augmentation, segmenter,
  smoothing gate).
- `tests/test_api.py` — 12 pass, 1 skipped when no model is present; the WebSocket is driven by
  recorded landmark streams.
- A **synthetic-data smoke test** ran `train.py` → `evaluate.py` → `benchmark_fps.py` end to end to
  prove the scripts work. Those clips were random noise and were deleted; their numbers mean
  nothing and are not recorded here.
- Model inference latency on this machine, PyTorch CPU backend: ~6 ms per `(30, 227)` clip. Re-run
  `benchmark_fps.py` on the demo machine before quoting anything.

---

## Open questions / next actions

1. **Get `WLASL_v0.3.json`** into `data/raw/`, run `check_vocab.py`, and decide the final sign list.
   `sick` and `headache` replaced `fever` and `chest`; verify every word actually exists with enough
   distinct signers before committing.
2. **Run the downloader** and expect heavy losses. Swap out any word under 8 videos / 4 signers.
   YouTube-hosted entries are skipped by design — decide whether to pursue them and under what terms.
3. **Record idle and the unseen-signer test set.** Target: 3+ people who appear nowhere in training,
   20+ idle clips each covering realistic desk behaviour (talking, reaching, adjusting hair).
4. **Run the real evaluation** and write the three numbers into the README. Expect the grouped
   number to be far below the random one; that gap is a finding to present, not to hide.
5. **Tune `SegmentConfig` and `SmoothingConfig`** on a validation recording, not on the test set.
   Measure idle false positives per minute before and after.
6. **Error analysis** — fill in `notebooks/error_analysis.ipynb` once real confusion matrices exist.
7. Decide whether a per-joint DTW feedback signal on the Practice page is worth the time (stretch
   goal; currently the page reports the model's answer only).
