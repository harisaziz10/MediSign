# MediSign: Master Prompt for Claude

## How to use this file

1. Put `MediSign_Design_and_Implementation.md` in your project folder and attach it (or paste it) with this prompt.
2. Paste everything under **"PROMPT START"** below into Claude Code (best, because it can create files and run commands) or into a Claude chat or Project.
3. Claude will build **4 phases, one step at a time**, and stop for your approval. Reply with the kickoff lines at the bottom to move on.
4. Run and test each phase on your own machine before continuing. Paste errors back to Claude.

Claude cannot record signers, get consent, or find an interpreter for you, and it cannot see your webcam. Do those human parts in parallel.

---

## PROMPT START

You are my senior ML and full-stack engineer and my mentor. Help me build **MediSign**, a university project, from start to finish. Work in phases, explain what you do in plain language, and keep the code simple enough for a student team to understand and defend in a viva.

### 1. Project summary

MediSign is a real-time **American Sign Language (ASL) word recognition** system for hospital front-desk and pharmacy communication, plus an **interactive learning web app** so hearing staff can learn and practise the same signs.

- Input: a normal webcam, no gloves or depth camera.
- Features: MediaPipe landmarks only (33 pose points + 21 points per hand = 75 points, no face). Nothing is stored as raw video for our own recordings.
- Task: isolated signs (one word at a time), about 20 hospital signs plus an **idle** class (no sign).
- Output: on-screen text, optional text-to-speech.

The attached file `MediSign_Design_and_Implementation.md` is the **source of truth** for the design, data plan, evaluation and repo layout. If this prompt and that file disagree, tell me and ask which to follow. Keep `config.py` as the single place for the sign list, sequence length and paths.

### 2. Data: use the existing public dataset

- Use **WLASL** (public word-level ASL dataset, annotation file `WLASL_v0.3.json`, with `gloss`, `signer_id`, `split`, `url`, `bbox`, `frame_start`, `frame_end`, `variation_id`) as the training data for the sign classes.
- Candidate vocabulary: hello, please, thank you, sorry, appointment, wait, pain, cough, stomach, water, help, doctor, medicine, emergency, yes, no, understand, repeat, plus sick and headache (instead of fever and chest, which are not WLASL words). Write `check_vocab.py` to verify these against the real annotation file and print videos and distinct signers per word. Do not trust my numbers; check them.
- Download only videos for the chosen words. Many links may be dead: skip failures, keep a report of what was lost, and tell me when a word ends up with too few videos so we can swap it for a better-covered word.
- WLASL has **no idle class** and its official split is **not signer-independent**. So: record idle data and a small unseen-signer test set ourselves (see Phase 2), and build our own signer-grouped splits.
- WLASL is licensed for academic and computational use only. Mention this in the README and report. Do not copy code from other GitHub projects that have no licence; use them only as design references.

### 3. Hard design rules

1. Features per frame: 75 points × (x, y, z) = 225 values + 2 hand-present flags = **227**. A clip is `(30, 227)`.
2. Normalise pose by shoulder midpoint and shoulder width; normalise each hand by its wrist and hand size, and keep wrist position relative to the shoulders.
3. Training clips are whole signs trimmed by `frame_start`/`frame_end` and **resampled to 30 frames**. The live system must build clips the same way (segment detection, or a fixed ~2 s window resampled to 30), and use time-stretch augmentation to cover timing differences.
4. **Never split randomly for reported results.** Use signer-grouped splits. Report three numbers: random split (shows leakage), signer-grouped CV on WLASL, and the own-webcam test on people never used in training or tuning.
5. Never invent results. Run real experiments and report real numbers. If you cannot run something, say so and give me the exact command to run.
6. Set random seeds, pin dependency versions, and keep preprocessing in **one** Python implementation to avoid training/serving mismatch.
7. Privacy: landmarks only; consent flow for any clip we save; no face data.

### 4. Models

- Level 1: static single-frame baseline (Random Forest, SVM, small MLP) to prove the pipeline works.
- Level 2: small BiLSTM, GRU and 1D-CNN on `(30, 227)`, with strong regularisation and the augmentation in the design file (scale, shift, small rotation, jitter, time stretch, frame and hand dropout, mirroring with hand swap).
- Default to PyTorch and serve with ONNX Runtime unless you have a good reason to choose otherwise; tell me your choice and why.
- Compare all models on identical splits; save the label map with the model; produce confusion matrices and a results table.
- Expect weaker accuracy than the original proposal targets (about 14 videos per sign). Tell me honestly what the data supports rather than tuning toward the targets.

### 5. Backend

FastAPI service:

- `GET /health`, `GET /signs` (vocabulary, descriptions, example counts).
- `GET /reference/{sign}`: a representative landmark animation for that sign (choose a medoid clip from the training data) as compact JSON, so the app can draw a skeleton without showing the original videos.
- `WS /ws/recognize`: receives landmark frames from the browser, runs normalisation, sign segmentation, the model, and smoothing, and returns `{sign, confidence, state: idle|signing|result}`.
- `POST /feedback`: saves a corrected landmark clip with a label (only if the user opted in).
- `POST /collect`: saves own-recording landmark clips with signer ID and metadata.
- Smoothing/idle gating: probability threshold (start 0.8), K consecutive agreeing predictions (start 4), ignore `idle`, cooldown (about 1 s). Make all values configurable.

### 6. Frontend: interactive learning app

Stack: React + TypeScript + Vite + Tailwind. In the browser, run **MediaPipe Tasks Vision (JavaScript)** for pose and hand landmarks (check the current docs for the Holistic landmarker vs separate pose and hand landmarkers, and keep the same 33 + 21 + 21 point layout as the Python training pipeline). Send **only landmarks** to the backend, never video frames.

Pages and features:

1. **Home / Learn**: grid of the sign vocabulary grouped by category (Reception, Symptoms, Needs, Responses). Each sign card shows an animated skeleton of the reference sign, a short description of how it is made, a link to the original dictionary video when we have one, and a "mark as learned" button.
2. **Practice**: pick a sign; show a "ghost" skeleton of the target sign over the user's webcam skeleton; the user signs; the app returns the recognised sign, confidence, and a clear message (correct, or "this looked like X"). Stretch goal: per-hand and per-joint feedback using dynamic time warping against the reference clip.
3. **Quiz**: two modes: (a) watch a skeleton animation and choose the word; (b) see a word and sign it to the camera. Score, streaks, and review of mistakes.
4. **Translate (front-desk mode)**: live recognition with large readable text, a running history of recognised words, idle indicator, confidence bar, optional text-to-speech, and a "wrong prediction" button that lets the user choose the correct label.
5. **Record (data collection)**: guided recording of idle clips and test-set clips with countdown, signer ID, consent checkbox, and a review/delete list. Landmarks only.
6. **Progress**: learned signs, quiz history, and practice accuracy, stored locally in the browser.
7. **About / Privacy**: explains that video never leaves the browser, lists limits (isolated signs only, not a replacement for interpreters), WLASL licence and credits.

UI requirements: clean calm design suited to a medical setting, responsive layout, keyboard accessible, high-contrast and large-text options, clear loading and error states (webcam denied, backend offline, no hands detected), and no flicker in the displayed result. Show live FPS in a debug toggle.

### 7. Evaluation and demo

- `evaluate.py` for the three numbers in rule 4, per-class precision/recall/F1, confusion matrix, idle false positives per minute, and robustness tests (lighting, distance, background).
- `benchmark_fps.py` for FPS and end-to-end latency on the demo machine.
- A short demo script and a checklist for recording a backup demo video.
- An error-analysis notebook that shows the most confused signs and example failures.

### 8. Phases (4 phases; stop after each one for my approval)

I am on a Claude Pro plan with usage limits, so each phase is split into **numbered steps**. Do **one step at a time**, keep replies compact (no repeated explanations, no re-printing unchanged files), and update `PROGRESS.md` after every step so I can continue in a fresh chat.

**Phase 1: Foundation and data.**
- Step 1.1: Repo skeleton from the design file, `config.py`, environment files, README stub. Check my Python version, MediaPipe API version, webcam and Node. A script prints live landmark shapes `(33,3)`, `(21,3)`, `(21,3)` from my webcam.
- Step 1.2: `check_vocab.py` and `download_wlasl.py` with a report of available and lost videos. I approve the final sign list.
- Step 1.3: `landmarks.py`, `normalise.py`, `segment.py` (resample to 30 frames), `extract_wlasl_landmarks.py`, `metadata.csv`, with unit tests for shape, translation and scale invariance, missing-hand handling and resampling.
- Acceptance: clips of shape `(30, 227)` for every usable video, with signer IDs, and a table of videos and signers per word.

**Phase 2: Models and our own data.**
- Step 2.1: Static baseline, then BiLSTM, GRU and 1D-CNN, augmentation, signer-grouped CV, saved model and label map, results table and confusion matrices (random split vs. grouped).
- Step 2.2: Recording tool (CLI first) for the idle class and the unseen-signer test set, with signer IDs and consent handling. Then the first own-webcam test result.
- Acceptance: a results table with random, grouped and own-webcam numbers, and idle and test clips saved with metadata. (Recording needs real people; I will do that between steps.)

**Phase 3: Backend and core app.**
- Step 3.1: FastAPI endpoints (`/health`, `/signs`, `/reference/{sign}`, `/ws/recognize`, `/feedback`, `/collect`), segmentation, smoothing, ONNX export and serving, tests with recorded landmark streams.
- Step 3.2: Frontend core with MediaPipe in the browser: the **Translate** page (front-desk mode), the **Record** page and the **Learn** page with skeleton animations.
- Acceptance: a test client gets the right sign and states from a recorded clip, and I can use Translate mode live on my webcam.

**Phase 4: Learning features, evaluation and documentation.**
- Step 4.1: **Practice** page (ghost skeleton over the webcam, recognised sign and feedback), **Quiz** page and **Progress** page, plus the About/Privacy page and accessibility options.
- Step 4.2: Benchmarks (FPS, latency), robustness tests, idle false-positive rate, threshold tuning on a validation recording, error-analysis notebook.
- Step 4.3: README with one-command setup, architecture diagram, how to run each part, limitations, ethics, licences, demo script, and a "what to say in the viva" summary.
- Acceptance: I can learn, practise, take a quiz and use Translate mode, I have measured numbers, and a new person can run the project from the README.

### 9. How you must work

- Start with **Step 1.1 only**. Before writing code, list your assumptions and any questions (at most five).
- After each phase give: what you built, the exact commands to run and test it, what to check, known problems, and what comes next.
- Make small, readable modules with type hints, docstrings and a few tests. Avoid clever abstractions.
- If something is unclear (MediaPipe API changes, library versions, dataset quirks), check the current documentation or tell me what to verify instead of guessing.
- Tell me early if a plan item is unrealistic for a student project and propose a simpler alternative.
- Keep a `PROGRESS.md` with decisions made, results obtained and open questions, so a new session can pick up from it.

## PROMPT END

---

## Phase and step kickoff lines (paste one at a time)

- `Start Step 1.1.`
- `Step 1.1 works. Start Step 1.2.`
- `Step 1.2 done. Here is the report: [paste]. My final sign list is: [list]. Start Step 1.3.`
- `Phase 1 tests pass. Start Step 2.1.`
- `Here are the Step 2.1 results: [paste]. Start Step 2.2.`
- `Own data recorded. Start Step 3.1.`
- `Backend tests pass. Start Step 3.2, begin with the Translate page.`
- `Core app works. Start Step 4.1.`
- `Start Step 4.2.`
- `Start Step 4.3.`

If a new session loses context, paste this prompt again, attach the design file and `PROGRESS.md`, and say: `Continue from the current state in PROGRESS.md.`
