# Demo script and backup checklist

Nine minutes, in this order. Rehearse once with the room's actual lighting.

## Before you start

- [ ] Backend running: `uvicorn backend.app:app --port 8000` — header badge says **Model ready**
- [ ] Frontend running: `npm run dev` — open http://localhost:5173
- [ ] Camera free (close Teams/Zoom), permission already granted in this browser
- [ ] Light in front of you, not behind; plain-ish background; stand so head and both hands fit
- [ ] Display menu: dark mode as you prefer, **debug off** for the demo, mirror on
- [ ] `data/reports/results.json` and `benchmark.json` open in another window for the questions
- [ ] Backup video recorded and playable offline

## The script

**1 · The problem (45 s).** A Deaf patient at a front desk. The receptionist knows no ASL. An
interpreter takes hours. The first thirty seconds — *water, pain, doctor, wait* — is where a tool
can actually help.

**2 · Learn page (60 s).** Show the grid by category. Click one card so the skeleton plays, and
scrub it with the controls. Say the line: *these are landmark coordinates from a representative
training clip, not the dataset's video — WLASL is academic-use-only and we do not redistribute it.*

**3 · Practice page (90 s).** Pick `water`. Point at the orange ghost skeleton over your own live
skeleton. Record one attempt. Show the answer and the confidence bar. Do a deliberately sloppy one
and show the "this looked like X" message.

**4 · Translate page (2 min).** The main event. Sign three words with a pause between each:
`hello`, `water`, `doctor`. Point out the idle indicator between signs, the large text, the history
and the confidence bar. Stand still for five seconds — nothing fires. Say: *that is the idle class
doing its job; without it the system shouts words at an empty desk.* Then click **Wrong prediction**
and correct one, to show the feedback loop.

**5 · Under the hood (2 min).** The architecture diagram from the README. Three points:
landmarks only, never pixels; one preprocessing implementation shared by training and serving; and
segment-then-classify so live clips look like training clips.

**6 · The numbers (90 s).** Put the three columns up. Lead with the gap:

> On a random split we get X. On a signer-grouped split, Y. The difference is leakage — the same
> person's other takes of the same word sitting in both train and test. Y is the honest number, and
> Z on people the model has never seen is the one that matters for deployment.

Then the idle false-positive rate and the FPS/latency figures, with the machine named.

**7 · Limits (45 s).** Isolated signs only. About a dozen videos per sign. Better for people who
sign like the training signers. **Not a replacement for an interpreter.** Say this out loud — if
you do not, the examiner will.

## Likely questions

| question | short answer |
| --- | --- |
| Why not train on the official WLASL split? | It is not signer-independent, so it leaks. We group by `signer_id`. |
| Why only 20 words? | Data. ~14 usable videos per sign after dead links. More words would mean worse numbers, honestly reported. |
| Why landmarks instead of video frames? | Privacy, far less data to learn from, and it runs on a laptop CPU. |
| How do you know when a sign starts? | Motion energy on the hand points, with a minimum length and a fixed-window fallback. `SegmentConfig`. |
| What stops the flicker? | A gate: K agreeing frames above a confidence threshold, idle ignored, then a cooldown. `SmoothingConfig`. |
| What would you do with another month? | More own-recorded data from more signers, DTW per-joint feedback on Practice, and threshold tuning on a proper validation recording. |

## Backup video checklist

Record this the day before, offline, and keep it on the demo machine — not in the cloud.

- [ ] Learn page: scroll the grid, play one card
- [ ] Practice: one correct attempt, one wrong attempt
- [ ] Translate: three words recognised, then five seconds of deliberate stillness
- [ ] Translate: a "wrong prediction" correction being saved
- [ ] Record page: the consent tick and one clip saved and deleted
- [ ] A terminal showing `pytest -q` passing
- [ ] A terminal showing `evaluate.py`'s results table
- [ ] Audio: narrate as you go, so the video stands alone if the laptop fails
