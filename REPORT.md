# Mood Music report, 2026-12-26

Mood Music now runs end to end on a laptop with its own tested speech model. Everything is committed locally and nothing has been pushed.

**Hugging Face token:** Amit revoked it on 2026-12-26. It is also gone from `notebooks/audioEmotion.ipynb`, which now reads an optional `HF_TOKEN` environment variable. The old text remains in public Git history.

## Model: before and after

| | Before | Built-in model | With the optional speech encoder |
| --- | --- | --- | --- |
| Runs from a fresh copy | No, the trained weights are missing | Yes | After a 360 MB download |
| RAVDESS, new speakers: accuracy / macro-F1 | Not measurable | 0.52 / 0.52 | **0.77 / 0.76** |
| CREMA-D, new speakers: accuracy / macro-F1 | Not measurable | 0.55 / 0.54 | **0.70 / 0.70** |
| Same clips with added noise, macro-F1 (RAVDESS / CREMA-D) | Not measurable | 0.45 / 0.48 | 0.69 / 0.64 |
| Calibration error (RAVDESS / CREMA-D) | Not measured | 0.06 / 0.04 | 0.06 / 0.04 |
| Names a mood / right when it does | Always / unknown | 44% / 67% | 75% / 76% |
| CPU time per recording, p50 / p95 | Not measurable | 25 / 38 ms | 202 / 282 ms |

Always guessing the most common mood gives macro-F1 of 0.03 and 0.05.

- **The notebook's 92.4% is not comparable.** It tested on the same 24 actors it trained on. With identical features and classifier, that kind of split raises accuracy from 76% to 88%.
- **Noise training mattered most.** On noisy validation clips the encoder model went from 0.26 to 0.59 (RAVDESS) and 0.39 to 0.61 (CREMA-D). The built-in model lost 0.05 on clean RAVDESS clips in exchange.
- The test speakers were scored once, after all choices were made.

Per-mood recall, confusion matrices and every other score are in `ml/RESULTS.md`.

## What changed in the app

- **Setup:** no FFmpeg, GPU or missing weights. `npm run api:mock-songs` runs the real model without Spotify keys.
- **Recording:** live level and time, Cancel for slow steps, and advice for silence or noise.
- **Results:** confidence in words, a question instead of a guess when unsure, and a way to correct the mood.
- **Songs:** likes and skips change the next list and stay in the browser.
- **API:** recordings are analyzed in memory and never saved. Only pages on the same computer may call it, where any website could before.
- **Demo:** a fresh page needs 19 requests instead of 1,457, and loads in 0.3 seconds instead of 2.2.
- **Packages:** four unused audio packages are gone.

## Bugs found by checking, all fixed

- Skipping every song for a mood left no way to get them back.
- A steady hum was given two mood guesses. It now gets "No clear speech was heard".
- Keyboard focus was lost when a recording ended by itself.
- An unknown sample mood in the address showed a blank page.

## What was checked

| Check | Result |
| --- | --- |
| Lint, types and build | Pass |
| Page tests | 43 of 43 |
| API, audio and model tests | 14 of 14 |
| Demo in Chrome, by keyboard | 23 of 23 |
| Page, API and model together in Chrome | 5 of 5 with each model |
| Clean copy of the files Git would include | Installs offline; API tests and the 5 full-app checks pass with the built-in model |
| Widths of 320, 640 and 1280 pixels | No overflow, small touch targets or unnamed buttons |
| Speech check on 1,836 test clips | 5 wrongly refused |

## Limits

- **All speech is acted.** Nothing here measures everyday speech. Trained on one dataset and tested on the other, the encoder model's macro-F1 falls to 0.30, and its confidence is too high.
- **Calm and surprise** come from 24 actors saying two sentences.
- **Song choice is not evaluated.** Each mood is still a Spotify search such as `mood sad`.
- **Not tested:** real Spotify results (no keys here), a person speaking into a real microphone, Safari and Firefox, a screen reader, and a clean Python install (this used packages already on the laptop).

## Decisions for Amit

- **Licenses:** RAVDESS allows only non-commercial use, so the trained models should be treated the same way. The repository has no license of its own.
- **Credit:** much of the original code is by abhipa871, so agree on credit before showing this as a portfolio piece.

## Files to review

1. `README.md`
2. `ml/README.md` and `ml/RESULTS.md`
3. `api/audio.py`, `api/mood_model.py`, `api/app.py`
4. `src/App.tsx`, `src/useRecorder.ts`, `src/ranking.ts`
5. `ml/train.py`, `ml/evaluate.py`, `ml/augment.py`
