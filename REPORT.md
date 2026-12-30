# Mood Music report, 2026-12-28

Mood Music uses Qwen3-ASR 0.6B, a 2026 speech recognition model, to hear both the mood and the words on the laptop. That version is merged into `main`. The changes in the next section are newer and are on the `learn-my-voice` branch.

## New since the merge: four reviews and what came of them

Four review agents looked at the evaluation, the service, the page and current research. Each problem below was checked in the code before it was fixed.

**New features**

- **Learn my voice (optional).** The app keeps an average of how someone usually sounds and judges each recording against it. The average stays in the browser and can be deleted there.
- **Words appear as they are written,** instead of all at once at the end.

| Speech model accuracy | No history | After 10 recordings, mostly neutral |
| --- | --- | --- |
| Learned from CREMA-D, tested on RAVDESS | 52% | **78%** |
| Learned from RAVDESS, tested on CREMA-D | 38% | **46%** |
| Learned from both, new RAVDESS speakers | 79% | **83%** |
| Learned from both, new CREMA-D speakers | 79% | **81%** |

The histories were simulated from other clips by the same test speaker. Averages rose in every setting tried, but 7 of the 24 test speakers did a little worse in this one. Without a history, clean accuracy is the same as before. RAVDESS macro-F1 went from 0.785 to 0.776, and calibration error on CREMA-D from 0.03 to 0.05.

**Problems fixed**

- A cut-off speech model download stopped the whole API. It now falls back to the built-in model.
- Abandoned recordings kept the processor busy and delayed the next words. They now stop.
- Audio with an odd sample rate could keep the API busy for seconds or longer, and any website could send it. Both are refused.
- Screen readers never announced the mood.
- Late words pushed the songs down, so a tap could hit the wrong one.
- "Try again" was offered for recordings that could only fail again.
- "I don't think I'm sad" and "He asked if I'm angry" were taken as moods.
- The page could say "about 100% sure". It now stops at "over 95%" and says the model learned from actors.
- Cancel during conversion still uploaded the recording, discarding a new recording lost an earlier retry, and words argued with a mood the person had picked.
- A small edit to the audio code would have made training recompute features for over an hour.

**Tested afterwards: a third dataset, EARS**

- On 15 new speakers acting in their own words, the speech model was right only 26% of the time, or 43% after learning each voice from 10 simulated recordings.
- It was overconfident there: with no history it named a mood for 82% of clips and was right for 27% of those.
- Training on EARS raised that 26% to 56%, but cost 4 to 5 points on RAVDESS and gave mixed results on datasets the model had not learned from. It was not adopted. Details are in `ml/README.md`.

**Added: asking more about unfamiliar voices**

- The moods are unchanged. A small formula now lowers the confidence when a voice sounds unlike the training voices.
- On the 15 EARS test speakers, wrong moods named fell from 40% of recordings to 12%. Moods named were right 55% of the time, up from 42% (95% interval 44% to 65%).
- On the original test speakers with no history, it names a mood for 79% of recordings, down from 93%, and is right for 85% of those, up from 81%.
- Still weak: on a first recording from an unfamiliar voice, a named mood is right only 31% of the time. Noisy RAVDESS recordings also got slightly more wrong answers.

**Not done**

- **What listeners hear.** The model learns what the actor intended, but listeners often heard the CREMA-D clips as neutral. Learning partly from listeners' votes would suit everyday speech better, but lowers the headline score.
- **Everyday speech.** No free, clearly licensed set of natural English speech with human mood labels was found. MSP-Podcast is the best option and needs a university signature.

**Hugging Face token:** Amit revoked it on 2026-12-26. It is also gone from `notebooks/audioEmotion.ipynb`, which now reads an optional `HF_TOKEN` environment variable. The old text remains in public Git history.

## Model: before and after

Scores are on 24 speakers the models never heard. The first version's trained weights are missing, so it could not be measured.

| | Built-in model | wav2vec 2.0 | Qwen3-ASR, as merged |
| --- | --- | --- | --- |
| RAVDESS: accuracy / macro-F1 | 0.52 / 0.52 | 0.77 / 0.76 | **0.79 / 0.79** |
| CREMA-D: accuracy / macro-F1 | 0.55 / 0.54 | 0.70 / 0.70 | **0.79 / 0.79** |
| With added noise, macro-F1 (RAVDESS / CREMA-D) | 0.45 / 0.48 | 0.69 / 0.64 | **0.77 / 0.77** |
| Trained on one dataset, tested on the other, macro-F1 | 0.13 to 0.17 | 0.30 | **0.44 to 0.46** |
| Names a mood / right when it does | 44% / 67% | 75% / 76% | **91% / 82%** |
| Calibration error (RAVDESS / CREMA-D) | 0.06 / 0.04 | 0.06 / 0.04 | 0.05 / 0.03 |
| CPU time per recording, p50 / p95 | 27 / 44 ms | 202 / 282 ms | 276 / 420 ms |
| Writes down words | No | No | **Yes** |
| Download / memory | None | 360 MB | 1.6 GB / about 2.5 GB |

- **The clean RAVDESS gain is small.** That test has only 6 speakers, and its 95% interval is 0.72 to 0.85. The gains on CREMA-D and in noise are larger.
- **The test speakers have now been scored three times,** including once for the voice-learning version. The model and layer were chosen on other speakers.
- **The notebook's 92.4% is not comparable.** It tested on the same 24 actors it trained on. With identical features and classifier, that kind of split raises accuracy from 82% to 91%.

Per-mood recall, confusion matrices and every other score are in `ml/RESULTS.md`.

## Words

- The page shows "You said: …" after the mood. If the speaker names a different mood than they sound, it offers that mood and leaves the choice to them.
- On 100 validation clips, 98 were written down perfectly, and 93 with added noise. Word error rates were 0.6% and 2.2%. The clips repeat only 14 short sentences, so free speech will be harder.
- Words take about 3.3 seconds per clip on battery, 17% less than before, with the same text on all 30 clips compared. Most of that is the processor writing one word piece at a time. The mood does not wait for the words.
- 8-bit weights would save memory but garbled about a quarter of the transcripts, so the app uses the released precision.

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
| Page tests | 53 of 53 |
| API, audio and model tests | 30 of 30 |
| Demo in Chrome, by keyboard | 26 of 26 |
| Page, API and model together in Chrome | 7 of 7 with Qwen3-ASR, including live words from a computer voice and voice learning; 5 of 5 with the built-in model |
| Clean copy of the files Git would include (merged version only) | Installs offline; the API tests and full-app checks pass with the built-in model |
| Widths of 320, 640 and 1280 pixels | No overflow, small touch targets or unnamed buttons |
| Speech check on 1,836 test clips | 5 wrongly refused |

## Limits

- **All speech is acted.** Nothing here measures everyday speech. Trained on one dataset and tested on the other, the best model's macro-F1 falls to 0.44 to 0.46, and its confidence is too high.
- **Possible overlap.** Whether Qwen3-ASR heard these public recordings during its own training was not checked.
- **Calm and surprise** come from 24 actors saying two sentences.
- **Song choice is not evaluated.** Each mood is still a Spotify search such as `mood sad`.
- **Not tested:** real Spotify results (no keys here), a person speaking into a real microphone, Safari and Firefox, a screen reader, and a clean Python install (this used packages already on the laptop).

## Files to review

1. `README.md`
2. `ml/README.md` and `ml/RESULTS.md`
3. `api/speech.py`, `api/words.py`, `api/mood_model.py`, `api/app.py`
4. `src/App.tsx`, `src/useRecorder.ts`, `src/ranking.ts`
5. `ml/tables.py`, `ml/train.py`, `ml/evaluate.py`
