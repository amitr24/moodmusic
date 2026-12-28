# How the mood model works, and how good it is

Scores are in [RESULTS.md](RESULTS.md), which the evaluation script writes.

## In short

- Everything is tested on **speakers the model never heard**.
- With the optional speech model, macro-F1 is **0.79** on both RAVDESS and CREMA-D. The built-in model scores 0.52 and 0.54.
- The app gives a mood only when its calibrated confidence is at least 50%. Otherwise it asks.
- Both datasets are **actors speaking scripted sentences**. Everyday speech is different, and this evaluation has no everyday speech, so expect worse results in real use.

## Two models

| | Built in | Optional |
| --- | --- | --- |
| Input | 306 hand-built measures of tone, pitch and energy | First 12 of 18 audio layers of [Qwen3-ASR 0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf), unchanged |
| Classifier | 5 averaged networks with one hidden layer | The same |
| Writes down words | No | Yes, with the full Qwen3-ASR model |
| Needs | NumPy and SciPy | PyTorch, Transformers, a 1.6 GB download and about 2.5 GB of memory |
| Files | `api/models/mood-small.npz` | `api/models/mood-speech.npz`, plus the model you install |

The API uses the optional model when it is installed. In `api/.env`, `MOOD_MODEL=small` uses the built-in one anyway, and `SPEECH_TO_TEXT=off` keeps the better moods without the words. To install:

```bash
pip install -r api/requirements-speech.txt
python -m api.speech
```

### Why Qwen3-ASR

It is a speech recognition model from 2026 that runs on a laptop without a GPU. Its audio layers also carry tone of voice, so one download gives both moods and words. It replaced the first four layers of wav2vec 2.0 base, from 2020. Macro-F1 on validation speakers, with the same training:

| | Dataset | wav2vec 2.0 | Qwen3-ASR |
| --- | --- | --- | --- |
| As recorded | RAVDESS | 0.69 | **0.83** |
| As recorded | CREMA-D | 0.67 | **0.77** |
| Noisy | RAVDESS | 0.59 | **0.79** |
| Noisy | CREMA-D | 0.61 | **0.74** |

With a simple classifier, layer 12 did better than layers 3, 6, 9 and 18, and about the same as layer 15, which takes longer to compute.

### Words

The mood is shown first, and the words follow a few seconds later. If someone names their own mood, as in "I'm so happy today", the page offers it but does not switch by itself. A short list of rules in `api/words.py` finds these phrases, in English only. The words never change the mood scores.

## The earlier model

The first version fine-tuned all of `facebook/wav2vec2-base` on RAVDESS, in `notebooks/audioEmotion.ipynb`. The notebook reports 92.4% accuracy on 288 clips. That number should not be compared with the ones here:

- Its split was random by clip, so the same 24 actors, saying the same two sentences, were in both training and test. For the same features and classifier, a random split raises accuracy from 82% to 91%.
- It learned from RAVDESS only.
- Its confidence was never calibrated.

Its trained weights are not in this repository or on the computer used for this evaluation, so it **could not be tested directly**.

## Labels and recommendations

| App label | RAVDESS | CREMA-D | Spotify search |
| --- | --- | --- | --- |
| happy | happy | HAP | `mood happy` |
| calm | calm | none | `mood calm` |
| neutral | neutral | NEU | `mood neutral` |
| sad | sad | SAD | `mood sad` |
| angry | angry | ANG | `mood angry` |
| fearful | fearful | FEA | `mood fearful` |
| surprise | surprised | none | `mood surprise` |
| disgust | disgust | DIS | `mood disgust` |

Songs are then ordered by the listener's own feedback: skipped songs are removed for that mood, and liked artists move to the front. Otherwise Spotify's order is kept. The feedback stays in the browser.

Whether a search such as `mood disgust` returns songs people want has not been evaluated.

## Data

| Dataset | Clips | Speakers: training / validation / test | License |
| --- | --- | --- | --- |
| [RAVDESS](https://zenodo.org/records/1188976) speech | 1,440 | 14 / 4 / 6 | CC BY-NC-SA 4.0 |
| [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D) | 7,442 | 54 / 19 / 18 | Open Database License 1.0 |

No speaker is in more than one group. The audio is downloaded to `~/.cache/moodmusic` and is not part of this repository. RAVDESS does not allow commercial use, so treat the trained weights as **non-commercial** too.

## Method

1. **Decode:** any sample rate or channel count becomes 16 kHz mono, up to 10 seconds.
2. **Check:** silence, steady noise, and recordings with under 0.2 seconds of voice are refused with advice. Of the 1,836 test clips, 5 were wrongly refused.
3. **Train:** training speakers only. Every clip is used twice: as recorded, and with 5 to 30 dB of background noise and often a filter that dulls it. Datasets and labels are weighted by the inverse square root of their size.
4. **Choose:** validation speakers pick the Qwen3-ASR layer (12), the stopping point and one calibration number per model.
5. **Test:** test speakers are used only by `ml/evaluate.py`, after all choices are made. They have been scored twice: once for the earlier wav2vec 2.0 version and once for this one.

The 50% threshold was fixed in advance rather than tuned. It means "more likely right than wrong".

### What noise training changed

Macro-F1 on validation speakers, before and after:

| | Dataset | Noisy clips | Clips as recorded |
| --- | --- | --- | --- |
| Built in | RAVDESS | 0.16 → 0.42 | 0.53 → 0.48 |
| Built in | CREMA-D | 0.22 → 0.45 | 0.50 → 0.50 |
| Earlier, wav2vec 2.0 | RAVDESS | 0.26 → 0.59 | 0.70 → 0.69 |
| Earlier, wav2vec 2.0 | CREMA-D | 0.39 → 0.61 | 0.66 → 0.67 |

The Qwen3-ASR version was trained with noise from the start.

The noise is artificial and made the same way for training and testing, so real rooms may be harder.

## Limits

- **Acted speech.** A mood here means "sounds like an actor playing this mood". Listeners given only the audio match the intended CREMA-D label 43% of the time. The model scores higher because it learned these actors' style of performing, not because it understands people better.
- **New kinds of recordings.** Trained on one dataset and tested on the other, macro-F1 falls to 0.44 to 0.46 for the optional model and 0.13 to 0.17 for the built-in one. Confidence is then too high as well, so the 50% rule protects less.
- **Weak spots.** The optional model finds only half of the happy RAVDESS clips, often hearing surprise or calm, and hears some sad ones as calm. In CREMA-D it often hears fear and disgust as sad.
- **Calm and surprise** come only from RAVDESS, with 24 actors and two sentences.
- **Possible overlap.** Whether Qwen3-ASR heard these public recordings while learning to recognize speech was not checked. In this project, only the classifier was trained on mood labels.
- **English only**, mostly North American accents.
- **Not a measure of how anyone feels.** Do not use it for hiring, health, safety or similar decisions.

## Run it again

```bash
pip install -r ml/requirements.txt
python -m api.speech         # Installs Qwen3-ASR
python -m ml.download_data   # About 600 MB of speech
python -m ml.tables          # Model inputs for every clip; over an hour on a laptop
python -m ml.train           # Writes both models to api/models
python -m ml.evaluate        # Writes RESULTS.md and results.json
```

Training uses fixed random seeds. Different hardware or library versions can still change the last digit.
