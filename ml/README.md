# How the mood model works, and how good it is

Scores are in [RESULTS.md](RESULTS.md), which the evaluation script writes.

## In short

- Everything is tested on **speakers the model never heard**.
- With the optional speech model, accuracy is **79%** on both RAVDESS and CREMA-D (macro-F1 0.78 and 0.79). The built-in model scores 0.52 and 0.54.
- The app gives a mood only when it is at least 50% sure. Otherwise it asks. The speech model is less sure about voices unlike its training voices.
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

The table was made before voice profiles were added. The script and scores for comparing layers were not kept, so that choice cannot be reproduced from this repository.

### Voice profiles

People differ in how they normally sound, and so do microphones. A profile is the average of the 1,792 model outputs over someone's earlier recordings. Before a mood is judged, the difference between that average and the typical training voice is subtracted:

`input - (profile - typical) × n / (n + 3)`, where `n` is the number of earlier recordings, up to 20.

With no history nothing changes. In training, each clip gets 0 to 20 random earlier clips from the same speaker: an even mix of moods, 70% neutral, or 70% one other mood. That teaches the model not to erase a mood someone often has.

On validation speakers with three random seeds, subtracting the profile from the older model without retraining cost RAVDESS about 4 points, so the model was retrained. The value 3 was not tuned. Results on test speakers are in [RESULTS.md](RESULTS.md):

- Average accuracy rose in all 24 combinations of dataset, history length and history type, by 0.5 to 5 points.
- Some speakers got worse: up to 8 of 18 in CREMA-D for short histories.
- The largest gains were on a dataset the model had not learned from: 52% to 78%, and 38% to 46%, after 10 mostly neutral recordings. This is the closest test here to a new person with a new microphone.
- The histories are other acted clips from the same dataset and session. Real recordings over days, in changing rooms, have not been tested.

### A third dataset: EARS

[EARS](https://github.com/facebookresearch/ears_dataset) (CC BY-NC 4.0) has 107 people acting 22 emotions and neutral. We used 40 speakers and the 10 emotions closest to the app's moods. Serenity counts as calm, amazement as surprise, and contentment, amusement and ecstasy as happy, so some disagreement comes from the labels. Files were cut at quiet points into clips of about 2 to 8 seconds.

**The current model does poorly there.** On 448 freeform clips from 15 speakers, it was right 26% of the time and called 63% of clips disgust. It named a mood for 82% of clips and was right for 27% of those. After 10 simulated, mostly neutral recordings, accuracy was 43%, and 55% of the moods it named were right.

**Training on EARS was tried and not adopted.** Change in accuracy from adding 20 EARS training speakers and 5 validation speakers, over three seeds, without a voice history:

| Scored on | All EARS clips | Freeform only | Freeform, no contentment |
| --- | --- | --- | --- |
| New EARS speakers, freeform | +30 points | +30 | +29 |
| RAVDESS validation speakers | −5 | −4 | −4 |
| CREMA-D validation speakers | 0 | −1 | 0 |
| CREMA-D, when learned from RAVDESS only | −5 | −4 | −2 |
| RAVDESS, when learned from CREMA-D only | 0 | +4 | +1 |

The rule, set before training, was a clear gain on new speakers and at most 1 point lost on the older datasets. The large gain is mostly on EARS itself, and results on datasets the model had not learned from were mixed. Scripted EARS clips are not a fair test, because each emotion has its own sentences, so the words give it away. The scripts for this training experiment are not in the repository.

### Asking about unfamiliar voices

The EARS results showed that the model's confidence means little for an unfamiliar voice: raising the 50% threshold made it ask more, but the moods it still named were no more often right. `ml/trust.py` therefore learns a separate confidence. A logistic formula combines the model's own confidence, four measures of how unlike the training voices a recording is, and the number of earlier recordings. The moods and their order do not change. `confidence` in the API can therefore be lower than the best of the `scores`.

It learned from RAVDESS and CREMA-D validation speakers and 25 EARS speakers, half the weight each. The mood networks never learn from EARS. Two rules were set first: name a mood for at most 5 points fewer familiar recordings, averaged over the history lengths, and be right at least half the time on the 15 other EARS speakers.

| 15 EARS test speakers, 0 to 20 earlier recordings | Before | After |
| --- | --- | --- |
| Named a mood | 69% | 27% |
| Right when it did | 42% | **55%** (95% interval 44% to 65%) |
| Wrong moods named, of all recordings | 40% | **12%** |

- **Both rules were met.** Familiar recordings named fell by about 3 points on average. The interval still includes values below half.
- **It carried over.** In trials with models that learned moods from one dataset, moods named on the other were right more often, 56% to 63% on CREMA-D and 71% to 89% on RAVDESS, although neither the moods nor the formula had learned from it. It also asked much more there: moods named fell from 71% to 17%, and from 88% to 44%.
- **A first recording is still weak.** With no history, a mood named for an EARS speaker is right 31% of the time.
- **It still claims too much.** On EARS its average confidence, when it names a mood, is 69%, not 55%.
- **Noise.** An early version learned from clean clips only, and noise made voices look familiar. The final one learned from both. On noisy RAVDESS clips it still names more moods than before, 95% rather than 88%, and is right for 81% rather than 84%.
- **The 15 speakers were scored twice** with this method, once for the early version (51% right) and once for the final one. Their moods had also been scored in the training experiment above.
- **Not the same as everyday voices.** EARS is acted and was recorded in a very quiet room.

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
| [EARS](https://github.com/facebookresearch/ears_dataset), part, for confidence only | 2,015 | 0 / 25 / 15 | CC BY-NC 4.0 |

No speaker is in more than one group. The audio is downloaded to `~/.cache/moodmusic` and is not part of this repository. RAVDESS and EARS do not allow commercial use, so treat the trained weights as **non-commercial** too.

## Method

1. **Decode:** any sample rate or channel count becomes 16 kHz mono, up to 10 seconds.
2. **Check:** silence, steady noise, and recordings with under 0.2 seconds of voice are refused with advice. Of the 1,836 test clips, 5 were wrongly refused.
3. **Train:** training speakers only. Every clip is used twice: as recorded, and with 5 to 30 dB of background noise and often a filter that dulls it. Datasets and labels are weighted by the inverse square root of their size.
4. **Choose:** validation speakers pick the Qwen3-ASR layer (12), the stopping point and one calibration number per model.
5. **Test:** test speakers are used only by `ml/evaluate.py`, after all choices are made. They have been scored four times: for the earlier wav2vec 2.0 version, for the first Qwen3-ASR version, with voice profiles, and with the new confidence.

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
- **New kinds of recordings.** Trained on one dataset and tested on the other, macro-F1 falls to 0.46 to 0.49 for the optional model and 0.13 to 0.17 for the built-in one. When it names a mood, it is then right only 40% to 52% of the time, not 81%, so the 50% rule protects less. These scores do not include the new confidence described above.
- **Weak spots.** The optional model finds only half of the happy RAVDESS clips, often hearing surprise or calm, and hears some sad ones as calm. In CREMA-D it often hears fear and disgust as sad.
- **Calm and surprise** come only from RAVDESS, with 24 actors and two sentences, so the model may partly be recognizing that dataset's recordings. When it learns only from RAVDESS, it often gives these answers to CREMA-D clips. Without them, its accuracy there is 59% rather than 38%.
- **Repeated sentences.** The speakers are new in testing, but their sentences are not. Holding out four CREMA-D sentences lowered validation accuracy on them from 81% to 74%, partly because there was less to learn from.
- **Possible overlap.** Whether Qwen3-ASR heard these public recordings while learning to recognize speech was not checked. In this project, only the classifier was trained on mood labels.
- **English only**, mostly North American accents.
- **Not a measure of how anyone feels.** Do not use it for hiring, health, safety or similar decisions.

## Run it again

```bash
pip install -r ml/requirements.txt
python -m api.speech         # Installs Qwen3-ASR
python -m ml.download_data   # About 600 MB of speech
python -m ml.tables          # Model inputs for every clip; over an hour on a laptop
python -m ml.ears            # 2 GB of EARS speech and its model inputs; over an hour
python -m ml.train           # Writes both models to api/models
python -m ml.evaluate        # Writes RESULTS.md and results.json
```

Training uses fixed random seeds. Different hardware or library versions can still change the last digit.
