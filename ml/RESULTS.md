# Results on test speakers

Written by `python -m ml.evaluate`. Do not edit by hand. See [README.md](README.md) for what the numbers mean.

## RAVDESS: 360 clips, 6 new speakers

| | Accuracy | Macro-F1 | 95% interval | Calibration error |
| --- | --- | --- | --- | --- |
| Always the most common label | 0.133 | 0.029 | 0.03 to 0.03 | 0.089 |
| Small model (built in) | 0.519 | 0.518 | 0.43 to 0.60 | 0.055 |
| Speech model (optional) | 0.789 | 0.776 | 0.73 to 0.82 | 0.034 |

Recall for each label:

| | angry | calm | disgust | fearful | happy | neutral | sad | surprise |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Small model (built in) | 0.73 | 0.58 | 0.44 | 0.40 | 0.48 | 0.75 | 0.33 | 0.56 |
| Speech model (optional) | 0.88 | 0.85 | 1.00 | 0.83 | 0.44 | 0.71 | 0.65 | 0.92 |

Confusion matrix for the speech model. Rows are the true label.

| | angry | calm | disgust | fearful | happy | neutral | sad | surprise |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **angry** | 42 | 0 | 0 | 0 | 0 | 0 | 0 | 6 |
| **calm** | 0 | 41 | 0 | 0 | 0 | 5 | 2 | 0 |
| **disgust** | 0 | 0 | 48 | 0 | 0 | 0 | 0 | 0 |
| **fearful** | 1 | 1 | 1 | 40 | 0 | 0 | 4 | 1 |
| **happy** | 2 | 8 | 0 | 1 | 21 | 4 | 2 | 10 |
| **neutral** | 0 | 4 | 0 | 0 | 0 | 17 | 3 | 0 |
| **sad** | 0 | 10 | 5 | 2 | 0 | 0 | 31 | 0 |
| **surprise** | 0 | 0 | 1 | 1 | 2 | 0 | 0 | 44 |

## CREMA-D: 1476 clips, 18 new speakers

| | Accuracy | Macro-F1 | 95% interval | Calibration error |
| --- | --- | --- | --- | --- |
| Always the most common label | 0.171 | 0.049 | 0.05 to 0.05 | 0.004 |
| Small model (built in) | 0.547 | 0.543 | 0.50 to 0.58 | 0.041 |
| Speech model (optional) | 0.789 | 0.789 | 0.75 to 0.82 | 0.053 |
| People, audio only | 0.434 | 0.432 | 0.39 to 0.47 | – |

Recall for each label:

| | angry | disgust | fearful | happy | neutral | sad |
| --- | --- | --- | --- | --- | --- | --- |
| Small model (built in) | 0.62 | 0.46 | 0.37 | 0.54 | 0.48 | 0.79 |
| Speech model (optional) | 0.89 | 0.69 | 0.60 | 0.89 | 0.93 | 0.77 |
| People, audio only | 0.66 | 0.28 | 0.31 | 0.31 | 0.96 | 0.15 |

Confusion matrix for the speech model. Rows are the true label.

| | angry | calm | disgust | fearful | happy | neutral | sad | surprise |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **angry** | 223 | 0 | 12 | 4 | 6 | 7 | 0 | 0 |
| **disgust** | 7 | 0 | 173 | 9 | 9 | 6 | 48 | 0 |
| **fearful** | 8 | 1 | 17 | 151 | 15 | 9 | 51 | 0 |
| **happy** | 2 | 0 | 2 | 11 | 224 | 11 | 2 | 0 |
| **neutral** | 0 | 0 | 4 | 1 | 4 | 200 | 7 | 0 |
| **sad** | 2 | 0 | 25 | 7 | 3 | 22 | 193 | 0 |

## With everyday noise

The same test clips with 5 to 30 dB of background noise, and half of them filtered to sound duller.

| | Dataset | Accuracy | Macro-F1 | Calibration error |
| --- | --- | --- | --- | --- |
| Small model (built in) | RAVDESS | 0.461 | 0.445 | 0.082 |
| Speech model (optional) | RAVDESS | 0.778 | 0.771 | 0.048 |
| Small model (built in) | CREMA-D | 0.488 | 0.480 | 0.040 |
| Speech model (optional) | CREMA-D | 0.770 | 0.770 | 0.049 |

## When the model answers

Both datasets, studio and everyday copies together. The app asks the person below 50% confidence.

| Minimum confidence | Small: answered | Small: accuracy | Speech: answered | Speech: accuracy |
| --- | --- | --- | --- | --- |
| 0% | 100% | 51% | 100% | 78% |
| 40% | 66% | 60% | 89% | 82% |
| 50% | 44% | 67% | 79% | 85% |
| 60% | 27% | 72% | 68% | 89% |
| 70% | 15% | 79% | 56% | 92% |
| 80% | 7% | 89% | 42% | 94% |

## Trained on one dataset, tested on the other

| | Accuracy | Without calm and surprise | Macro-F1 | Calibration error | Answered at 50% | Right when answered |
| --- | --- | --- | --- | --- | --- | --- |
| Small model (built in), ravdess to crema-d | 0.217 | 0.267 | 0.173 | 0.371 | 63% | 24% |
| Small model (built in), crema-d to ravdess | 0.231 | 0.231 | 0.130 | 0.603 | 96% | 23% |
| Speech model (optional), ravdess to crema-d | 0.378 | 0.593 | 0.463 | 0.298 | 75% | 40% |
| The same, after learning the voice from 10 mostly neutral recordings | 0.463 | – | – | 0.186 | 69% | 51% |
| Speech model (optional), crema-d to ravdess | 0.519 | 0.519 | 0.485 | 0.269 | 91% | 52% |
| The same, after learning the voice from 10 mostly neutral recordings | 0.784 | – | – | 0.063 | 86% | 83% |

## After learning a voice

Speech model accuracy on the test speakers, as if each had recorded before. Past recordings are an even mix of moods, 70% neutral, or 70% one other mood.

| Dataset | Past recordings | Accuracy before | After | Speakers who got worse |
| --- | --- | --- | --- | --- |
| RAVDESS | 3, even mix | 0.789 | 0.814 | 1 of 6 |
| RAVDESS | 5, even mix | 0.789 | 0.842 | 0 of 6 |
| RAVDESS | 10, even mix | 0.789 | 0.814 | 1 of 6 |
| RAVDESS | 20, even mix | 0.789 | 0.819 | 1 of 6 |
| RAVDESS | 3, mostly neutral | 0.789 | 0.817 | 1 of 6 |
| RAVDESS | 5, mostly neutral | 0.789 | 0.825 | 1 of 6 |
| RAVDESS | 10, mostly neutral | 0.789 | 0.828 | 0 of 6 |
| RAVDESS | 20, mostly neutral | 0.789 | 0.831 | 1 of 6 |
| RAVDESS | 3, mostly one mood | 0.789 | 0.794 | 2 of 6 |
| RAVDESS | 5, mostly one mood | 0.789 | 0.797 | 1 of 6 |
| RAVDESS | 10, mostly one mood | 0.789 | 0.794 | 1 of 6 |
| RAVDESS | 20, mostly one mood | 0.789 | 0.819 | 1 of 6 |
| CREMA-D | 3, even mix | 0.789 | 0.808 | 4 of 18 |
| CREMA-D | 5, even mix | 0.789 | 0.810 | 6 of 18 |
| CREMA-D | 10, even mix | 0.789 | 0.827 | 3 of 18 |
| CREMA-D | 20, even mix | 0.789 | 0.843 | 0 of 18 |
| CREMA-D | 3, mostly neutral | 0.789 | 0.804 | 7 of 18 |
| CREMA-D | 5, mostly neutral | 0.789 | 0.809 | 8 of 18 |
| CREMA-D | 10, mostly neutral | 0.789 | 0.808 | 7 of 18 |
| CREMA-D | 20, mostly neutral | 0.789 | 0.831 | 4 of 18 |
| CREMA-D | 3, mostly one mood | 0.789 | 0.801 | 7 of 18 |
| CREMA-D | 5, mostly one mood | 0.789 | 0.795 | 7 of 18 |
| CREMA-D | 10, mostly one mood | 0.789 | 0.802 | 6 of 18 |
| CREMA-D | 20, mostly one mood | 0.789 | 0.805 | 6 of 18 |

## Asking about unfamiliar voices

How often the speech model names a mood, and how often it is then right, before and after it learned to notice unfamiliar voices. EARS is a dataset whose moods it never learned: 15 test speakers, in their own words. Earlier recordings are mostly neutral.

| Dataset | Clips | Earlier recordings | Named: before | After | Right when named: before | After |
| --- | --- | --- | --- | --- | --- | --- |
| RAVDESS | as recorded | 0 to 20 together | 92% | 78% | 85% | 89% |
| RAVDESS | noisy | 0 to 20 together | 88% | 95% | 84% | 81% |
| CREMA-D | as recorded | 0 to 20 together | 92% | 90% | 84% | 84% |
| CREMA-D | noisy | 0 to 20 together | 90% | 89% | 83% | 82% |
| EARS | as recorded | 0 to 20 together | 69% | 27% | 42% | 55% |
| EARS | as recorded | 0 | 82% | 32% | 27% | 31% |
| EARS | as recorded | 1 | 80% | 27% | 34% | 42% |
| EARS | as recorded | 3 | 68% | 25% | 41% | 58% |
| EARS | as recorded | 5 | 67% | 24% | 49% | 66% |
| EARS | as recorded | 10 | 59% | 26% | 55% | 66% |
| EARS | as recorded | 20 | 58% | 30% | 56% | 68% |
| EARS | noisy | 0 to 20 together | 69% | 31% | 43% | 50% |
| EARS | noisy | 0 | 78% | 25% | 32% | 34% |
| EARS | noisy | 1 | 76% | 27% | 38% | 40% |
| EARS | noisy | 3 | 70% | 29% | 44% | 51% |
| EARS | noisy | 5 | 66% | 32% | 45% | 54% |
| EARS | noisy | 10 | 64% | 34% | 52% | 58% |
| EARS | noisy | 20 | 61% | 38% | 50% | 56% |

## Why the split matters

The same speech model features and simple classifier on RAVDESS:

| Split | Accuracy | Macro-F1 |
| --- | --- | --- |
| New speakers | 0.823 | 0.818 |
| Random clips, as in the notebook | 0.912 | 0.908 |

## Speed

Intel64 Family 6 Model 189 Stepping 1, GenuineIntel, 4 threads. 200 test clips, from file bytes to answer, one at a time. Other programs were running.

| | p50 | p95 |
| --- | --- | --- |
| Small model (built in) | 11 ms | 17 ms |
| Speech model (optional) | 109 ms | 145 ms |
