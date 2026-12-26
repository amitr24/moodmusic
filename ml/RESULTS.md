# Results on test speakers

Written by `python -m ml.evaluate`. Do not edit by hand. See [README.md](README.md) for what the numbers mean.

## RAVDESS: 360 clips, 6 new speakers

| | Accuracy | Macro-F1 | 95% interval | Calibration error |
| --- | --- | --- | --- | --- |
| Always the most common label | 0.133 | 0.029 | 0.03 to 0.03 | 0.089 |
| Small model (built in) | 0.519 | 0.518 | 0.43 to 0.60 | 0.055 |
| Speech encoder model (optional) | 0.769 | 0.761 | 0.70 to 0.83 | 0.058 |

Recall for each label:

| | angry | calm | disgust | fearful | happy | neutral | sad | surprise |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Small model (built in) | 0.73 | 0.58 | 0.44 | 0.40 | 0.48 | 0.75 | 0.33 | 0.56 |
| Speech encoder model (optional) | 0.83 | 0.77 | 0.92 | 0.83 | 0.50 | 0.79 | 0.67 | 0.85 |

Confusion matrix for the speech encoder model. Rows are the true label.

| | angry | calm | disgust | fearful | happy | neutral | sad | surprise |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **angry** | 40 | 0 | 0 | 1 | 0 | 0 | 0 | 7 |
| **calm** | 0 | 37 | 0 | 0 | 0 | 6 | 5 | 0 |
| **disgust** | 3 | 0 | 44 | 1 | 0 | 0 | 0 | 0 |
| **fearful** | 0 | 0 | 2 | 40 | 2 | 1 | 3 | 0 |
| **happy** | 1 | 4 | 0 | 1 | 24 | 6 | 1 | 11 |
| **neutral** | 0 | 2 | 0 | 0 | 0 | 19 | 3 | 0 |
| **sad** | 0 | 12 | 1 | 2 | 1 | 0 | 32 | 0 |
| **surprise** | 0 | 0 | 3 | 3 | 1 | 0 | 0 | 41 |

## CREMA-D: 1476 clips, 18 new speakers

| | Accuracy | Macro-F1 | 95% interval | Calibration error |
| --- | --- | --- | --- | --- |
| Always the most common label | 0.171 | 0.049 | 0.05 to 0.05 | 0.004 |
| Small model (built in) | 0.547 | 0.543 | 0.50 to 0.58 | 0.041 |
| Speech encoder model (optional) | 0.698 | 0.698 | 0.66 to 0.73 | 0.042 |
| People, audio only | 0.434 | 0.432 | 0.39 to 0.47 | – |

Recall for each label:

| | angry | disgust | fearful | happy | neutral | sad |
| --- | --- | --- | --- | --- | --- | --- |
| Small model (built in) | 0.62 | 0.46 | 0.37 | 0.54 | 0.48 | 0.79 |
| Speech encoder model (optional) | 0.86 | 0.59 | 0.53 | 0.71 | 0.81 | 0.70 |
| People, audio only | 0.66 | 0.28 | 0.31 | 0.31 | 0.96 | 0.15 |

Confusion matrix for the speech encoder model. Rows are the true label.

| | angry | calm | disgust | fearful | happy | neutral | sad | surprise |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **angry** | 216 | 0 | 10 | 4 | 9 | 12 | 1 | 0 |
| **disgust** | 16 | 0 | 150 | 15 | 8 | 4 | 59 | 0 |
| **fearful** | 8 | 0 | 13 | 134 | 19 | 19 | 59 | 0 |
| **happy** | 20 | 0 | 6 | 17 | 178 | 22 | 9 | 0 |
| **neutral** | 0 | 0 | 8 | 1 | 13 | 175 | 19 | 0 |
| **sad** | 1 | 0 | 30 | 16 | 4 | 24 | 177 | 0 |

## With everyday noise

The same test clips with 5 to 30 dB of background noise, and half of them filtered to sound duller.

| | Dataset | Accuracy | Macro-F1 | Calibration error |
| --- | --- | --- | --- | --- |
| Small model (built in) | RAVDESS | 0.461 | 0.445 | 0.082 |
| Speech encoder model (optional) | RAVDESS | 0.703 | 0.691 | 0.064 |
| Small model (built in) | CREMA-D | 0.488 | 0.480 | 0.040 |
| Speech encoder model (optional) | CREMA-D | 0.638 | 0.638 | 0.040 |

## When the model answers

Both datasets, studio and everyday copies together. The app asks the person below 50% confidence.

| Minimum confidence | Small: answered | Small: accuracy | Encoder: answered | Encoder: accuracy |
| --- | --- | --- | --- | --- |
| 0% | 100% | 51% | 100% | 68% |
| 40% | 66% | 60% | 90% | 72% |
| 50% | 44% | 67% | 75% | 76% |
| 60% | 27% | 72% | 60% | 81% |
| 70% | 15% | 79% | 46% | 86% |
| 80% | 7% | 89% | 32% | 90% |

## Trained on one dataset, tested on the other

| | Accuracy | Macro-F1 | Calibration error | Answered at 50% |
| --- | --- | --- | --- | --- |
| Small model (built in), ravdess to crema-d | 0.217 | 0.173 | 0.371 | 63% |
| Small model (built in), crema-d to ravdess | 0.231 | 0.130 | 0.603 | 96% |
| Speech encoder model (optional), ravdess to crema-d | 0.306 | 0.302 | 0.146 | 32% |
| Speech encoder model (optional), crema-d to ravdess | 0.341 | 0.300 | 0.379 | 80% |

## Why the split matters

The same encoder features and simple classifier on RAVDESS:

| Split | Accuracy | Macro-F1 |
| --- | --- | --- |
| New speakers | 0.763 | 0.758 |
| Random clips, as in the notebook | 0.882 | 0.877 |

## Speed

Intel64 Family 6 Model 189 Stepping 1, GenuineIntel, 4 threads. 200 test clips, from file bytes to answer, one at a time. Other programs were running.

| | p50 | p95 |
| --- | --- | --- |
| Small model (built in) | 25 ms | 38 ms |
| Speech encoder model (optional) | 202 ms | 282 ms |
