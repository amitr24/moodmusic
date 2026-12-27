# Results on test speakers

Written by `python -m ml.evaluate`. Do not edit by hand. See [README.md](README.md) for what the numbers mean.

## RAVDESS: 360 clips, 6 new speakers

| | Accuracy | Macro-F1 | 95% interval | Calibration error |
| --- | --- | --- | --- | --- |
| Always the most common label | 0.133 | 0.029 | 0.03 to 0.03 | 0.089 |
| Small model (built in) | 0.519 | 0.518 | 0.43 to 0.60 | 0.055 |
| Speech model (optional) | 0.792 | 0.785 | 0.72 to 0.85 | 0.051 |

Recall for each label:

| | angry | calm | disgust | fearful | happy | neutral | sad | surprise |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Small model (built in) | 0.73 | 0.58 | 0.44 | 0.40 | 0.48 | 0.75 | 0.33 | 0.56 |
| Speech model (optional) | 0.85 | 0.85 | 1.00 | 0.77 | 0.50 | 0.79 | 0.67 | 0.90 |

Confusion matrix for the speech model. Rows are the true label.

| | angry | calm | disgust | fearful | happy | neutral | sad | surprise |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **angry** | 41 | 0 | 0 | 0 | 0 | 0 | 0 | 7 |
| **calm** | 0 | 41 | 0 | 0 | 0 | 5 | 2 | 0 |
| **disgust** | 0 | 0 | 48 | 0 | 0 | 0 | 0 | 0 |
| **fearful** | 0 | 2 | 1 | 37 | 1 | 1 | 5 | 1 |
| **happy** | 0 | 8 | 0 | 1 | 24 | 3 | 2 | 10 |
| **neutral** | 0 | 2 | 0 | 0 | 0 | 19 | 3 | 0 |
| **sad** | 0 | 11 | 2 | 3 | 0 | 0 | 32 | 0 |
| **surprise** | 0 | 0 | 2 | 1 | 2 | 0 | 0 | 43 |

## CREMA-D: 1476 clips, 18 new speakers

| | Accuracy | Macro-F1 | 95% interval | Calibration error |
| --- | --- | --- | --- | --- |
| Always the most common label | 0.171 | 0.049 | 0.05 to 0.05 | 0.004 |
| Small model (built in) | 0.547 | 0.543 | 0.50 to 0.58 | 0.041 |
| Speech model (optional) | 0.791 | 0.792 | 0.76 to 0.83 | 0.026 |
| People, audio only | 0.434 | 0.432 | 0.39 to 0.47 | – |

Recall for each label:

| | angry | disgust | fearful | happy | neutral | sad |
| --- | --- | --- | --- | --- | --- | --- |
| Small model (built in) | 0.62 | 0.46 | 0.37 | 0.54 | 0.48 | 0.79 |
| Speech model (optional) | 0.89 | 0.69 | 0.64 | 0.88 | 0.90 | 0.76 |
| People, audio only | 0.66 | 0.28 | 0.31 | 0.31 | 0.96 | 0.15 |

Confusion matrix for the speech model. Rows are the true label.

| | angry | calm | disgust | fearful | happy | neutral | sad | surprise |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **angry** | 223 | 0 | 12 | 3 | 8 | 6 | 0 | 0 |
| **disgust** | 6 | 0 | 175 | 9 | 9 | 7 | 46 | 0 |
| **fearful** | 7 | 0 | 15 | 162 | 13 | 8 | 47 | 0 |
| **happy** | 3 | 0 | 2 | 14 | 222 | 9 | 2 | 0 |
| **neutral** | 0 | 0 | 6 | 1 | 6 | 194 | 9 | 0 |
| **sad** | 2 | 0 | 28 | 12 | 1 | 17 | 192 | 0 |

## With everyday noise

The same test clips with 5 to 30 dB of background noise, and half of them filtered to sound duller.

| | Dataset | Accuracy | Macro-F1 | Calibration error |
| --- | --- | --- | --- | --- |
| Small model (built in) | RAVDESS | 0.461 | 0.445 | 0.082 |
| Speech model (optional) | RAVDESS | 0.778 | 0.770 | 0.041 |
| Small model (built in) | CREMA-D | 0.488 | 0.480 | 0.040 |
| Speech model (optional) | CREMA-D | 0.768 | 0.769 | 0.026 |

## When the model answers

Both datasets, studio and everyday copies together. The app asks the person below 50% confidence.

| Minimum confidence | Small: answered | Small: accuracy | Speech: answered | Speech: accuracy |
| --- | --- | --- | --- | --- |
| 0% | 100% | 51% | 100% | 78% |
| 40% | 66% | 60% | 97% | 80% |
| 50% | 44% | 67% | 91% | 82% |
| 60% | 27% | 72% | 80% | 85% |
| 70% | 15% | 79% | 71% | 89% |
| 80% | 7% | 89% | 59% | 92% |

## Trained on one dataset, tested on the other

| | Accuracy | Macro-F1 | Calibration error | Answered at 50% |
| --- | --- | --- | --- | --- |
| Small model (built in), ravdess to crema-d | 0.217 | 0.173 | 0.371 | 63% |
| Small model (built in), crema-d to ravdess | 0.231 | 0.130 | 0.603 | 96% |
| Speech model (optional), ravdess to crema-d | 0.336 | 0.437 | 0.329 | 72% |
| Speech model (optional), crema-d to ravdess | 0.504 | 0.458 | 0.255 | 84% |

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
| Small model (built in) | 27 ms | 44 ms |
| Speech model (optional) | 276 ms | 420 ms |
