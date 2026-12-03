# E2.1 ASVspoof 2021 LA cross-dataset: `best_audio_spoof_model_unweighted.pth`

Experiment: `E2.1`
Generated: `2026-12-03T19:03:44.310477+00:00`

## Metric contract

| Split | Attack subset | Operating thresholds | Samples | Balance |
|---|---|---|---:|---|
| `asvspoof2021_la_eval` | A07-A19 | fixed_0.5=0.500000 | 181566 | 18452 / 163114 |

Threshold-free metrics: EER and AUC are computed over all spoof clips against all bonafide clips in the split. They are `n/a` when a split has only one class.

## Aggregate metrics

| Split | EER (threshold-free) | AUC (threshold-free) | Brier | ECE (10 bins) |
|---|---:|---:|---:|---:|
| `asvspoof2021_la_eval` | 25.63% | 0.8211 | 0.0859 | 0.0741 |

## Threshold metrics

| Split | Threshold | Value | Accuracy | Bonafide recall | Spoof recall | FPR | FNR |
|---|---:|---:|---:|---:|---:|---:|---:|
| `asvspoof2021_la_eval` | `fixed_0.5` | 0.500000 | 89.98% | 26.80% | 97.12% | 73.20% | 2.88% |

## Per-attack EER

Per-attack EER uses that attack's spoof clips as positives and all bonafide clips in the split as negatives.

| Split | Attack | n_spoof | n_bonafide | EER | AUC |
|---|---|---:|---:|---:|---:|
| `asvspoof2021_la_eval` | A07 | 12544 | 18452 | 13.62% | 0.9361 |
| `asvspoof2021_la_eval` | A08 | 12565 | 18452 | 18.26% | 0.8946 |
| `asvspoof2021_la_eval` | A09 | 12432 | 18452 | 11.19% | 0.9531 |
| `asvspoof2021_la_eval` | A10 | 12649 | 18452 | 21.87% | 0.8600 |
| `asvspoof2021_la_eval` | A11 | 12572 | 18452 | 17.08% | 0.9059 |
| `asvspoof2021_la_eval` | A12 | 12488 | 18452 | 20.69% | 0.8695 |
| `asvspoof2021_la_eval` | A13 | 12663 | 18452 | 22.55% | 0.8540 |
| `asvspoof2021_la_eval` | A14 | 12558 | 18452 | 19.23% | 0.8901 |
| `asvspoof2021_la_eval` | A15 | 12467 | 18452 | 20.94% | 0.8734 |
| `asvspoof2021_la_eval` | A16 | 12740 | 18452 | 23.47% | 0.8439 |
| `asvspoof2021_la_eval` | A17 | 12516 | 18452 | 48.55% | 0.5375 |
| `asvspoof2021_la_eval` | A18 | 12404 | 18452 | 41.19% | 0.6387 |
| `asvspoof2021_la_eval` | A19 | 12516 | 18452 | 42.90% | 0.6143 |

## Per-speaker metrics

Per-speaker EER uses same-speaker bonafide clips as negatives. Recalls are at the fixed 0.5 threshold.

| Split | Speaker | n_spoof | n_bonafide | Spoof recall@0.5 | Bonafide recall@0.5 | EER |
|---|---|---:|---:|---:|---:|---:|
| `asvspoof2021_la_eval` | LA_0001 | 5257 | 525 | 97.53% | 28.00% | 24.78% |
| `asvspoof2021_la_eval` | LA_0002 | 3864 | 406 | 97.62% | 15.52% | 26.11% |
| `asvspoof2021_la_eval` | LA_0003 | 6055 | 686 | 97.44% | 25.36% | 26.08% |
| `asvspoof2021_la_eval` | LA_0004 | 2912 | 273 | 96.15% | 28.21% | 28.57% |
| `asvspoof2021_la_eval` | LA_0005 | 3885 | 427 | 97.79% | 33.96% | 23.42% |
| `asvspoof2021_la_eval` | LA_0006 | 1267 | 112 | 96.69% | 29.46% | 22.53% |
| `asvspoof2021_la_eval` | LA_0007 | 2604 | 280 | 96.54% | 27.14% | 23.93% |
| `asvspoof2021_la_eval` | LA_0008 | 2877 | 273 | 96.45% | 28.94% | 27.82% |
| `asvspoof2021_la_eval` | LA_0009 | 2254 | 231 | 97.74% | 28.14% | 25.96% |
| `asvspoof2021_la_eval` | LA_0010 | 3031 | 266 | 96.17% | 25.94% | 27.90% |
| `asvspoof2021_la_eval` | LA_0011 | 5201 | 490 | 96.69% | 26.33% | 23.86% |
| `asvspoof2021_la_eval` | LA_0012 | 1211 | 84 | 97.19% | 19.05% | 28.57% |
| `asvspoof2021_la_eval` | LA_0013 | 6097 | 574 | 98.25% | 27.00% | 25.94% |
| `asvspoof2021_la_eval` | LA_0014 | 4921 | 532 | 97.42% | 20.68% | 28.00% |
| `asvspoof2021_la_eval` | LA_0015 | 2457 | 315 | 97.11% | 24.44% | 25.14% |
| `asvspoof2021_la_eval` | LA_0016 | 2821 | 336 | 96.63% | 31.55% | 28.32% |
| `asvspoof2021_la_eval` | LA_0017 | 2828 | 266 | 96.82% | 27.07% | 25.18% |
| `asvspoof2021_la_eval` | LA_0018 | 6580 | 714 | 97.36% | 27.31% | 25.07% |
| `asvspoof2021_la_eval` | LA_0019 | 2884 | 301 | 97.16% | 20.27% | 24.92% |
| `asvspoof2021_la_eval` | LA_0020 | 2023 | 231 | 97.13% | 21.65% | 25.96% |
| `asvspoof2021_la_eval` | LA_0021 | 5145 | 490 | 98.02% | 34.29% | 21.42% |
| `asvspoof2021_la_eval` | LA_0022 | 2793 | 245 | 97.14% | 32.65% | 22.05% |
| `asvspoof2021_la_eval` | LA_0023 | 4634 | 434 | 97.30% | 26.50% | 24.14% |
| `asvspoof2021_la_eval` | LA_0024 | 2184 | 259 | 97.21% | 29.73% | 21.71% |
| `asvspoof2021_la_eval` | LA_0025 | 1323 | 112 | 97.58% | 32.14% | 18.75% |
| `asvspoof2021_la_eval` | LA_0026 | 4998 | 504 | 96.92% | 24.60% | 27.21% |
| `asvspoof2021_la_eval` | LA_0027 | 2247 | 252 | 96.48% | 31.35% | 27.04% |
| `asvspoof2021_la_eval` | LA_0028 | 4557 | 497 | 97.54% | 32.39% | 20.93% |
| `asvspoof2021_la_eval` | LA_0029 | 2919 | 301 | 97.60% | 29.57% | 24.91% |
| `asvspoof2021_la_eval` | LA_0030 | 1960 | 252 | 96.53% | 23.41% | 27.39% |
| `asvspoof2021_la_eval` | LA_0031 | 2002 | 217 | 96.15% | 30.41% | 21.67% |
| `asvspoof2021_la_eval` | LA_0032 | 5187 | 490 | 95.55% | 25.31% | 27.50% |
| `asvspoof2021_la_eval` | LA_0033 | 2786 | 287 | 96.77% | 25.78% | 32.04% |
| `asvspoof2021_la_eval` | LA_0034 | 2835 | 273 | 96.51% | 28.57% | 27.78% |
| `asvspoof2021_la_eval` | LA_0035 | 1309 | 126 | 95.95% | 27.78% | 28.42% |
| `asvspoof2021_la_eval` | LA_0036 | 4578 | 448 | 97.58% | 28.12% | 23.63% |
| `asvspoof2021_la_eval` | LA_0037 | 2226 | 259 | 97.93% | 29.34% | 24.62% |
| `asvspoof2021_la_eval` | LA_0038 | 812 | 63 | 97.78% | 14.29% | 26.79% |
| `asvspoof2021_la_eval` | LA_0039 | 4025 | 497 | 95.93% | 30.38% | 26.56% |
| `asvspoof2021_la_eval` | LA_0040 | 3913 | 448 | 97.80% | 15.85% | 30.55% |
| `asvspoof2021_la_eval` | LA_0041 | 2779 | 266 | 96.40% | 19.17% | 27.06% |
| `asvspoof2021_la_eval` | LA_0042 | 2933 | 280 | 96.05% | 23.21% | 25.71% |
| `asvspoof2021_la_eval` | LA_0043 | 4312 | 490 | 97.45% | 22.04% | 27.96% |
| `asvspoof2021_la_eval` | LA_0044 | 5208 | 504 | 97.52% | 19.44% | 29.34% |
| `asvspoof2021_la_eval` | LA_0045 | 2912 | 315 | 96.53% | 33.65% | 23.18% |
| `asvspoof2021_la_eval` | LA_0046 | 5971 | 672 | 97.69% | 31.40% | 24.70% |
| `asvspoof2021_la_eval` | LA_0047 | 2961 | 273 | 96.56% | 28.57% | 26.37% |
| `asvspoof2021_la_eval` | LA_0048 | 2576 | 287 | 97.90% | 32.06% | 23.69% |
| `asvspoof2021_la_eval` | LA_0049 | 0 | 98 | n/a | 29.59% | n/a |
| `asvspoof2021_la_eval` | LA_0050 | 0 | 77 | n/a | 24.68% | n/a |
| `asvspoof2021_la_eval` | LA_0051 | 0 | 112 | n/a | 22.32% | n/a |
| `asvspoof2021_la_eval` | LA_0052 | 0 | 56 | n/a | 37.50% | n/a |
| `asvspoof2021_la_eval` | LA_0053 | 0 | 98 | n/a | 32.65% | n/a |
| `asvspoof2021_la_eval` | LA_0054 | 0 | 63 | n/a | 28.57% | n/a |
| `asvspoof2021_la_eval` | LA_0055 | 0 | 91 | n/a | 20.88% | n/a |
| `asvspoof2021_la_eval` | LA_0056 | 0 | 98 | n/a | 29.59% | n/a |
| `asvspoof2021_la_eval` | LA_0057 | 0 | 56 | n/a | 21.43% | n/a |
| `asvspoof2021_la_eval` | LA_0058 | 0 | 98 | n/a | 35.71% | n/a |
| `asvspoof2021_la_eval` | LA_0059 | 0 | 77 | n/a | 18.18% | n/a |
| `asvspoof2021_la_eval` | LA_0060 | 0 | 77 | n/a | 29.87% | n/a |
| `asvspoof2021_la_eval` | LA_0061 | 0 | 70 | n/a | 27.14% | n/a |
| `asvspoof2021_la_eval` | LA_0063 | 0 | 84 | n/a | 29.76% | n/a |
| `asvspoof2021_la_eval` | LA_0064 | 0 | 91 | n/a | 20.88% | n/a |
| `asvspoof2021_la_eval` | LA_0065 | 0 | 77 | n/a | 27.27% | n/a |
| `asvspoof2021_la_eval` | LA_0066 | 0 | 98 | n/a | 33.67% | n/a |
| `asvspoof2021_la_eval` | LA_0067 | 0 | 91 | n/a | 28.57% | n/a |
| `asvspoof2021_la_eval` | LA_0068 | 0 | 77 | n/a | 25.97% | n/a |

## Checkpoint

- Path: `Models/Iteration1/best_audio_spoof_model_unweighted.pth`
- SHA-256: `abf8d9c9169d363bf9e9076b61689056a78d814c95de9634aea9acf96afc54d8`
- Parameters: 11242305 total (11176512 backbone, 65793 head)
- State-dict keys: 124 (124 remapped)
- Missing keys: none
- Unexpected keys: none
- Head state SHA-256: `de07fcb49e82ce28add233e10753f8885bfb1a11e0177cb8b89bcb6fc11685d4`
- Final head bias: -0.2342
- Batch-norm steps: [4095]

## Provenance

- **asvspoof2021_la_eval**: {'dataset': 'external manifest', 'split': 'asvspoof2021_la_eval', 'source': 'audio', 'manifest_path': 'manifests/e2_1_asvspoof2021_la.csv', 'manifest_sha256': '8bce8fc086f9120816cd5cb871e9176d6d80300f4cedaf78a0621c12946fb447', 'manifest_base_dir': '.', 'manifest_rows': 181566}

## Environment and command

- Git commit: `5b38815c8e248f94ea1db739bb594706e7b93f79` (dirty: True)
- Device: `cuda` (NVIDIA GeForce RTX 3050 Laptop GPU)
- Python / torch / torchvision: 3.14.8 / 2.15.0+cu132 / 0.29.2+cu132
- Batch size / workers: 64 / 4

```bash
'/home/toastu/Research/Spoof Detection/.venv/bin/python' -m spoof_detection.evaluate --checkpoint Models/Iteration1/best_audio_spoof_model_unweighted.pth --checkpoint Models/Iteration1/best_audio_spoof_model_weighted.pth --manifest manifests/e2_1_asvspoof2021_la.csv --source audio --split-name asvspoof2021_la_eval --output-root reports/phase2/e2_1_cross_dataset/runs/asvspoof2021_la --experiment-id E2.1 --title 'E2.1 ASVspoof 2021 LA cross-dataset'
```

## Caveats

- Scores are uncalibrated; Brier and ECE are diagnostics, not evidence of calibrated probabilities.
- EER uses the ASVspoof DET-curve convention (spoof is positive). Per-attack EER reuses all bonafide clips as negatives; per-speaker EER uses same-speaker bonafides.
- Only the dev EER threshold is selected on data. The `dev_eer` threshold in an eval report is transferred from dev and is never selected on eval. Other EER thresholds are descriptive points on the DET curve, not operating thresholds.
- Minimum t-DCF and confidence intervals are not reported in E0.2.
