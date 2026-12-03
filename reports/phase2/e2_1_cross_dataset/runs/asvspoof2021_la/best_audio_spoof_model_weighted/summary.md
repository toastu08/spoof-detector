# E2.1 ASVspoof 2021 LA cross-dataset: `best_audio_spoof_model_weighted.pth`

Experiment: `E2.1`
Generated: `2026-12-03T20:51:59.345025+00:00`

## Metric contract

| Split | Attack subset | Operating thresholds | Samples | Balance |
|---|---|---|---:|---|
| `asvspoof2021_la_eval` | A07-A19 | fixed_0.5=0.500000 | 181566 | 18452 / 163114 |

Threshold-free metrics: EER and AUC are computed over all spoof clips against all bonafide clips in the split. They are `n/a` when a split has only one class.

## Aggregate metrics

| Split | EER (threshold-free) | AUC (threshold-free) | Brier | ECE (10 bins) |
|---|---:|---:|---:|---:|
| `asvspoof2021_la_eval` | 25.18% | 0.8248 | 0.0892 | 0.0795 |

## Threshold metrics

| Split | Threshold | Value | Accuracy | Bonafide recall | Spoof recall | FPR | FNR |
|---|---:|---:|---:|---:|---:|---:|---:|
| `asvspoof2021_la_eval` | `fixed_0.5` | 0.500000 | 89.23% | 31.57% | 95.76% | 68.43% | 4.24% |

## Per-attack EER

Per-attack EER uses that attack's spoof clips as positives and all bonafide clips in the split as negatives.

| Split | Attack | n_spoof | n_bonafide | EER | AUC |
|---|---|---:|---:|---:|---:|
| `asvspoof2021_la_eval` | A07 | 12544 | 18452 | 13.20% | 0.9387 |
| `asvspoof2021_la_eval` | A08 | 12565 | 18452 | 18.68% | 0.8926 |
| `asvspoof2021_la_eval` | A09 | 12432 | 18452 | 10.90% | 0.9557 |
| `asvspoof2021_la_eval` | A10 | 12649 | 18452 | 20.59% | 0.8726 |
| `asvspoof2021_la_eval` | A11 | 12572 | 18452 | 16.72% | 0.9115 |
| `asvspoof2021_la_eval` | A12 | 12488 | 18452 | 19.95% | 0.8797 |
| `asvspoof2021_la_eval` | A13 | 12663 | 18452 | 22.86% | 0.8507 |
| `asvspoof2021_la_eval` | A14 | 12558 | 18452 | 18.64% | 0.8958 |
| `asvspoof2021_la_eval` | A15 | 12467 | 18452 | 20.16% | 0.8812 |
| `asvspoof2021_la_eval` | A16 | 12740 | 18452 | 22.42% | 0.8552 |
| `asvspoof2021_la_eval` | A17 | 12516 | 18452 | 48.11% | 0.5448 |
| `asvspoof2021_la_eval` | A18 | 12404 | 18452 | 42.82% | 0.6227 |
| `asvspoof2021_la_eval` | A19 | 12516 | 18452 | 42.69% | 0.6183 |

## Per-speaker metrics

Per-speaker EER uses same-speaker bonafide clips as negatives. Recalls are at the fixed 0.5 threshold.

| Split | Speaker | n_spoof | n_bonafide | Spoof recall@0.5 | Bonafide recall@0.5 | EER |
|---|---|---:|---:|---:|---:|---:|
| `asvspoof2021_la_eval` | LA_0001 | 5257 | 525 | 96.71% | 30.86% | 24.19% |
| `asvspoof2021_la_eval` | LA_0002 | 3864 | 406 | 96.43% | 21.92% | 25.14% |
| `asvspoof2021_la_eval` | LA_0003 | 6055 | 686 | 96.42% | 30.76% | 24.04% |
| `asvspoof2021_la_eval` | LA_0004 | 2912 | 273 | 94.92% | 33.33% | 28.49% |
| `asvspoof2021_la_eval` | LA_0005 | 3885 | 427 | 96.24% | 36.07% | 22.96% |
| `asvspoof2021_la_eval` | LA_0006 | 1267 | 112 | 95.66% | 34.82% | 23.21% |
| `asvspoof2021_la_eval` | LA_0007 | 2604 | 280 | 95.51% | 32.86% | 23.93% |
| `asvspoof2021_la_eval` | LA_0008 | 2877 | 273 | 94.99% | 32.97% | 28.57% |
| `asvspoof2021_la_eval` | LA_0009 | 2254 | 231 | 96.10% | 30.74% | 26.84% |
| `asvspoof2021_la_eval` | LA_0010 | 3031 | 266 | 94.19% | 34.21% | 24.84% |
| `asvspoof2021_la_eval` | LA_0011 | 5201 | 490 | 95.14% | 31.22% | 24.26% |
| `asvspoof2021_la_eval` | LA_0012 | 1211 | 84 | 95.62% | 32.14% | 27.36% |
| `asvspoof2021_la_eval` | LA_0013 | 6097 | 574 | 96.95% | 30.31% | 25.44% |
| `asvspoof2021_la_eval` | LA_0014 | 4921 | 532 | 96.06% | 28.20% | 25.75% |
| `asvspoof2021_la_eval` | LA_0015 | 2457 | 315 | 95.85% | 32.70% | 25.72% |
| `asvspoof2021_la_eval` | LA_0016 | 2821 | 336 | 95.43% | 35.71% | 29.15% |
| `asvspoof2021_la_eval` | LA_0017 | 2828 | 266 | 95.62% | 31.95% | 22.56% |
| `asvspoof2021_la_eval` | LA_0018 | 6580 | 714 | 96.43% | 29.27% | 24.63% |
| `asvspoof2021_la_eval` | LA_0019 | 2884 | 301 | 95.18% | 29.57% | 22.26% |
| `asvspoof2021_la_eval` | LA_0020 | 2023 | 231 | 95.16% | 27.27% | 25.11% |
| `asvspoof2021_la_eval` | LA_0021 | 5145 | 490 | 97.05% | 37.96% | 22.25% |
| `asvspoof2021_la_eval` | LA_0022 | 2793 | 245 | 95.20% | 36.33% | 22.92% |
| `asvspoof2021_la_eval` | LA_0023 | 4634 | 434 | 96.25% | 28.80% | 24.83% |
| `asvspoof2021_la_eval` | LA_0024 | 2184 | 259 | 95.42% | 33.59% | 24.34% |
| `asvspoof2021_la_eval` | LA_0025 | 1323 | 112 | 96.45% | 40.18% | 21.33% |
| `asvspoof2021_la_eval` | LA_0026 | 4998 | 504 | 95.82% | 28.77% | 27.39% |
| `asvspoof2021_la_eval` | LA_0027 | 2247 | 252 | 95.24% | 34.92% | 27.71% |
| `asvspoof2021_la_eval` | LA_0028 | 4557 | 497 | 96.16% | 36.42% | 21.71% |
| `asvspoof2021_la_eval` | LA_0029 | 2919 | 301 | 96.44% | 34.22% | 25.59% |
| `asvspoof2021_la_eval` | LA_0030 | 1960 | 252 | 95.36% | 25.40% | 26.58% |
| `asvspoof2021_la_eval` | LA_0031 | 2002 | 217 | 94.66% | 34.56% | 22.22% |
| `asvspoof2021_la_eval` | LA_0032 | 5187 | 490 | 94.27% | 30.00% | 27.76% |
| `asvspoof2021_la_eval` | LA_0033 | 2786 | 287 | 95.33% | 29.62% | 31.01% |
| `asvspoof2021_la_eval` | LA_0034 | 2835 | 273 | 94.92% | 35.53% | 26.70% |
| `asvspoof2021_la_eval` | LA_0035 | 1309 | 126 | 94.42% | 30.95% | 27.79% |
| `asvspoof2021_la_eval` | LA_0036 | 4578 | 448 | 96.29% | 30.80% | 24.33% |
| `asvspoof2021_la_eval` | LA_0037 | 2226 | 259 | 96.45% | 38.61% | 22.78% |
| `asvspoof2021_la_eval` | LA_0038 | 812 | 63 | 95.94% | 15.87% | 26.73% |
| `asvspoof2021_la_eval` | LA_0039 | 4025 | 497 | 94.14% | 35.01% | 25.96% |
| `asvspoof2021_la_eval` | LA_0040 | 3913 | 448 | 95.91% | 22.10% | 30.36% |
| `asvspoof2021_la_eval` | LA_0041 | 2779 | 266 | 95.00% | 25.19% | 26.31% |
| `asvspoof2021_la_eval` | LA_0042 | 2933 | 280 | 94.68% | 27.86% | 24.37% |
| `asvspoof2021_la_eval` | LA_0043 | 4312 | 490 | 95.71% | 27.96% | 27.34% |
| `asvspoof2021_la_eval` | LA_0044 | 5208 | 504 | 95.99% | 25.99% | 29.34% |
| `asvspoof2021_la_eval` | LA_0045 | 2912 | 315 | 94.61% | 38.73% | 23.49% |
| `asvspoof2021_la_eval` | LA_0046 | 5971 | 672 | 96.67% | 33.93% | 23.06% |
| `asvspoof2021_la_eval` | LA_0047 | 2961 | 273 | 94.77% | 32.23% | 26.09% |
| `asvspoof2021_la_eval` | LA_0048 | 2576 | 287 | 96.74% | 37.28% | 22.02% |
| `asvspoof2021_la_eval` | LA_0049 | 0 | 98 | n/a | 33.67% | n/a |
| `asvspoof2021_la_eval` | LA_0050 | 0 | 77 | n/a | 27.27% | n/a |
| `asvspoof2021_la_eval` | LA_0051 | 0 | 112 | n/a | 28.57% | n/a |
| `asvspoof2021_la_eval` | LA_0052 | 0 | 56 | n/a | 41.07% | n/a |
| `asvspoof2021_la_eval` | LA_0053 | 0 | 98 | n/a | 39.80% | n/a |
| `asvspoof2021_la_eval` | LA_0054 | 0 | 63 | n/a | 36.51% | n/a |
| `asvspoof2021_la_eval` | LA_0055 | 0 | 91 | n/a | 28.57% | n/a |
| `asvspoof2021_la_eval` | LA_0056 | 0 | 98 | n/a | 35.71% | n/a |
| `asvspoof2021_la_eval` | LA_0057 | 0 | 56 | n/a | 33.93% | n/a |
| `asvspoof2021_la_eval` | LA_0058 | 0 | 98 | n/a | 40.82% | n/a |
| `asvspoof2021_la_eval` | LA_0059 | 0 | 77 | n/a | 23.38% | n/a |
| `asvspoof2021_la_eval` | LA_0060 | 0 | 77 | n/a | 36.36% | n/a |
| `asvspoof2021_la_eval` | LA_0061 | 0 | 70 | n/a | 34.29% | n/a |
| `asvspoof2021_la_eval` | LA_0063 | 0 | 84 | n/a | 35.71% | n/a |
| `asvspoof2021_la_eval` | LA_0064 | 0 | 91 | n/a | 26.37% | n/a |
| `asvspoof2021_la_eval` | LA_0065 | 0 | 77 | n/a | 27.27% | n/a |
| `asvspoof2021_la_eval` | LA_0066 | 0 | 98 | n/a | 35.71% | n/a |
| `asvspoof2021_la_eval` | LA_0067 | 0 | 91 | n/a | 36.26% | n/a |
| `asvspoof2021_la_eval` | LA_0068 | 0 | 77 | n/a | 29.87% | n/a |

## Checkpoint

- Path: `Models/Iteration1/best_audio_spoof_model_weighted.pth`
- SHA-256: `214e2c813c4f48602ddf124590daf20a008f18385a5339029736a6c16837eb93`
- Parameters: 11242305 total (11176512 backbone, 65793 head)
- State-dict keys: 124 (124 remapped)
- Missing keys: none
- Unexpected keys: none
- Head state SHA-256: `48c383336ddd257763adbbf00c94bd0a9047f4597375b7dfa3f683cf9422382a`
- Final head bias: -0.5001
- Batch-norm steps: [6930]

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
