# E2.1 In-the-Wild cross-dataset: `best_audio_spoof_model_weighted.pth`

Experiment: `E2.1`
Generated: `2026-12-04T22:40:05.406990+00:00`

## Metric contract

| Split | Attack subset | Operating thresholds | Samples | Balance |
|---|---|---|---:|---|
| `in_the_wild` | unknown | fixed_0.5=0.500000 | 31779 | 19963 / 11816 |

Threshold-free metrics: EER and AUC are computed over all spoof clips against all bonafide clips in the split. They are `n/a` when a split has only one class.

## Aggregate metrics

| Split | EER (threshold-free) | AUC (threshold-free) | Brier | ECE (10 bins) |
|---|---:|---:|---:|---:|
| `in_the_wild` | 45.31% | 0.5649 | 0.4580 | 0.4439 |

## Threshold metrics

| Split | Threshold | Value | Accuracy | Bonafide recall | Spoof recall | FPR | FNR |
|---|---:|---:|---:|---:|---:|---:|---:|
| `in_the_wild` | `fixed_0.5` | 0.500000 | 42.45% | 17.04% | 85.37% | 82.96% | 14.63% |

## Per-attack EER

Per-attack EER uses that attack's spoof clips as positives and all bonafide clips in the split as negatives.

| Split | Attack | n_spoof | n_bonafide | EER | AUC |
|---|---|---:|---:|---:|---:|
| `in_the_wild` | none | 0 | 0 | n/a | n/a |

## Per-speaker metrics

Per-speaker EER uses same-speaker bonafide clips as negatives. Recalls are at the fixed 0.5 threshold.

| Split | Speaker | n_spoof | n_bonafide | Spoof recall@0.5 | Bonafide recall@0.5 | EER |
|---|---|---:|---:|---:|---:|---:|
| `in_the_wild` | 2Pac | 101 | 59 | 100.00% | 1.69% | 35.62% |
| `in_the_wild` | Adam Driver | 137 | 80 | 94.89% | 6.25% | 52.53% |
| `in_the_wild` | Alan Watts | 292 | 86 | 70.55% | 13.95% | 60.71% |
| `in_the_wild` | Alec Guinness | 1718 | 1907 | 88.36% | 8.39% | 51.17% |
| `in_the_wild` | Alexandria Ocasio-Cortez | 100 | 290 | 99.00% | 10.34% | 31.02% |
| `in_the_wild` | Arnold Schwarzenegger | 108 | 243 | 77.78% | 18.11% | 54.68% |
| `in_the_wild` | Ayn Rand | 1104 | 1389 | 84.33% | 36.50% | 38.39% |
| `in_the_wild` | Barack Obama | 334 | 3302 | 73.65% | 25.41% | 45.81% |
| `in_the_wild` | Bernie Sanders | 1254 | 1623 | 72.17% | 10.97% | 61.24% |
| `in_the_wild` | Bill Burr | 57 | 144 | 100.00% | 6.94% | 26.01% |
| `in_the_wild` | Bill Clinton | 703 | 1129 | 93.46% | 13.29% | 39.13% |
| `in_the_wild` | Billie Eilish | 5 | 9 | 80.00% | 0.00% | 42.22% |
| `in_the_wild` | Bob Ross | 48 | 60 | 87.50% | 3.33% | 71.25% |
| `in_the_wild` | Boris Johnson | 86 | 209 | 97.67% | 39.71% | 16.27% |
| `in_the_wild` | Calvin Coolidge | 15 | 58 | 100.00% | 15.52% | 13.56% |
| `in_the_wild` | Christopher Hitchens | 541 | 798 | 75.79% | 7.52% | 65.64% |
| `in_the_wild` | Dave Chappelle | 9 | 13 | 100.00% | 23.08% | 45.30% |
| `in_the_wild` | Donald Trump | 155 | 3268 | 92.26% | 16.46% | 39.35% |
| `in_the_wild` | Dwight Eisenhower | 63 | 205 | 95.24% | 26.34% | 19.04% |
| `in_the_wild` | FDR | 163 | 308 | 93.87% | 6.49% | 46.53% |
| `in_the_wild` | Frank Sinatra | 38 | 17 | 94.74% | 0.00% | 52.79% |
| `in_the_wild` | George Carlin | 84 | 164 | 92.86% | 18.29% | 39.16% |
| `in_the_wild` | George W. Bush | 175 | 55 | 77.71% | 9.09% | 63.53% |
| `in_the_wild` | Gilbert Gottfried | 127 | 81 | 97.64% | 14.81% | 29.38% |
| `in_the_wild` | Harry Truman | 16 | 47 | 100.00% | 40.43% | 20.01% |
| `in_the_wild` | JFK | 273 | 396 | 75.82% | 16.16% | 47.24% |
| `in_the_wild` | Jeff Goldblum | 4 | 56 | 100.00% | 10.71% | 27.68% |
| `in_the_wild` | Jerry Seinfeld | 43 | 8 | 95.35% | 0.00% | 36.19% |
| `in_the_wild` | Jimmy Carter | 11 | 16 | 90.91% | 25.00% | 26.14% |
| `in_the_wild` | John Cleese | 70 | 59 | 84.29% | 30.51% | 47.30% |
| `in_the_wild` | Kamala Harris | 4 | 25 | 100.00% | 0.00% | 26.50% |
| `in_the_wild` | Kanye West | 79 | 75 | 100.00% | 18.67% | 13.63% |
| `in_the_wild` | Louis C.K. | 57 | 9 | 89.47% | 22.22% | 44.15% |
| `in_the_wild` | Louis Farrakhan | 108 | 302 | 100.00% | 37.09% | 6.55% |
| `in_the_wild` | Lyndon Johnson | 12 | 95 | 83.33% | 22.11% | 34.56% |
| `in_the_wild` | Malcolm X | 46 | 130 | 67.39% | 3.85% | 63.44% |
| `in_the_wild` | Mark Zuckerberg | 261 | 321 | 88.51% | 2.80% | 54.46% |
| `in_the_wild` | Martin Luther King | 283 | 516 | 91.52% | 4.84% | 53.33% |
| `in_the_wild` | Milton Friedman | 300 | 289 | 95.33% | 14.53% | 32.60% |
| `in_the_wild` | Mitch Hedberg | 28 | 3 | 92.86% | 0.00% | 67.26% |
| `in_the_wild` | Mr. Rogers | 96 | 34 | 81.25% | 14.71% | 50.00% |
| `in_the_wild` | Nelson Mandela | 284 | 97 | 91.55% | 4.12% | 49.57% |
| `in_the_wild` | Nick Offerman | 11 | 158 | 100.00% | 16.46% | 37.80% |
| `in_the_wild` | Norm MacDonald | 93 | 36 | 61.29% | 22.22% | 55.73% |
| `in_the_wild` | Orson Welles | 176 | 26 | 88.64% | 19.23% | 41.89% |
| `in_the_wild` | Queen Elizabeth II | 359 | 105 | 83.01% | 10.48% | 53.55% |
| `in_the_wild` | Richard Nixon | 126 | 233 | 81.75% | 19.31% | 44.54% |
| `in_the_wild` | Robert Kardashian | 40 | 103 | 90.00% | 22.33% | 39.90% |
| `in_the_wild` | Ronald Reagan | 916 | 620 | 85.04% | 16.45% | 45.18% |
| `in_the_wild` | Scarlett Johansson | 42 | 31 | 73.81% | 22.58% | 41.21% |
| `in_the_wild` | The Notorious B.I.G. | 315 | 14 | 99.68% | 28.57% | 14.92% |
| `in_the_wild` | Tucker Carlson | 67 | 33 | 97.01% | 6.06% | 30.82% |
| `in_the_wild` | William F. Buckley | 22 | 4 | 86.36% | 25.00% | 50.00% |
| `in_the_wild` | Winston Churchill | 257 | 625 | 89.49% | 10.56% | 46.71% |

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

- **in_the_wild**: {'dataset': 'external manifest', 'split': 'in_the_wild', 'source': 'audio', 'manifest_path': 'manifests/e2_1_in_the_wild.csv', 'manifest_sha256': '643c2664624941f05b4a5248aad983aeb86075d4073ab5c4cad60a421e90ff56', 'manifest_base_dir': '.', 'manifest_rows': 31779}

## Environment and command

- Git commit: `4504aed1025a9b41ffe16a938a324e96d3f9e364` (dirty: True)
- Device: `cuda` (NVIDIA GeForce RTX 3050 Laptop GPU)
- Python / torch / torchvision: 3.14.8 / 2.15.0+cu132 / 0.29.2+cu132
- Batch size / workers: 64 / 4

```bash
'/home/toastu/Research/Spoof Detection/.venv/bin/python' -m spoof_detection.evaluate --checkpoint Models/Iteration1/best_audio_spoof_model_unweighted.pth --checkpoint Models/Iteration1/best_audio_spoof_model_weighted.pth --manifest manifests/e2_1_in_the_wild.csv --source audio --split-name in_the_wild --output-root reports/phase2/e2_1_cross_dataset/runs/in_the_wild --experiment-id E2.1 --title 'E2.1 In-the-Wild cross-dataset'
```

## Caveats

- Scores are uncalibrated; Brier and ECE are diagnostics, not evidence of calibrated probabilities.
- EER uses the ASVspoof DET-curve convention (spoof is positive). Per-attack EER reuses all bonafide clips as negatives; per-speaker EER uses same-speaker bonafides.
- Only the dev EER threshold is selected on data. The `dev_eer` threshold in an eval report is transferred from dev and is never selected on eval. Other EER thresholds are descriptive points on the DET curve, not operating thresholds.
- Minimum t-DCF and confidence intervals are not reported in E0.2.
