# E2.1 In-the-Wild cross-dataset: `best_audio_spoof_model_unweighted.pth`

Experiment: `E2.1`
Generated: `2026-12-04T22:22:27.587214+00:00`

## Metric contract

| Split | Attack subset | Operating thresholds | Samples | Balance |
|---|---|---|---:|---|
| `in_the_wild` | unknown | fixed_0.5=0.500000 | 31779 | 19963 / 11816 |

Threshold-free metrics: EER and AUC are computed over all spoof clips against all bonafide clips in the split. They are `n/a` when a split has only one class.

## Aggregate metrics

| Split | EER (threshold-free) | AUC (threshold-free) | Brier | ECE (10 bins) |
|---|---:|---:|---:|---:|
| `in_the_wild` | 47.60% | 0.5384 | 0.5204 | 0.5132 |

## Threshold metrics

| Split | Threshold | Value | Accuracy | Bonafide recall | Spoof recall | FPR | FNR |
|---|---:|---:|---:|---:|---:|---:|---:|
| `in_the_wild` | `fixed_0.5` | 0.500000 | 39.15% | 7.34% | 92.88% | 92.66% | 7.12% |

## Per-attack EER

Per-attack EER uses that attack's spoof clips as positives and all bonafide clips in the split as negatives.

| Split | Attack | n_spoof | n_bonafide | EER | AUC |
|---|---|---:|---:|---:|---:|
| `in_the_wild` | none | 0 | 0 | n/a | n/a |

## Per-speaker metrics

Per-speaker EER uses same-speaker bonafide clips as negatives. Recalls are at the fixed 0.5 threshold.

| Split | Speaker | n_spoof | n_bonafide | Spoof recall@0.5 | Bonafide recall@0.5 | EER |
|---|---|---:|---:|---:|---:|---:|
| `in_the_wild` | 2Pac | 101 | 59 | 100.00% | 0.00% | 38.80% |
| `in_the_wild` | Adam Driver | 137 | 80 | 99.27% | 1.25% | 48.83% |
| `in_the_wild` | Alan Watts | 292 | 86 | 88.70% | 8.14% | 61.46% |
| `in_the_wild` | Alec Guinness | 1718 | 1907 | 95.40% | 3.72% | 51.39% |
| `in_the_wild` | Alexandria Ocasio-Cortez | 100 | 290 | 99.00% | 6.55% | 35.09% |
| `in_the_wild` | Arnold Schwarzenegger | 108 | 243 | 93.52% | 4.12% | 59.26% |
| `in_the_wild` | Ayn Rand | 1104 | 1389 | 92.75% | 18.14% | 36.50% |
| `in_the_wild` | Barack Obama | 334 | 3302 | 87.13% | 11.96% | 48.18% |
| `in_the_wild` | Bernie Sanders | 1254 | 1623 | 82.14% | 4.31% | 67.64% |
| `in_the_wild` | Bill Burr | 57 | 144 | 100.00% | 3.47% | 27.92% |
| `in_the_wild` | Bill Clinton | 703 | 1129 | 97.58% | 4.43% | 41.81% |
| `in_the_wild` | Billie Eilish | 5 | 9 | 100.00% | 0.00% | 57.78% |
| `in_the_wild` | Bob Ross | 48 | 60 | 97.92% | 0.00% | 68.54% |
| `in_the_wild` | Boris Johnson | 86 | 209 | 100.00% | 22.01% | 16.27% |
| `in_the_wild` | Calvin Coolidge | 15 | 58 | 100.00% | 1.72% | 13.56% |
| `in_the_wild` | Christopher Hitchens | 541 | 798 | 88.91% | 2.13% | 67.13% |
| `in_the_wild` | Dave Chappelle | 9 | 13 | 100.00% | 7.69% | 45.30% |
| `in_the_wild` | Donald Trump | 155 | 3268 | 96.77% | 6.55% | 40.64% |
| `in_the_wild` | Dwight Eisenhower | 63 | 205 | 96.83% | 13.17% | 21.84% |
| `in_the_wild` | FDR | 163 | 308 | 96.32% | 1.95% | 48.42% |
| `in_the_wild` | Frank Sinatra | 38 | 17 | 97.37% | 0.00% | 65.25% |
| `in_the_wild` | George Carlin | 84 | 164 | 96.43% | 9.15% | 41.87% |
| `in_the_wild` | George W. Bush | 175 | 55 | 91.43% | 3.64% | 63.53% |
| `in_the_wild` | Gilbert Gottfried | 127 | 81 | 100.00% | 4.94% | 30.79% |
| `in_the_wild` | Harry Truman | 16 | 47 | 100.00% | 19.15% | 25.27% |
| `in_the_wild` | JFK | 273 | 396 | 90.48% | 7.32% | 49.04% |
| `in_the_wild` | Jeff Goldblum | 4 | 56 | 100.00% | 1.79% | 25.00% |
| `in_the_wild` | Jerry Seinfeld | 43 | 8 | 97.67% | 0.00% | 35.03% |
| `in_the_wild` | Jimmy Carter | 11 | 16 | 90.91% | 6.25% | 29.26% |
| `in_the_wild` | John Cleese | 70 | 59 | 92.86% | 13.56% | 45.74% |
| `in_the_wild` | Kamala Harris | 4 | 25 | 100.00% | 0.00% | 26.50% |
| `in_the_wild` | Kanye West | 79 | 75 | 100.00% | 1.33% | 16.23% |
| `in_the_wild` | Louis C.K. | 57 | 9 | 92.98% | 0.00% | 44.15% |
| `in_the_wild` | Louis Farrakhan | 108 | 302 | 100.00% | 19.87% | 6.55% |
| `in_the_wild` | Lyndon Johnson | 12 | 95 | 83.33% | 9.47% | 40.83% |
| `in_the_wild` | Malcolm X | 46 | 130 | 82.61% | 0.00% | 67.54% |
| `in_the_wild` | Mark Zuckerberg | 261 | 321 | 95.02% | 0.93% | 55.50% |
| `in_the_wild` | Martin Luther King | 283 | 516 | 98.23% | 0.78% | 50.56% |
| `in_the_wild` | Milton Friedman | 300 | 289 | 98.33% | 5.88% | 33.62% |
| `in_the_wild` | Mitch Hedberg | 28 | 3 | 96.43% | 0.00% | 67.26% |
| `in_the_wild` | Mr. Rogers | 96 | 34 | 90.62% | 8.82% | 59.10% |
| `in_the_wild` | Nelson Mandela | 284 | 97 | 97.18% | 0.00% | 46.44% |
| `in_the_wild` | Nick Offerman | 11 | 158 | 100.00% | 8.23% | 46.78% |
| `in_the_wild` | Norm MacDonald | 93 | 36 | 76.34% | 11.11% | 60.66% |
| `in_the_wild` | Orson Welles | 176 | 26 | 94.89% | 11.54% | 41.61% |
| `in_the_wild` | Queen Elizabeth II | 359 | 105 | 91.09% | 4.76% | 53.55% |
| `in_the_wild` | Richard Nixon | 126 | 233 | 92.86% | 3.86% | 45.98% |
| `in_the_wild` | Robert Kardashian | 40 | 103 | 95.00% | 9.71% | 37.68% |
| `in_the_wild` | Ronald Reagan | 916 | 620 | 90.94% | 5.65% | 53.71% |
| `in_the_wild` | Scarlett Johansson | 42 | 31 | 83.33% | 22.58% | 48.00% |
| `in_the_wild` | The Notorious B.I.G. | 315 | 14 | 100.00% | 7.14% | 21.35% |
| `in_the_wild` | Tucker Carlson | 67 | 33 | 98.51% | 3.03% | 33.83% |
| `in_the_wild` | William F. Buckley | 22 | 4 | 90.91% | 25.00% | 73.86% |
| `in_the_wild` | Winston Churchill | 257 | 625 | 96.89% | 3.04% | 50.14% |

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
