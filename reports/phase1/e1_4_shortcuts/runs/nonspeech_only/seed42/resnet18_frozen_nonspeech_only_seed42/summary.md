# E1.4 shortcut condition: nonspeech_only (seed 42): `resnet18_frozen_nonspeech_only_seed42.pth`

Experiment: `E1.4`
Generated: `2026-12-01T00:48:20.756079+00:00`

## Metric contract

| Split | Attack subset | Operating thresholds | Samples | Balance |
|---|---|---|---:|---|
| `dev` | A01-A06 | fixed_0.5=0.500000, dev_eer=0.858287 | 24844 | 2548 / 22296 |
| `eval` | A07-A19 | fixed_0.5=0.500000, dev_eer=0.858287 | 71237 | 7355 / 63882 |

Threshold-free metrics: EER and AUC are computed over all spoof clips against all bonafide clips in the split. They are `n/a` when a split has only one class.

## Aggregate metrics

| Split | EER (threshold-free) | AUC (threshold-free) | Brier | ECE (10 bins) |
|---|---:|---:|---:|---:|
| `dev` | 13.61% | 0.9391 | 0.0573 | 0.0224 |
| `eval` | 16.32% | 0.9113 | 0.0834 | 0.0642 |

## Threshold metrics

| Split | Threshold | Value | Accuracy | Bonafide recall | Spoof recall | FPR | FNR |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dev` | `fixed_0.5` | 0.500000 | 91.73% | 58.01% | 95.59% | 41.99% | 4.41% |
| `dev` | `dev_eer` | 0.858287 | 86.40% | 86.38% | 86.40% | 13.62% | 13.60% |
| `eval` | `fixed_0.5` | 0.500000 | 87.38% | 66.50% | 89.78% | 33.50% | 10.22% |
| `eval` | `dev_eer` | 0.858287 | 80.83% | 90.65% | 79.70% | 9.35% | 20.30% |

## Per-attack EER

Per-attack EER uses that attack's spoof clips as positives and all bonafide clips in the split as negatives.

| Split | Attack | n_spoof | n_bonafide | EER | AUC |
|---|---|---:|---:|---:|---:|
| `dev` | A01 | 3716 | 2548 | 4.23% | 0.9919 |
| `dev` | A02 | 3716 | 2548 | 2.86% | 0.9951 |
| `dev` | A03 | 3716 | 2548 | 2.95% | 0.9942 |
| `dev` | A04 | 3716 | 2548 | 11.27% | 0.9529 |
| `dev` | A05 | 3716 | 2548 | 13.46% | 0.9402 |
| `dev` | A06 | 3716 | 2548 | 31.51% | 0.7603 |
| `eval` | A07 | 4914 | 7355 | 3.32% | 0.9929 |
| `eval` | A08 | 4914 | 7355 | 6.47% | 0.9793 |
| `eval` | A09 | 4914 | 7355 | 4.40% | 0.9880 |
| `eval` | A10 | 4914 | 7355 | 4.72% | 0.9855 |
| `eval` | A11 | 4914 | 7355 | 4.13% | 0.9887 |
| `eval` | A12 | 4914 | 7355 | 2.49% | 0.9953 |
| `eval` | A13 | 4914 | 7355 | 2.44% | 0.9943 |
| `eval` | A14 | 4914 | 7355 | 6.08% | 0.9818 |
| `eval` | A15 | 4914 | 7355 | 5.78% | 0.9830 |
| `eval` | A16 | 4914 | 7355 | 9.79% | 0.9599 |
| `eval` | A17 | 4914 | 7355 | 46.13% | 0.5602 |
| `eval` | A18 | 4914 | 7355 | 27.02% | 0.7957 |
| `eval` | A19 | 4914 | 7355 | 39.56% | 0.6417 |

## Per-speaker metrics

Per-speaker EER uses same-speaker bonafide clips as negatives. Recalls are at the fixed 0.5 threshold.

| Split | Speaker | n_spoof | n_bonafide | Spoof recall@0.5 | Bonafide recall@0.5 | EER |
|---|---|---:|---:|---:|---:|---:|
| `dev` | LA_0069 | 2484 | 154 | 95.25% | 77.27% | 9.78% |
| `dev` | LA_0070 | 1848 | 140 | 97.02% | 66.43% | 10.71% |
| `dev` | LA_0071 | 1848 | 140 | 96.10% | 60.00% | 12.13% |
| `dev` | LA_0072 | 2484 | 154 | 95.57% | 64.29% | 13.06% |
| `dev` | LA_0073 | 1848 | 140 | 96.43% | 77.14% | 9.19% |
| `dev` | LA_0074 | 2484 | 154 | 93.00% | 69.48% | 12.21% |
| `dev` | LA_0075 | 2484 | 154 | 95.53% | 54.55% | 12.83% |
| `dev` | LA_0076 | 1848 | 140 | 94.97% | 66.43% | 12.71% |
| `dev` | LA_0077 | 2484 | 154 | 96.42% | 58.44% | 10.39% |
| `dev` | LA_0078 | 2484 | 154 | 96.14% | 64.94% | 11.74% |
| `dev` | LA_0099 | 0 | 77 | n/a | 41.56% | n/a |
| `dev` | LA_0100 | 0 | 77 | n/a | 31.17% | n/a |
| `dev` | LA_0101 | 0 | 77 | n/a | 41.56% | n/a |
| `dev` | LA_0102 | 0 | 126 | n/a | 36.51% | n/a |
| `dev` | LA_0103 | 0 | 126 | n/a | 50.00% | n/a |
| `dev` | LA_0104 | 0 | 126 | n/a | 80.16% | n/a |
| `dev` | LA_0105 | 0 | 77 | n/a | 35.06% | n/a |
| `dev` | LA_0106 | 0 | 126 | n/a | 49.21% | n/a |
| `dev` | LA_0107 | 0 | 126 | n/a | 25.40% | n/a |
| `dev` | LA_0108 | 0 | 126 | n/a | 65.08% | n/a |
| `eval` | LA_0001 | 936 | 68 | 93.80% | 72.06% | 14.51% |
| `eval` | LA_0002 | 936 | 68 | 92.09% | 32.35% | 22.03% |
| `eval` | LA_0003 | 936 | 68 | 89.96% | 58.82% | 17.64% |
| `eval` | LA_0004 | 1638 | 146 | 88.64% | 81.51% | 13.01% |
| `eval` | LA_0005 | 936 | 68 | 91.13% | 91.18% | 8.85% |
| `eval` | LA_0006 | 1638 | 146 | 89.01% | 79.45% | 14.46% |
| `eval` | LA_0007 | 936 | 68 | 91.24% | 79.41% | 11.87% |
| `eval` | LA_0008 | 1638 | 146 | 89.50% | 58.22% | 15.60% |
| `eval` | LA_0009 | 1638 | 146 | 90.48% | 83.56% | 13.01% |
| `eval` | LA_0010 | 1638 | 146 | 89.07% | 59.59% | 19.30% |
| `eval` | LA_0011 | 936 | 68 | 89.85% | 58.82% | 16.15% |
| `eval` | LA_0012 | 1638 | 146 | 90.05% | 66.44% | 17.26% |
| `eval` | LA_0013 | 936 | 68 | 90.38% | 76.47% | 13.24% |
| `eval` | LA_0014 | 1638 | 146 | 87.91% | 60.27% | 19.33% |
| `eval` | LA_0015 | 936 | 68 | 90.81% | 70.59% | 14.40% |
| `eval` | LA_0016 | 1638 | 146 | 87.79% | 80.82% | 13.63% |
| `eval` | LA_0017 | 1638 | 146 | 88.77% | 75.34% | 15.75% |
| `eval` | LA_0018 | 936 | 68 | 90.17% | 82.35% | 12.87% |
| `eval` | LA_0019 | 1638 | 146 | 89.32% | 50.00% | 18.50% |
| `eval` | LA_0020 | 1638 | 146 | 89.74% | 84.25% | 12.33% |
| `eval` | LA_0021 | 936 | 68 | 90.28% | 82.35% | 10.54% |
| `eval` | LA_0022 | 1638 | 146 | 90.48% | 66.44% | 16.58% |
| `eval` | LA_0023 | 936 | 68 | 89.64% | 83.82% | 13.51% |
| `eval` | LA_0024 | 1638 | 146 | 90.90% | 63.01% | 15.20% |
| `eval` | LA_0025 | 936 | 68 | 90.17% | 76.47% | 13.03% |
| `eval` | LA_0026 | 1638 | 146 | 89.80% | 78.08% | 13.01% |
| `eval` | LA_0027 | 1638 | 146 | 88.28% | 46.58% | 22.47% |
| `eval` | LA_0028 | 936 | 68 | 89.32% | 79.41% | 13.35% |
| `eval` | LA_0029 | 1638 | 146 | 90.66% | 82.88% | 12.36% |
| `eval` | LA_0030 | 936 | 68 | 91.03% | 63.24% | 15.89% |
| `eval` | LA_0031 | 1638 | 146 | 88.40% | 69.18% | 17.05% |
| `eval` | LA_0032 | 936 | 68 | 90.28% | 47.06% | 20.28% |
| `eval` | LA_0033 | 1638 | 146 | 87.06% | 74.66% | 16.43% |
| `eval` | LA_0034 | 1638 | 146 | 89.99% | 58.22% | 17.11% |
| `eval` | LA_0035 | 1638 | 146 | 89.68% | 84.25% | 12.39% |
| `eval` | LA_0036 | 936 | 68 | 91.24% | 51.47% | 22.03% |
| `eval` | LA_0037 | 1638 | 146 | 89.74% | 80.82% | 11.77% |
| `eval` | LA_0038 | 936 | 68 | 91.45% | 27.94% | 25.16% |
| `eval` | LA_0039 | 1638 | 146 | 88.03% | 69.86% | 15.75% |
| `eval` | LA_0040 | 936 | 68 | 91.88% | 47.06% | 15.99% |
| `eval` | LA_0041 | 1638 | 146 | 89.26% | 61.64% | 15.87% |
| `eval` | LA_0042 | 1638 | 146 | 89.99% | 48.63% | 18.50% |
| `eval` | LA_0043 | 1638 | 146 | 89.26% | 78.08% | 14.40% |
| `eval` | LA_0044 | 936 | 68 | 90.92% | 38.24% | 19.44% |
| `eval` | LA_0045 | 1638 | 146 | 90.17% | 83.56% | 12.86% |
| `eval` | LA_0046 | 936 | 68 | 90.81% | 82.35% | 12.08% |
| `eval` | LA_0047 | 1638 | 146 | 90.48% | 47.95% | 16.52% |
| `eval` | LA_0048 | 936 | 68 | 89.53% | 63.24% | 16.37% |
| `eval` | LA_0049 | 0 | 95 | n/a | 56.84% | n/a |
| `eval` | LA_0050 | 0 | 113 | n/a | 34.51% | n/a |
| `eval` | LA_0051 | 0 | 113 | n/a | 57.52% | n/a |
| `eval` | LA_0052 | 0 | 95 | n/a | 75.79% | n/a |
| `eval` | LA_0053 | 0 | 113 | n/a | 64.60% | n/a |
| `eval` | LA_0054 | 0 | 95 | n/a | 67.37% | n/a |
| `eval` | LA_0055 | 0 | 113 | n/a | 56.64% | n/a |
| `eval` | LA_0056 | 0 | 95 | n/a | 69.47% | n/a |
| `eval` | LA_0057 | 0 | 95 | n/a | 63.16% | n/a |
| `eval` | LA_0058 | 0 | 113 | n/a | 74.34% | n/a |
| `eval` | LA_0059 | 0 | 95 | n/a | 51.58% | n/a |
| `eval` | LA_0060 | 0 | 113 | n/a | 66.37% | n/a |
| `eval` | LA_0061 | 0 | 113 | n/a | 61.06% | n/a |
| `eval` | LA_0063 | 0 | 113 | n/a | 68.14% | n/a |
| `eval` | LA_0064 | 0 | 95 | n/a | 51.58% | n/a |
| `eval` | LA_0065 | 0 | 95 | n/a | 64.21% | n/a |
| `eval` | LA_0066 | 0 | 113 | n/a | 69.91% | n/a |
| `eval` | LA_0067 | 0 | 113 | n/a | 81.42% | n/a |
| `eval` | LA_0068 | 0 | 95 | n/a | 37.89% | n/a |

## Checkpoint

- Path: `Models/Iteration1/e_1_4/nonspeech_only/seed42/resnet18_frozen_nonspeech_only_seed42.pth`
- SHA-256: `f16473f118ccdf8e8a855c2c4ecc966be3af7b3a5ae47f79ea45a2288898a990`
- Parameters: 11242305 total (11176512 backbone, 65793 head)
- State-dict keys: 124 (124 remapped)
- Missing keys: none
- Unexpected keys: none
- Head state SHA-256: `5fe981f30ba3b5001ae657a7c8b82cdeabe400432f330645fcb7b794259515dd`
- Final head bias: -0.3310
- Batch-norm steps: [6300]

## Provenance

- **dev**: {'dataset': 'ASVspoof 2019 LA', 'split': 'dev', 'source': 'image', 'data_root': 'data/LA', 'protocol_path': 'data/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt', 'protocol_sha256': '2fedaebf1ba3ae1a9bb7d3ec916804ac237b4eee063a27fa92e6549f03d129c7', 'image_root': 'data/derived/e1_4_shortcuts/nonspeech_only', 'metadata_path': 'data/derived/e1_4_shortcuts/nonspeech_only/dev/metadata_dev.csv', 'metadata_sha256': 'e9b07c10e7a9d4d9b6f7603ecbef155b5f54ee02b099b79378916df8b0add2f3'}
- **eval**: {'dataset': 'ASVspoof 2019 LA', 'split': 'eval', 'source': 'image', 'data_root': 'data/LA', 'protocol_path': 'data/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt', 'protocol_sha256': '84fce576efff092269a0a6ad247d2e9f2f7b4d4e25a4545efb2518da92708036', 'image_root': 'data/derived/e1_4_shortcuts/nonspeech_only', 'metadata_path': 'data/derived/e1_4_shortcuts/nonspeech_only/eval/metadata_eval.csv', 'metadata_sha256': '6b62bb31659ad6d60a5e68bc6d2f42e56bc956c0acde48e6d9c1b4b288211367'}

## Environment and command

- Git commit: `3e1730a31156048bde80d2d93f365a4bc1a4d797` (dirty: True)
- Device: `cuda` (NVIDIA GeForce RTX 3050 Laptop GPU)
- Python / torch / torchvision: 3.14.8 / 2.15.0+cu132 / 0.29.2+cu132
- Batch size / workers: 64 / 4

```bash
'/home/toastu/Research/Spoof Detection/.venv/bin/python' -m spoof_detection.evaluate --checkpoint '/home/toastu/Research/Spoof Detection/Models/Iteration1/e_1_4/nonspeech_only/seed42/resnet18_frozen_nonspeech_only_seed42.pth' --asvspoof dev eval --source image --data-root '/home/toastu/Research/Spoof Detection/data/LA' --image-root '/home/toastu/Research/Spoof Detection/data/derived/e1_4_shortcuts/nonspeech_only' --output-root '/home/toastu/Research/Spoof Detection/reports/phase1/e1_4_shortcuts/runs/nonspeech_only/seed42' --frontend nonspeech_only --experiment-id E1.4 --title 'E1.4 shortcut condition: nonspeech_only (seed 42)' --batch-size 64 --num-workers 4 --device auto
```

## Caveats

- Scores are uncalibrated; Brier and ECE are diagnostics, not evidence of calibrated probabilities.
- EER uses the ASVspoof DET-curve convention (spoof is positive). Per-attack EER reuses all bonafide clips as negatives; per-speaker EER uses same-speaker bonafides.
- Only the dev EER threshold is selected on data. The `dev_eer` threshold in an eval report is transferred from dev and is never selected on eval. Other EER thresholds are descriptive points on the DET curve, not operating thresholds.
- Minimum t-DCF and confidence intervals are not reported in E0.2.
