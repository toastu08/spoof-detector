# E1.4 shortcut condition: speech_only (seed 42): `resnet18_frozen_speech_only_seed42.pth`

Experiment: `E1.4`
Generated: `2026-12-01T00:46:06.249743+00:00`

## Metric contract

| Split | Attack subset | Operating thresholds | Samples | Balance |
|---|---|---|---:|---|
| `dev` | A01-A06 | fixed_0.5=0.500000, dev_eer=0.836652 | 24844 | 2548 / 22296 |
| `eval` | A07-A19 | fixed_0.5=0.500000, dev_eer=0.836652 | 71237 | 7355 / 63882 |

Threshold-free metrics: EER and AUC are computed over all spoof clips against all bonafide clips in the split. They are `n/a` when a split has only one class.

## Aggregate metrics

| Split | EER (threshold-free) | AUC (threshold-free) | Brier | ECE (10 bins) |
|---|---:|---:|---:|---:|
| `dev` | 7.80% | 0.9765 | 0.0329 | 0.0088 |
| `eval` | 14.18% | 0.9326 | 0.0789 | 0.0703 |

## Threshold metrics

| Split | Threshold | Value | Accuracy | Bonafide recall | Spoof recall | FPR | FNR |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dev` | `fixed_0.5` | 0.500000 | 95.55% | 76.96% | 97.67% | 23.04% | 2.33% |
| `dev` | `dev_eer` | 0.836652 | 92.20% | 92.19% | 92.20% | 7.81% | 7.80% |
| `eval` | `fixed_0.5` | 0.500000 | 88.63% | 76.52% | 90.03% | 23.48% | 9.97% |
| `eval` | `dev_eer` | 0.836652 | 82.48% | 91.67% | 81.42% | 8.33% | 18.58% |

## Per-attack EER

Per-attack EER uses that attack's spoof clips as positives and all bonafide clips in the split as negatives.

| Split | Attack | n_spoof | n_bonafide | EER | AUC |
|---|---|---:|---:|---:|---:|
| `dev` | A01 | 3716 | 2548 | 1.53% | 0.9988 |
| `dev` | A02 | 3716 | 2548 | 5.35% | 0.9886 |
| `dev` | A03 | 3716 | 2548 | 4.52% | 0.9917 |
| `dev` | A04 | 3716 | 2548 | 4.82% | 0.9896 |
| `dev` | A05 | 3716 | 2548 | 15.04% | 0.9322 |
| `dev` | A06 | 3716 | 2548 | 10.06% | 0.9580 |
| `eval` | A07 | 4914 | 7355 | 2.38% | 0.9970 |
| `eval` | A08 | 4914 | 7355 | 2.85% | 0.9961 |
| `eval` | A09 | 4914 | 7355 | 1.26% | 0.9990 |
| `eval` | A10 | 4914 | 7355 | 10.11% | 0.9607 |
| `eval` | A11 | 4914 | 7355 | 4.03% | 0.9920 |
| `eval` | A12 | 4914 | 7355 | 12.25% | 0.9452 |
| `eval` | A13 | 4914 | 7355 | 8.93% | 0.9679 |
| `eval` | A14 | 4914 | 7355 | 4.35% | 0.9910 |
| `eval` | A15 | 4914 | 7355 | 7.33% | 0.9755 |
| `eval` | A16 | 4914 | 7355 | 5.60% | 0.9860 |
| `eval` | A17 | 4914 | 7355 | 33.68% | 0.7220 |
| `eval` | A18 | 4914 | 7355 | 36.20% | 0.6872 |
| `eval` | A19 | 4914 | 7355 | 17.30% | 0.9047 |

## Per-speaker metrics

Per-speaker EER uses same-speaker bonafide clips as negatives. Recalls are at the fixed 0.5 threshold.

| Split | Speaker | n_spoof | n_bonafide | Spoof recall@0.5 | Bonafide recall@0.5 | EER |
|---|---|---:|---:|---:|---:|---:|
| `dev` | LA_0069 | 2484 | 154 | 97.54% | 68.83% | 9.09% |
| `dev` | LA_0070 | 1848 | 140 | 95.78% | 79.29% | 9.19% |
| `dev` | LA_0071 | 1848 | 140 | 96.16% | 70.00% | 10.71% |
| `dev` | LA_0072 | 2484 | 154 | 98.71% | 79.87% | 6.63% |
| `dev` | LA_0073 | 1848 | 140 | 98.92% | 86.43% | 3.73% |
| `dev` | LA_0074 | 2484 | 154 | 96.14% | 90.91% | 6.49% |
| `dev` | LA_0075 | 2484 | 154 | 97.46% | 85.06% | 5.86% |
| `dev` | LA_0076 | 1848 | 140 | 99.30% | 75.00% | 7.06% |
| `dev` | LA_0077 | 2484 | 154 | 98.31% | 79.22% | 6.49% |
| `dev` | LA_0078 | 2484 | 154 | 98.27% | 85.71% | 6.49% |
| `dev` | LA_0099 | 0 | 77 | n/a | 75.32% | n/a |
| `dev` | LA_0100 | 0 | 77 | n/a | 74.03% | n/a |
| `dev` | LA_0101 | 0 | 77 | n/a | 61.04% | n/a |
| `dev` | LA_0102 | 0 | 126 | n/a | 54.76% | n/a |
| `dev` | LA_0103 | 0 | 126 | n/a | 64.29% | n/a |
| `dev` | LA_0104 | 0 | 126 | n/a | 69.05% | n/a |
| `dev` | LA_0105 | 0 | 77 | n/a | 75.32% | n/a |
| `dev` | LA_0106 | 0 | 126 | n/a | 92.86% | n/a |
| `dev` | LA_0107 | 0 | 126 | n/a | 84.13% | n/a |
| `dev` | LA_0108 | 0 | 126 | n/a | 73.02% | n/a |
| `eval` | LA_0001 | 936 | 68 | 93.48% | 64.71% | 13.35% |
| `eval` | LA_0002 | 936 | 68 | 90.71% | 57.35% | 19.12% |
| `eval` | LA_0003 | 936 | 68 | 92.84% | 69.12% | 16.15% |
| `eval` | LA_0004 | 1638 | 146 | 89.32% | 82.88% | 13.01% |
| `eval` | LA_0005 | 936 | 68 | 91.03% | 77.94% | 13.46% |
| `eval` | LA_0006 | 1638 | 146 | 90.35% | 82.19% | 12.45% |
| `eval` | LA_0007 | 936 | 68 | 91.99% | 66.18% | 14.72% |
| `eval` | LA_0008 | 1638 | 146 | 88.40% | 89.73% | 11.10% |
| `eval` | LA_0009 | 1638 | 146 | 90.60% | 65.75% | 15.75% |
| `eval` | LA_0010 | 1638 | 146 | 89.32% | 71.23% | 17.29% |
| `eval` | LA_0011 | 936 | 68 | 90.28% | 79.41% | 14.78% |
| `eval` | LA_0012 | 1638 | 146 | 91.45% | 48.63% | 17.11% |
| `eval` | LA_0013 | 936 | 68 | 89.00% | 79.41% | 14.78% |
| `eval` | LA_0014 | 1638 | 146 | 90.78% | 60.96% | 16.55% |
| `eval` | LA_0015 | 936 | 68 | 91.45% | 75.00% | 13.24% |
| `eval` | LA_0016 | 1638 | 146 | 90.66% | 76.71% | 13.69% |
| `eval` | LA_0017 | 1638 | 146 | 89.01% | 67.12% | 16.43% |
| `eval` | LA_0018 | 936 | 68 | 91.24% | 82.35% | 11.76% |
| `eval` | LA_0019 | 1638 | 146 | 88.95% | 78.77% | 13.69% |
| `eval` | LA_0020 | 1638 | 146 | 91.27% | 76.71% | 13.69% |
| `eval` | LA_0021 | 936 | 68 | 87.50% | 92.65% | 11.44% |
| `eval` | LA_0022 | 1638 | 146 | 90.60% | 63.70% | 17.05% |
| `eval` | LA_0023 | 936 | 68 | 90.81% | 75.00% | 12.92% |
| `eval` | LA_0024 | 1638 | 146 | 89.44% | 80.14% | 12.24% |
| `eval` | LA_0025 | 936 | 68 | 90.49% | 89.71% | 10.28% |
| `eval` | LA_0026 | 1638 | 146 | 89.44% | 80.14% | 13.07% |
| `eval` | LA_0027 | 1638 | 146 | 86.81% | 92.47% | 10.82% |
| `eval` | LA_0028 | 936 | 68 | 90.71% | 88.24% | 9.95% |
| `eval` | LA_0029 | 1638 | 146 | 89.80% | 86.99% | 10.91% |
| `eval` | LA_0030 | 936 | 68 | 90.81% | 66.18% | 16.10% |
| `eval` | LA_0031 | 1638 | 146 | 89.13% | 82.88% | 12.95% |
| `eval` | LA_0032 | 936 | 68 | 87.50% | 75.00% | 14.72% |
| `eval` | LA_0033 | 1638 | 146 | 90.54% | 75.34% | 15.13% |
| `eval` | LA_0034 | 1638 | 146 | 91.39% | 81.51% | 11.04% |
| `eval` | LA_0035 | 1638 | 146 | 88.64% | 89.04% | 11.10% |
| `eval` | LA_0036 | 936 | 68 | 89.64% | 88.24% | 10.33% |
| `eval` | LA_0037 | 1638 | 146 | 90.96% | 80.82% | 12.48% |
| `eval` | LA_0038 | 936 | 68 | 94.02% | 22.06% | 20.76% |
| `eval` | LA_0039 | 1638 | 146 | 84.80% | 93.15% | 10.91% |
| `eval` | LA_0040 | 936 | 68 | 89.53% | 79.41% | 12.92% |
| `eval` | LA_0041 | 1638 | 146 | 89.32% | 71.23% | 16.46% |
| `eval` | LA_0042 | 1638 | 146 | 90.11% | 63.01% | 17.11% |
| `eval` | LA_0043 | 1638 | 146 | 90.84% | 53.42% | 18.50% |
| `eval` | LA_0044 | 936 | 68 | 88.14% | 82.35% | 13.40% |
| `eval` | LA_0045 | 1638 | 146 | 90.78% | 86.99% | 9.68% |
| `eval` | LA_0046 | 936 | 68 | 93.27% | 67.65% | 17.64% |
| `eval` | LA_0047 | 1638 | 146 | 89.19% | 83.56% | 12.39% |
| `eval` | LA_0048 | 936 | 68 | 91.45% | 86.76% | 8.85% |
| `eval` | LA_0049 | 0 | 95 | n/a | 92.63% | n/a |
| `eval` | LA_0050 | 0 | 113 | n/a | 71.68% | n/a |
| `eval` | LA_0051 | 0 | 113 | n/a | 68.14% | n/a |
| `eval` | LA_0052 | 0 | 95 | n/a | 94.74% | n/a |
| `eval` | LA_0053 | 0 | 113 | n/a | 85.84% | n/a |
| `eval` | LA_0054 | 0 | 95 | n/a | 76.84% | n/a |
| `eval` | LA_0055 | 0 | 113 | n/a | 66.37% | n/a |
| `eval` | LA_0056 | 0 | 95 | n/a | 88.42% | n/a |
| `eval` | LA_0057 | 0 | 95 | n/a | 82.11% | n/a |
| `eval` | LA_0058 | 0 | 113 | n/a | 76.11% | n/a |
| `eval` | LA_0059 | 0 | 95 | n/a | 69.47% | n/a |
| `eval` | LA_0060 | 0 | 113 | n/a | 48.67% | n/a |
| `eval` | LA_0061 | 0 | 113 | n/a | 91.15% | n/a |
| `eval` | LA_0063 | 0 | 113 | n/a | 85.84% | n/a |
| `eval` | LA_0064 | 0 | 95 | n/a | 86.32% | n/a |
| `eval` | LA_0065 | 0 | 95 | n/a | 81.05% | n/a |
| `eval` | LA_0066 | 0 | 113 | n/a | 79.65% | n/a |
| `eval` | LA_0067 | 0 | 113 | n/a | 84.07% | n/a |
| `eval` | LA_0068 | 0 | 95 | n/a | 57.89% | n/a |

## Checkpoint

- Path: `Models/Iteration1/e_1_4/speech_only/seed42/resnet18_frozen_speech_only_seed42.pth`
- SHA-256: `b18763f9a6734f1c567a74ccb06b6bb3e9bf79809ae069c10cb9d10a67ceb7ae`
- Parameters: 11242305 total (11176512 backbone, 65793 head)
- State-dict keys: 124 (124 remapped)
- Missing keys: none
- Unexpected keys: none
- Head state SHA-256: `592f591b51e0961869119867e902b8ca43284bfd2a410b903aace98384de0f8d`
- Final head bias: -0.4416
- Batch-norm steps: [5985]

## Provenance

- **dev**: {'dataset': 'ASVspoof 2019 LA', 'split': 'dev', 'source': 'image', 'data_root': 'data/LA', 'protocol_path': 'data/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt', 'protocol_sha256': '2fedaebf1ba3ae1a9bb7d3ec916804ac237b4eee063a27fa92e6549f03d129c7', 'image_root': 'data/derived/e1_4_shortcuts/speech_only', 'metadata_path': 'data/derived/e1_4_shortcuts/speech_only/dev/metadata_dev.csv', 'metadata_sha256': '4b13cc902821589f2a349f6d4e38ba05d22f6fcbeb9ef0bb849fca761c7984e9'}
- **eval**: {'dataset': 'ASVspoof 2019 LA', 'split': 'eval', 'source': 'image', 'data_root': 'data/LA', 'protocol_path': 'data/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt', 'protocol_sha256': '84fce576efff092269a0a6ad247d2e9f2f7b4d4e25a4545efb2518da92708036', 'image_root': 'data/derived/e1_4_shortcuts/speech_only', 'metadata_path': 'data/derived/e1_4_shortcuts/speech_only/eval/metadata_eval.csv', 'metadata_sha256': '04988aca312e3ecb9fe5e131b7ec8c8990f282bc02824ef4654603f3cc253e96'}

## Environment and command

- Git commit: `3e1730a31156048bde80d2d93f365a4bc1a4d797` (dirty: True)
- Device: `cuda` (NVIDIA GeForce RTX 3050 Laptop GPU)
- Python / torch / torchvision: 3.14.8 / 2.15.0+cu132 / 0.29.2+cu132
- Batch size / workers: 64 / 4

```bash
'/home/toastu/Research/Spoof Detection/.venv/bin/python' -m spoof_detection.evaluate --checkpoint '/home/toastu/Research/Spoof Detection/Models/Iteration1/e_1_4/speech_only/seed42/resnet18_frozen_speech_only_seed42.pth' --asvspoof dev eval --source image --data-root '/home/toastu/Research/Spoof Detection/data/LA' --image-root '/home/toastu/Research/Spoof Detection/data/derived/e1_4_shortcuts/speech_only' --output-root '/home/toastu/Research/Spoof Detection/reports/phase1/e1_4_shortcuts/runs/speech_only/seed42' --frontend speech_only --experiment-id E1.4 --title 'E1.4 shortcut condition: speech_only (seed 42)' --batch-size 64 --num-workers 4 --device auto
```

## Caveats

- Scores are uncalibrated; Brier and ECE are diagnostics, not evidence of calibrated probabilities.
- EER uses the ASVspoof DET-curve convention (spoof is positive). Per-attack EER reuses all bonafide clips as negatives; per-speaker EER uses same-speaker bonafides.
- Only the dev EER threshold is selected on data. The `dev_eer` threshold in an eval report is transferred from dev and is never selected on eval. Other EER thresholds are descriptive points on the DET curve, not operating thresholds.
- Minimum t-DCF and confidence intervals are not reported in E0.2.
