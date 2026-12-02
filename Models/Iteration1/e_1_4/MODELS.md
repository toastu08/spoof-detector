# E1.4 shortcut probes (Iteration 1, nested experiment)

**Status:** complete (2026-12-02). Report:
[`reports/phase1/e1_4_shortcuts/README.md`](../../reports/phase1/e1_4_shortcuts/README.md).
Pre-registration:
[`reports/phase1/e1_4_shortcuts/PREREGISTRATION.md`](../../reports/phase1/e1_4_shortcuts/PREREGISTRATION.md).
**Experiment:** E1.4 — can the model detect spoofing from silence/noise,
duration, or metadata alone?
**Training manifest:** `manifests/train_seed42.csv`
(SHA-256 `22f98abdf3392e04f7df3632809f81d033d5687773946cd103f5066846ed195e`,
10,080 rows: 2,580 bonafide / 7,500 spoof).
**Preprocessing version:** `mel128-magma-4s-v1` for the control; per-condition
versions are recorded in `reports/phase1/e1_4_shortcuts/export_manifest.json`.

## Architecture

Image conditions use the same frozen-backbone + fresh-head recipe as E1.1/E1.2:

```text
frozen ImageNet ResNet18 backbone (torchvision DEFAULT weights)
  -> Linear(512, 128)
  -> ReLU
  -> Dropout(p=0.5)
  -> Linear(128, 1)
  -> sigmoid (applied outside the model)
```

- Backbone parameters: 11,176,512, all frozen (`requires_grad=False`).
- Head parameters: 65,793, freshly and deterministically re-initialised with
  `torch.manual_seed(42)`.
- BatchNorm: train mode, baseline-faithful; running statistics adapt per
  condition.

Feature probes (`duration_only`, `metadata_system_id`, `metadata_speaker_id`)
use a single `nn.Linear(d, 1)` logistic regression (no backbone).

## Training config

Image conditions:

- Loss: unweighted `BCEWithLogitsLoss`.
- Optimizer / LR: Adam, `1e-3`.
- Batch size: 32.
- Epochs: at most 20; early stopping with patience 5 on full-dev BCE loss.
- Seed: 42 (one run per condition).
- Input: exported PNG -> RGB -> resize 224×224 -> ImageNet mean/std.

Feature probes:

- Loss: unweighted `BCEWithLogitsLoss`.
- Optimizer / LR: Adam, `1e-2`.
- Full-batch, at most 2,000 epochs; early stopping patience 200 on full-dev loss.
- Seed: 42. Features z-score standardised with train statistics.

## Checkpoints

```text
Models/Iteration1/e_1_4/<condition>/seed42/
  resnet18_frozen_<condition>_seed42.pth
  config.json
  train_log.csv

Models/Iteration1/e_1_4/<probe>/seed42/
  feature_probe.pth
  config.json
```

Image checkpoints use the `network.`-prefixed state dict understood by
`model.load_model_from_checkpoint`, which raises unless the missing and
unexpected key lists are empty. Feature-probe checkpoints are plain dicts
(`weights`, `bias`, `feature_mean`, `feature_std`, `speaker_categories`).

## Conditions

| Condition | Keep | Model |
|---|---|---|
| `full` | nothing masked (control) | frozen backbone + fresh head |
| `speech_only` | speech frames only | frozen backbone + fresh head |
| `nonspeech_only` | non-speech (silence/noise/padding) only | frozen backbone + fresh head |
| `duration_only` | clip duration feature | logistic regression |
| `metadata_system_id` | `system_id != "-"` feature | logistic regression |
| `metadata_speaker_id` | one-hot speaker feature | logistic regression |

## Evaluation table

EER/AUC are threshold-free. Eval is the clean estimate (A07–A19); dev is the
model-selection split (A01–A06). Fixed `p >= 0.5` columns are descriptive. Git
commit at export `3e1730a31156048bde80d2d93f365a4bc1a4d797` (clean at export;
training tree dirty with untracked E1.4 artifacts).

Image conditions (frozen ImageNet ResNet18 + fresh 65,793-parameter head):

| Condition | Split | Attack subset | Threshold | Samples (bonafide/spoof) | EER | AUC |
|---|---|---|---|---|---:|---:|
| `full` | dev | A01–A06 | threshold-free | 24,844 (2,548/22,296) | 5.68% | 0.9876 |
| `full` | eval | A07–A19 | threshold-free | 71,237 (7,355/63,882) | 11.41% | 0.9536 |
| `speech_only` | dev | A01–A06 | threshold-free | 24,844 (2,548/22,296) | 7.80% | 0.9765 |
| `speech_only` | eval | A07–A19 | threshold-free | 71,237 (7,355/63,882) | 14.18% | 0.9326 |
| `nonspeech_only` | dev | A01–A06 | threshold-free | 24,844 (2,548/22,296) | 13.61% | 0.9391 |
| `nonspeech_only` | eval | A07–A19 | threshold-free | 71,237 (7,355/63,882) | 16.32% | 0.9113 |

`full` reproduces E1.1 `mel128` / E1.2 `magma_flip` exactly (eval 11.41% / 0.9536;
dev 5.68% / 0.9876). All three ran to the 20-epoch budget (`full`/`nonspeech_only`
best epoch 20, `speech_only` epoch 19).

Feature probes:

| Probe | Split | n | EER | AUC |
|---|---|---:|---:|---:|
| `duration_only` | dev | 24,844 | 51.84% | 0.4674 |
| `duration_only` | eval | 71,237 | 58.04% | 0.3856 |
| `metadata_system_id` | dev / eval | 24,844 / 71,237 | 0.00% | 1.0000 |
| `metadata_speaker_id` | dev / eval | 24,844 / 71,237 | 50.00% | 0.5000 |

Silence-trim attribution (frozen unweighted baseline, 9,903 bonafide):
original mean score 0.233 → trimmed 0.928; median Δ +0.802; 78.4% flip to spoof
(79.2% eval / 76.3% dev). Confounded by digital-zero re-padding (see README).

## Verdict

No single image component gives away the label: `full` > `speech_only` >
`nonspeech_only` on aggregate, and per-attack the two masked conditions trade
off. Non-speech alone is nonetheless above chance (AUC 0.911, clearing the
pre-registered 0.70 flag), so it is recorded as a **strong complementary cue and
a shortcut risk**, not a proven shortcut. The silence-fraction gap (eval 0.431
bonafide vs 0.567 spoof) is the visible mechanism; duration alone is at/below
chance; `system_id` is a perfect ceiling invisible to the image model.

## Known limitations

Single seed; the control probes measure sufficiency, not usage; the silence-trim
attribution is confounded by digital-zero re-padding; the speech/non-speech split
is a 30 dB energy heuristic; all three image probes hit the 20-epoch budget; one
corpus only; feature probes are a different model class; the E1.4 images are
outside `make audit-data`'s current scope. Full discussion in
`reports/phase1/e1_4_shortcuts/README.md`.
