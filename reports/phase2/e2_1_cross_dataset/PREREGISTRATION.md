# E2.1 — ASVspoof 2021 LA cross-dataset evaluation (pre-registration)

**Status:** pre-registered before the first external-corpus evaluation run.
**Experiment ID:** E2.1 (ROADMAP phase 2), corpus #1 of the era ladder.
**Date:** 2026-12-03.
**Git commit:** unknown at pre-registration; the exact commit and dirty-tree flag
are recorded in each run's `metrics.json` (`git` field) by the harness.
**Data manifest:** `manifests/e2_1_asvspoof2021_la.csv`
(SHA-256 `8bce8fc086f9120816cd5cb871e9176d6d80300f4cedaf78a0621c12946fb447`,
181,566 rows: 18,452 bonafide / 163,114 spoof). `source_flac` points at the
lossless ffmpeg re-encodes under `data/derived/e2_1_la2021/flac/` (see the FLAC
re-encode note below).

This document fixes the question, split, threshold policy, windowing rule and
interpretation *before* the scores exist. Any later deviation must be logged in
`reports/phase2/e2_1_cross_dataset/E2.1_PROGRESS.md`.

## Question

Does the frozen-baseline performance survive a change of **recording channel**
(telephony codec/transmission)? ASVspoof 2021 LA is the ASVspoof 2019 LA eval
content re-transmitted through simulated telephony codecs, so it isolates the
channel-robustness dimension of generalisation without introducing new attack
families or new bonafide content (both stay the same as the 2019 control).

This is deliberately **not** an unseen-attack test. Its value is measuring how
much of the frozen model's decision is carried by speech content (which should
survive codec degradation) versus the exact spectral texture of the 2019
recordings (which may not).

## Data

| Item | Value |
|---|---|
| Speech data | `data/ASVspoof2021_LA/flac/` (181,566 FLACs), Zenodo record `4837263`, ODC-By |
| Trial list | `data/ASVspoof2021_LA/ASVspoof2021.LA.cm.eval.trl.txt` (file IDs only, official 2021 format) |
| Keys + meta-labels | `data/ASVspoof2021_LA/keys/LA/CM/trial_metadata.txt`, from `LA-keys-full.tar.gz` (MD5 `f052cc2ed276745afa3b5198665d3b26`, verified) |
| VCTK source map | `data/ASVspoof2021_LA/ASVspoof2019_2021_VCTK_VCC_MetaInfo/ASVspoof2021_LA_VCTK_MetaInfo.tsv` (tarball MD5 `cb3c4b1122bcff498263791c1ed32756`) |

The 8-column CM metadata is `speaker filename codec transmission attack key trim
subset`. Verified composition: 7 codecs (`alaw`, `ulaw`, `g722`, `gsm`, `opus`,
`pstn`, `none`), 5 transmission conditions (`none`, `ita_tx`, `sin_tx`, `loc_tx`,
`mad_tx`), 13 attacks (A07–A19), `trim` ∈ {`notrim`, `only_speech`}, `subset` ∈
{`eval`, `progress`, `hidden`}. The `hidden` subset (16,926) is exactly the
`only_speech` (silence-trimmed) files; `eval`+`progress` (164,640) are `notrim`.

**FLAC re-encode step.** The original FLACs are valid, but the bundled libsndfile
1.2.2 (used by `librosa`/`soundfile`) fails to decode ~44% of them (`FLAC lost
sync`, error 161), while `ffmpeg` decodes them correctly. The pipeline therefore
re-encodes every file losslessly (`ffmpeg -c:a flac`) into
`data/derived/e2_1_la2021/flac/` (see `scripts/e2_1_transcode_la2021.py`), and
the manifest points `source_flac` at the re-encoded copies. The re-encode is
FLAC→FLAC at 16-bit, so the PCM is bit-identical (verified on sampled files) and
the section 4.2 chain is unchanged.

## Metric contract (AGENTS.md G4)

| Split | Role | Attack subset | Threshold | Samples (bonafide / spoof) |
|---|---|---|---|---|
| ASVspoof 2021 LA eval (pooled) | clean external estimate | A07–A19 | threshold-free | 181,566 (18,452 / 163,114) |

- **Primary metric:** threshold-free **EER** on the pooled 181,566, with **AUC**
  reported alongside.
- **Secondary metrics:** EER/AUC broken down by **codec** (7), **subset**
  (`eval`/`progress`/`hidden`), **transmission** (5), and **attack** (A07–A19).
- **Threshold policy:** EER/AUC are threshold-free. Fixed-threshold transfers
  reuse the dev-selected 2019 thresholds — **0.839741** (unweighted) and
  **0.752020** (weighted) — transferred unchanged via `--threshold-from`, and are
  reported descriptively, not as tuned operating points. `p >= 0.5` is also
  reported descriptively.
- No training, early stopping, or threshold selection happens on this corpus.

## Model / checkpoints

The frozen E0.3 baseline with **no fine-tuning**:

| Checkpoint | Role |
|---|---|
| `Models/Iteration1/best_audio_spoof_model_unweighted.pth` | canonical primary |
| `Models/Iteration1/best_audio_spoof_model_weighted.pth` | secondary |

Both are loaded through `model.load_model_from_checkpoint` (strict; zero
missing/unexpected keys). Evaluation is deterministic (`model.eval()`,
`torch.inference_mode`, `cudnn.deterministic=True`), so EER/AUC are exact for the
frozen model over this fixed corpus — no training-seed variance to quantify.

## Windowing rule (fixed before evaluation)

Reuse the canonical section 4.2 chain **verbatim**: `preprocess.load_fixed_audio`
loads mono 16 kHz and fixes every clip to 64,000 samples (4 s) by zero-padding
short clips and truncating long clips. No resample conditional is needed (all
files are 16 kHz mono; verified on sampled FLACs). This is the only windowing
that keeps the result comparable to the frozen 2019 baseline.

*Caveat (documented, not a change):* 2021 LA clips are shorter than 4 s (median
≈ 2.5 s; the `hidden` subset median ≈ 1.6 s), so a large fraction of the
spectrogram window is digital-zero padding. This is the exact silence cue E1.4
flagged, and is read as a result, not removed — see decision rules.

## Validity gates

1. Manifest reconciles with the FLAC tree (181,566 files, 0 missing/0 extra) and
   class/attack/codec counts match the expected composition. *(Passed at build.)*
2. Keys tarball MD5 matches the official `f052cc…3b26`. *(Passed.)*
3. The `--source audio` path uses the audited section 4.2 chain; E0.3 already
   proved audio and image inputs are bit-identical for 2019, and the same chain
   is exercised here. A failed gate means the manifest/audio are wrong and no
   result is reported.
4. A smoke run completes and produces finite scores for both classes.

## Decision rules / interpretation

- **Channel-robustness verdict:** compare the pooled EER to the 2019 eval control
  (11.50% unweighted / 11.13% weighted). A large increase (e.g. ≳10 EER points)
  is read as "the frozen model is channel-fragile"; a modest increase as
  "channel-robust within the tested codecs".
- **`none` codec internal check:** the un-transmitted `none` condition (25,938)
  is the closest match to the 2019 control. Its EER should be near the 2019 eval
  EER; the gap between `none` and the six transmitted codecs isolates the codec
  penalty from any other 2021/2019 differences.
- **Silence-cue probe:** the `hidden`/`only_speech` subset is pre-trimmed of
  silence. If the model degrades more on trimmed than untrimmed bonafide, that
  supports the E1.4 finding that the model leans on silence fraction; this is
  recorded as a cross-corpus observation, not a separate ablation.

## Limitations stated up front

- **Content overlap:** 2021 LA = 2019 LA eval content re-transmitted. Bonafide is
  the same VCTK utterances, spoof is the same A07–A19 attacks. No new attacks or
  bonafide content are tested.
- **Not an unseen-attack test:** generalisation to new spoofing families is left
  to later corpora (DF, ASVspoof 5, In-the-Wild).
- **Silence-padding confound:** the 4 s window pads most clips with digital zero,
  interacting with the E1.4 silence cue.
- **Class imbalance** 18,452 / 163,114 (≈ 1:8.8); EER/AUC are threshold-free, and
  accuracy is not reported.
- **External corpus outside `make audit-data`:** the 2021 LA tree is not yet
  hash-audited; manifest/keys provenance above is the current guarantee.
- **Licensing:** audio is gitignored; only the manifest and scripts are tracked
  (G8).
