# E2.1 — In-the-Wild cross-dataset evaluation (pre-registration)

**Status:** pre-registered before the first In-the-Wild scoring run.
**Experiment ID:** E2.1 (ROADMAP phase 2), corpus #4 of the era ladder. It is
being run before #2 (ASVspoof 2021 DF) and #3 (ASVspoof 5) because the DF
download is blocked on local disk; the deviation is logged in
`E2.1_PROGRESS.md` §3.
**Date:** 2026-12-05.
**Git commit:** unknown at pre-registration; the exact commit and dirty-tree flag
are recorded in each run's `metrics.json` by the harness. The pre-registration
itself was written at `4504aed1025a9b41ffe16a938a324e96d3f9e364`.
**Data manifest:** `manifests/e2_1_in_the_wild.csv`
(SHA-256 `643c2664624941f05b4a5248aad983aeb86075d4073ab5c4cad60a421e90ff56`,
31,779 rows: 19,963 bonafide / 11,816 spoof). Metadata:
`data/In-The-Wild/meta.csv` (SHA-256
`2e404150eff3cf171b766da81013a93248cbb219682fff420bbadb6b86a18795`,
1,021,512 bytes). Audio: `data/In-The-Wild/release_in_the_wild/*.wav`.

This document fixes the question, split, threshold policy, windowing rule and
analysis axes *before* the scores exist. Any later deviation must be logged in
`reports/phase2/e2_1_cross_dataset/E2.1_PROGRESS.md`.

## Question

Does the frozen-baseline performance survive a shift from laboratory corpora to
**realistic, scraped media** — streamed/compressed audio, varied recording
conditions, celebrity voices, and modern (mostly social-media-era) TTS fakes?
This is the first corpus in the ladder with genuinely unseen bonafide speakers,
unseen fake-generation technology and uncontrolled channels.

A second, pre-registered question is the E1.4 follow-up: **does the in-domain
non-speech/silence cue survive a corpus shift?** E1.4 found that the frozen
model associates non-speech content with bonafide, and that 79% of eval bonafide
clips flip to spoof when their silence is removed. In-the-Wild lets us measure
the same association on natural within-corpus variation rather than a synthetic
trim.

## Data

| Item | Value |
|---|---|
| Corpus | In-the-Wild (Müller et al., "Does Audio Deepfake Detection Generalize?", arXiv:2203.16263) |
| Source | `https://huggingface.co/datasets/mueller91/In-The-Wild`, commit `226b68c2ea2d28f3b45ff7e2c564ec2014f3949b` |
| Archive | `release_in_the_wild.zip`, 8,161,489,023 bytes, LFS SHA-256 `46665f30a6758b45642c659c7e0e80da2ba3d121b064716824a56a010ddf9e1a` |
| License | CC-BY-SA-4.0 per the HF card; the audio is scrape-derived and is evaluated only. Audio stays gitignored (G8); only scripts, the manifest and aggregates are tracked. |
| Audio | 31,779 flat `*.wav`, IDs `0`–`31778`, all 16 kHz mono float32; 8.2 GB |
| Labels | `meta.csv` columns `file,speaker,label`; 19,963 `bona-fide` / 11,816 `spoof` |
| Hours | 20.76 h bonafide / 17.09 h spoof = 37.85 h, matching the paper (20.7 / 17.2) |
| Speakers | 54 unique speaker strings; all have both classes; 39 have ≥20 clips per class |

**Integrity check (one-off, recorded not re-run).** On 2026-12-05 an agent
fetched the zip64 central directory of the official archive with HTTP range
requests and compared the CRC32 of every local file. Result: **31,779/31,779
WAVs and `meta.csv` are byte-identical** to the official release. The pipeline
stays offline; `manifests/e2_1_in_the_wild.meta.json` records the check.

**No attack/system/generator labels exist.** The released metadata is
file/speaker/label only, so a per-attack breakdown is impossible. The metric
contract therefore records the attack subset as *unknown (not provided by the
corpus)* and uses speaker and duration as the analysis axes.

**Speaker-count note.** The paper and dataset card say 58 speakers; the released
metadata contains 54 unique speaker strings. The released metadata is
authoritative, and the per-class hours match the paper almost exactly, so this is
a reporting difference, not missing data.

## Metric contract (AGENTS.md G4)

| Split | Role | Attack subset | Threshold | Samples (bonafide / spoof) |
|---|---|---|---|---|
| In-the-Wild (full, pooled) | clean external estimate | unknown (not provided by the corpus) | threshold-free | 31,779 (19,963 / 11,816) |

- **Primary metric:** threshold-free **EER** (spoof positive), with **AUC**
  reported alongside. Both are computed per checkpoint.
- **Uncertainty:** 95% **speaker-clustered** percentile bootstrap CI, 10,000
  resamples, seed 42. Clips are not independent (54 speakers, unknown source-video
  grouping), so a clip-level CI would be too narrow.
- **Secondary axes, fixed before scoring:** per-speaker EER/AUC and a
  speaker-macro average; duration buckets and duration-matched subsets; the
  E1.4 speech-fraction analysis.
- **Threshold policy:** EER/AUC are threshold-free. Fixed-threshold transfers
  reuse the dev-selected 2019 thresholds — **0.839741** (unweighted) and
  **0.752020** (weighted) — plus `p >= 0.5`, all descriptive. They are not tuned
  on this corpus. The class prior here is 37% spoof vs 90% in the 2019 eval, so
  FPR/recall are not comparable across corpora; use EER/AUC.
- No training, early stopping, or threshold selection happens on this corpus.

## Model / checkpoints

The frozen E0.3 baseline with **no fine-tuning**:

| Checkpoint | Role |
|---|---|
| `Models/Iteration1/best_audio_spoof_model_unweighted.pth` | canonical primary |
| `Models/Iteration1/best_audio_spoof_model_weighted.pth` | secondary |

Both are loaded through `model.load_model_from_checkpoint` (strict; zero
missing/unexpected keys). Evaluation is deterministic (`model.eval()`,
`torch.inference_mode`, `cudnn.deterministic=True`), so the EER/AUC are exact for
the frozen model over this fixed corpus; only the sampling/clustering
uncertainty is quantified.

## Windowing rule (fixed before evaluation)

Reuse the canonical section 4.2 chain **verbatim**: `preprocess.load_fixed_audio`
loads mono 16 kHz and fixes every clip to 64,000 samples (4 s) by zero-padding
short clips and truncating long clips. All files are already 16 kHz mono, so no
resample conditional is needed. No paper-style repeat/random-crop variant is run.

*Caveat (documented, controlled, not a change):* the windowing is class-
confounded. 13,543/19,963 (67.8%) bonafide clips are shorter than 4 s vs
5,842/11,816 (49.4%) spoof; padding totals 6.20 h vs 2.55 h, truncation 4.78 h vs
6.51 h. This is exactly the digital-zero silence E1.4 flagged. The headline
stays on the canonical chain; the duration breakdown and the `[3,5] s` matched
subset are the pre-registered controls.

## Pre-registered analyses

1. **Pooled EER/AUC** per checkpoint with the speaker-clustered CI.
2. **Score diagnostics:** mean/median score per class and the fraction of
   saturated scores (`>= 0.99`), to detect a spoof-leaning collapse.
3. **Per-speaker:** EER/AUC and fixed-0.5 recalls for all 54 speakers. The
   primary speaker-macro average uses the 39 speakers with ≥20 clips per class
   (30,657 clips, 96.5%); smaller speakers are listed but flagged.
4. **Duration:** EER/AUC by bucket (`<2`, `2–3`, `3–4`, `4–6`, `≥6` s) and on
   the duration-matched subsets `[3,5] s` (8,783 clips: 5,786/2,997) and
   `[3.5,4.5] s` (4,309: 2,805/1,504), where padding/truncation is minimal.
5. **Silence / E1.4 cue:** class distributions of `speech_fraction_padded`
   (E1.4 definition on the fixed 4 s) and `speech_fraction_content` (unpadded),
   padding fraction, Spearman correlation of score vs speech fraction (pooled
   and within label), EER/AUC by speech-fraction quintile, and EER/AUC on a
   class-balanced speech-fraction-matched subset (same deterministic procedure
   for padded and content fractions).
6. **No per-attack analysis:** the labels do not exist.

## Decision rules / interpretation

- **Reference point, not a target.** The closest published configuration is
  ResNet18 + melspec + 4 s input = **83.0% ± 7.2 EER** (3 seeds) on this corpus,
  under the paper's *repeat-short/random-crop-long* protocol. Our model differs
  in training, backbone freezing and windowing, so its number is not directly
  comparable. A near-chance or anti-correlated result is a legitimate outcome.
- **Chance-level verdict:** if the speaker-clustered 95% CI for EER includes
  50%, describe the corpus as chance-level. If AUC < 0.5, describe the ranking as
  anti-correlated; report AUC, never silently invert scores.
- **Silence verdict:** a change of **≥5 EER points** between the pooled result
  and the duration-matched or speech-fraction-matched result counts as material
  (the bar used in E1.1/E1.2). If matched results are materially worse, the
  padding/silence cue is inflating the pooled headline; if unchanged, it is not.
- **No pass/fail bar.** The deliverable is the corpus's number + CI appended to
  the E2.1 benchmark table, with failure modes stated.

## Validity gates

1. Manifest gates passed at build: 31,779 rows; 19,963/11,816; 54 speakers;
   contiguous IDs; 0 missing/0 extra; every file 16 kHz mono, finite,
   non-empty; 0 duplicate raw or PCM hashes; 37.85 total hours. *(Passed.)*
2. Remote integrity recorded (31,779/31,779 CRC32 matches). *(Passed.)*
3. A smoke run completes and produces finite scores for both classes.
4. Checkpoints strict-load with zero missing/unexpected keys (harness-enforced).
5. The harness's `--source audio` path uses the audited section 4.2 chain; no
   new preprocessing code is introduced.

## Limitations stated up front

- **No attack/generator labels**, so the corpus cannot contribute a per-attack
  row; the breakdown is speaker + duration + speech fraction only.
- **4 s truncation** discards 6.51 h of spoof and 4.78 h of bonafide audio beyond
  the first window; long clips are represented by their first 4 s.
- **Class prior shift** (37% spoof) makes fixed-threshold rates descriptive only.
- **Clustered samples:** clips from the same speaker (and possibly the same
  source video, which is not identified) are correlated; the CI is
  speaker-clustered and the macro average weights speakers equally.
- **No source-video metadata:** near-duplicate content within a speaker cannot
  be identified beyond exact PCM duplicates (none found).
- **Label provenance:** labels are the authors' manual curation; no independent
  audit exists.
- **Single frozen model, deterministic eval:** no training-seed variance to
  average over.
- **External corpus outside `make audit-data`** (deferred, as for corpus #1).
- **License/consent:** scrape-derived audio; eval-only, never committed.
