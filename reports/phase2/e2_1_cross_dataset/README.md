# E2.1 — Cross-dataset evaluation (corpus #1: ASVspoof 2021 LA; corpus #4: In-the-Wild)

This directory holds the E2.1 cross-dataset evaluation. The live tracker is
[`E2.1_PROGRESS.md`](./E2.1_PROGRESS.md) — read that first. This README reports
the two corpora scored so far: **corpus #1** (ASVspoof 2021 LA, channel/telephony
shift) and **corpus #4** (In-the-Wild, realistic scraped media).

**Metric contract (AGENTS.md G4).** Split = ASVspoof 2021 LA eval (full, pooled
181,566 = 18,452 bonafide / 163,114 spoof); attack subset A07–A19; EER/AUC are
*threshold-free* (primary). Fixed-threshold columns are descriptive operating
points (transferred 2019 dev thresholds 0.839741 / 0.752020), not tuned on this
corpus. Frozen E0.3 baseline, no fine-tuning, deterministic evaluation.

## Question

Does the frozen-baseline performance survive a change of **recording channel**?
ASVspoof 2021 LA is the 2019 LA eval content re-transmitted through telephony
codecs, so it isolates channel robustness without new attack families or new
bonafide content.

## Result

| Corpus | Split | Attack subset | Threshold | N (bon/spoof) | EER | AUC |
|---|---|---|---|---|---|---|
| 2019 LA eval (control) | eval | A07–A19 | threshold-free | 71,237 (7,355/63,882) | 11.50% | 0.9527 |
| **2021 LA eval** | eval (full) | A07–A19 | threshold-free | 181,566 (18,452/163,114) | **25.63%** | **0.8211** |

Weighted checkpoint: 2021 LA **25.18%** / **0.8248** (2019 control 11.13% /
0.9558). Full tables: `e2_1_la2021_RESULTS.md`, `e2_1_la2021_summary.csv`,
`e2_1_la2021_per_attack.csv`. Per-clip scores and `metrics.json` under
`runs/asvspoof2021_la/<checkpoint>/`.

## Breakdowns (unweighted, threshold-free EER)

| Axis | Best | Worst | Spread |
|---|---|---|---|
| Codec | `none` 15.5% | `pstn` 25.8% | `none` < `g722` 16.9% < `opus` 18.0% < `ulaw` 20.6% < `alaw` 21.8% < `gsm` 24.1% < `pstn` 25.8% |
| Subset | `eval` 23.5% | `hidden` 43.9% | `eval` 23.5%, `progress` 25.5%, `hidden`(trimmed) 43.9% |
| Transmission | `none` 15.5% | `mad_tx` 25.8% | `none` 15.5% < `sin_tx` 24.7% ≈ `ita_tx` 24.3% < `loc_tx` 25.0% < `mad_tx` 25.8% |
| Attack | `A09` 11.2% | `A17` 48.6% | `A17` ≫ `A18` 41.2% ≈ `A19` 42.9% > the rest (11–23%) |

## Interpretation

1. **Channel fragility confirmed.** Pooled EER roughly doubles (11.5% → 25.6%);
   AUC drops 0.95 → 0.82. The frozen model's decision is substantially carried by
   exact spectral texture that does not survive codec/telephony degradation.
2. **The `none` codec isolates the codec penalty.** The untransmitted condition
   scores 15.5%, closest to the in-domain figure; the six transmitted codecs add
   ~1.4–10.3 EER points on top, with `pstn`/`gsm` (narrowband, 8 kHz) hurting
   most and `g722`/`opus` (wideband) least — consistent with the 4 s mel being
   trained on 16 kHz wideband texture.
3. **Silence-cue cross-corpus signal.** The `hidden` subset (silence-trimmed
   `only_speech`) collapses to 43.9% vs 23.5% on untrimmed `eval`. This is
   consistent with E1.4's finding that the model leans on silence fraction — but
   the `hidden` subset is a distinct file set, so the comparison is *suggestive*,
   not a controlled trim ablation.
4. **Fixed-threshold collapse.** At the transferred 2019 dev threshold (0.839741),
   FPR is 62.3% and spoof recall 93.3%; at `p >= 0.5`, FPR 73.2%. The model
   becomes heavily spoof-leaning under channel shift — its scores are not
   calibrated across corpora (G5).
5. **A17 remains the hardest attack** (48.6% here vs 36.2% in-domain), and A18/A19
   also degrade sharply; the ordering of difficult attacks is preserved but the
   absolute level worsens.

## Caveats / threats to validity

- **Content overlap:** 2021 LA = 2019 LA eval content re-transmitted (same A07–A19
  attacks, same VCTK bonafide). This tests channel robustness, *not* generalisation
  to unseen attacks or speakers.
- **Re-encode step:** the original FLACs trip libsndfile 1.2.2 (`FLAC lost sync`);
  the pipeline scores lossless ffmpeg re-encodes (`data/derived/e2_1_la2021/flac/`).
  PCM is bit-identical (verified), so the preprocessing contract is unchanged.
- **Subset confound:** the `hidden`/`only_speech` subset is both trimmed *and* a
  distinct file set, so the 43.9% number conflates trimming with file identity.
- **`none` vs 2019 gap:** `none` (15.5%) is above the 2019 control (11.5%); this is
  a different (≈1/3) file subset, not an identical re-score.
- **Single frozen model, deterministic eval:** no confidence intervals; the
  threshold-free EER is exact for this corpus/model, but there is no training-seed
  variance to average over.
- **External corpus outside `make audit-data`** (deferred).

## Corpus #4 — In-the-Wild (2026-12-05)

**Metric contract (G4).** Split = In-the-Wild eval (full, pooled, 31,779 =
19,963 bonafide / 11,816 spoof); attack subset = *unknown (not provided by the
corpus)*; EER/AUC are threshold-free; the frozen E0.3 baseline with no
fine-tuning. The 95% CI is a speaker-clustered percentile bootstrap (10,000
resamples, seed 42). Manifest SHA-256
`643c2664624941f05b4a5248aad983aeb86075d4073ab5c4cad60a421e90ff56`. Git
commit `4504aed1025a9b41ffe16a938a324e96d3f9e364` (working tree dirty while the
E2.1 artifacts are uncommitted; each run's `metrics.json` records the exact
state). In-the-Wild has no attack/system labels, so no per-attack row exists.

### Result

| Corpus | Split | Attack subset | Threshold | N (bon/spoof) | EER | AUC |
|---|---|---|---|---|---|---|
| 2019 LA eval (control) | eval | A07–A19 | threshold-free | 71,237 (7,355/63,882) | 11.50% | 0.9527 |
| 2021 LA eval | eval (full) | A07–A19 | threshold-free | 181,566 (18,452/163,114) | 25.63% | 0.8211 |
| **In-the-Wild** | eval (full) | unknown | threshold-free | 31,779 (19,963/11,816) | **47.60%** | **0.5384** |

(95% CI, unweighted: EER 42.28–53.36%, AUC 0.4616–0.6116. Weighted checkpoint:
45.31% / 0.5649, EER CI 40.82–50.05%, AUC CI 0.5003–0.6289.) Full tables:
`e2_1_itw_RESULTS.md`, `e2_1_itw_summary.csv`, `e2_1_itw_per_speaker.csv`,
`e2_1_itw_silence.csv`, `e2_1_itw_scores.csv`; per-clip scores under
`runs/in_the_wild/<checkpoint>/`.

### Breakdowns (unweighted, threshold-free EER)

| Axis | Best | Worst | Spread |
|---|---|---|---|
| Speaker (stable, n≥20/class) | Louis Farrakhan 6.6% | Bob Ross 68.5% | speaker-macro 45.4%; individual 6.6–68.5% |
| Duration bucket | 4–6 s 46.4% | 2–3 s 49.2% | 44.9–49.2% across buckets; `[3,5] s` matched 47.4% |
| Speech-fraction quintile | q5 (most speech) 43.7% | q4 51.6% | not monotonic; q5 AUC 0.597, q4 0.488 |
| Speech-matched subset | content-only 47.7% | padded 48.3% | within ~0.7 points of pooled 47.6% |

### Interpretation

1. **The frozen baseline is at chance on In-the-Wild.** Pooled EER 47.6% and
   AUC 0.538 (weighted 45.3% / 0.565), with the EER CI spanning 50% and the
   weighted AUC CI starting at 0.500. The model has essentially no ranking
   ability on this corpus. This is the expected direction from the paper's
   ResNet18 + melspec + 4 s reference (83.0% ± 7.2 EER), but that number uses a
   repeat-short/random-crop-long protocol, so it is context, not a like-for-like
   comparison.
2. **Scores collapse to "spoof" rather than separating the classes.** The mean
   unweighted score is 0.871 (bonafide) vs 0.879 (spoof); 30.4% of bonafide and
   36.8% of spoof clips are saturated at ≥0.99. At the transferred 2019 dev
   threshold (0.839741) 75.0% of bonafide are flagged spoof (recall 76.6%);
   at `p >= 0.5` the FPR is 92.7%. Fixed-threshold transfer is unusable on this
   corpus; EER/AUC are the only meaningful read.
3. **The near-chance result is not a padding/duration artifact.** The canonical
   4 s window is class-confounded (67.8% of bonafide vs 49.4% of spoof clips are
   <4 s), but the duration-matched `[3,5] s` EER is 47.4% and the
   speech-fraction-matched EER is 48.3%, both within ~1 point of the pooled
   47.6%. Score-vs-padding correlation is ~0 (ρ = −0.003). The controls do not
   rescue the model, and they do not inflate it.
4. **The E1.4 silence cue does not reproduce as a class cue.** Content-only
   speech fraction is almost identical across classes (0.843 bonafide vs 0.843
   spoof), so the natural non-speech content is not class-correlated here. The
   padded speech fraction does differ (0.621 vs 0.695), but that is the padding
   difference, and it does not drive the scores. Score-vs-content-speech
   correlation is +0.25 within **both** classes — a within-class score
   modulation, not a portable discriminator. This is a clean negative answer to
   the E1.4 cross-corpus question: the in-domain silence association does not
   survive as a shortcut on this corpus.
5. **Speaker heterogeneity is extreme and the pooled number hides it.** Per-
   speaker EER ranges from 6.6% (Louis Farrakhan, 302/108) to 68.5% (Bob Ross,
   60/48) across the 39 speakers with ≥20 clips/class; the speaker-macro EER is
   45.4%. Several speakers are strongly anti-correlated (AUC < 0.3), so a single
   headline number should not be read as "the model works for some speakers".
   The speaker-clustered CI (42.3–53.4%) reflects 54 clusters, not 31,779
   independent samples.

### Caveats / threats to validity

- **No attack/generator labels** in the released metadata, so the corpus cannot
  contribute a per-attack row or a generator-family breakdown.
- **First-4 s truncation** discards 6.51 h of spoof and 4.78 h of bonafide audio
  (clips up to 25 s); long clips are represented by their first window. The
  paper's full-length and repeat/crop protocols are different.
- **`speech_fraction_content` is a whole-clip covariate**: for clips longer than
  4 s it is not restricted to the first model window, so the content-fraction
  correlations are slightly misaligned for that subset.
- **Class prior** is 37% spoof, vs 90% in the 2019 eval, so fixed-threshold
  FPR/recall are descriptive and not comparable across corpora.
- **Clustered samples:** clips cluster by speaker, and source-video grouping is
  not identified, so the CI and macro average are the defensible summaries.
- **Scores are uncalibrated** (G5); the saturated distribution is a diagnostic,
  not evidence of confidence.
- **Single frozen model, deterministic inference:** only sampling/clustering
  uncertainty is quantified; no training-seed variance.
- **External corpus outside `make audit-data`**; the local tree was CRC32-
  verified byte-identical to the official HF zip on 2026-12-05, and the audio
  stays gitignored (eval-only; scrape-derived).
- **Label provenance** is the authors' manual curation; no independent audit.

`e2_1_itw_PREREGISTRATION.md` fixes the question, contract, windowing,
analyses and decision rules that were written before scoring.

## Files

- `E2.1_PROGRESS.md` — live tracker (dataset list, status, benchmark table).
- `PREREGISTRATION.md` — corpus #1 question, contract, windowing, decision rules.
- `e2_1_la2021_RESULTS.md` / `e2_1_la2021_summary.csv` / `e2_1_la2021_per_attack.csv` —
  corpus #1 numbers.
- `runs/asvspoof2021_la/<checkpoint>/` — `metrics.json`, per-clip `scores_*.csv`.
- `scripts/e2_1_{build_la2021_manifest,transcode_la2021,summarize_la2021}.py` —
  the corpus #1 pipeline.
- `e2_1_itw_PREREGISTRATION.md` — corpus #4 question, contract, controls and
  decision rules, written before scoring.
- `e2_1_itw_RESULTS.md` / `e2_1_itw_summary.csv` / `e2_1_itw_per_speaker.csv` /
  `e2_1_itw_silence.csv` / `e2_1_itw_scores.csv` — corpus #4 numbers.
- `runs/in_the_wild/<checkpoint>/` — `metrics.json`, per-clip
  `scores_in_the_wild.csv`.
- `scripts/e2_1_{build_itw_manifest,summarize_itw}.py` — the corpus #4 pipeline;
  `manifests/e2_1_in_the_wild.meta.json` is the tracked provenance record.
