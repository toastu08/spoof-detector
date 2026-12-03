# E2.1 — Cross-dataset evaluation (corpus #1: ASVspoof 2021 LA)

This directory holds the E2.1 cross-dataset evaluation. The live tracker is
[`E2.1_PROGRESS.md`](./E2.1_PROGRESS.md) — read that first. This README reports
the **first corpus** (ASVspoof 2021 LA, channel/telephony shift).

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

## Files

- `E2.1_PROGRESS.md` — live tracker (dataset list, status, benchmark table).
- `PREREGISTRATION.md` — question, contract, windowing, decision rules.
- `e2_1_la2021_RESULTS.md` / `e2_1_la2021_summary.csv` / `e2_1_la2021_per_attack.csv` —
  this corpus's numbers.
- `runs/asvspoof2021_la/<checkpoint>/` — `metrics.json`, per-clip `scores_*.csv`.
- `scripts/e2_1_{build_la2021_manifest,transcode_la2021,summarize_la2021}.py` —
  the pipeline.
