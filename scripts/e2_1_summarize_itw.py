#!/usr/bin/env python3
"""Aggregate the E2.1 In-the-Wild evaluation into breakdown tables.

Reads the harness output written by::

    python -m spoof_detection.evaluate \
        --manifest manifests/e2_1_in_the_wild.csv --source audio ...

which produces, per checkpoint::

    <runs-root>/<checkpoint-stem>/metrics.json
    <runs-root>/<checkpoint-stem>/scores_in_the_wild.csv

and joins the per-clip scores back to the manifest's duration and speech-
fraction covariates to write::

    <output-root>/e2_1_itw_summary.csv       pooled + duration/speech breakdowns
    <output-root>/e2_1_itw_per_speaker.csv   per-speaker EER/AUC
    <output-root>/e2_1_itw_silence.csv       E1.4 speech-fraction diagnostics
    <output-root>/e2_1_itw_scores.csv        per-class score distributions
    <output-root>/e2_1_itw_RESULTS.md        human-readable comparison

Every row keeps the G4 metric contract.  EER/AUC are threshold-free.  The fixed
threshold columns use `p >= 0.5` and the transferred 2019 dev thresholds and are
descriptive operating points, not thresholds tuned on this corpus.  The pooled
95% CI is a speaker-clustered percentile bootstrap (10,000 resamples, seed 42)
because clips cluster by speaker.

In-the-Wild has no attack/system labels, so there is no per-attack table: the
metric contract records the attack subset as "unknown (not provided by the
corpus)" and the breakdown axes are speaker, duration and speech fraction.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from spoof_detection.dataset import sha256_file  # noqa: E402
from spoof_detection.metrics import (  # noqa: E402
    compute_auc,
    compute_eer,
    compute_threshold_metrics,
)

DEFAULT_RUNS_ROOT = "reports/phase2/e2_1_cross_dataset/runs/in_the_wild"
DEFAULT_MANIFEST = "manifests/e2_1_in_the_wild.csv"
DEFAULT_OUTPUT_ROOT = "reports/phase2/e2_1_cross_dataset"

# Transferred 2019 dev-selected EER thresholds, keyed by checkpoint stem.
CHECKPOINT_THRESHOLDS: dict[str, float] = {
    "best_audio_spoof_model_unweighted": 0.839741,
    "best_audio_spoof_model_weighted": 0.752020,
}

DURATION_BUCKETS = ("<2s", "2-3s", "3-4s", "4-6s", ">=6s")
DURATION_SUBSETS = (("[3,5] s", 3.0, 5.0), ("[3.5,4.5] s", 3.5, 4.5))
SPEECH_QUINTILES = 5
STABLE_MIN_PER_CLASS = 20
SPEECH_VARIABLES = ("speech_fraction_padded", "speech_fraction_content")

SUMMARY_COLUMNS = [
    "checkpoint",
    "axis",
    "group",
    "n_total",
    "n_bonafide",
    "n_spoof",
    "eer",
    "auc",
    "eer_ci_low",
    "eer_ci_high",
    "auc_ci_low",
    "auc_ci_high",
    "note",
]

SPEAKER_COLUMNS = [
    "checkpoint",
    "speaker_id",
    "n_bonafide",
    "n_spoof",
    "n_minority",
    "stable",
    "eer",
    "auc",
    "spoof_recall_at_0.5",
    "bonafide_recall_at_0.5",
]

SILENCE_COLUMNS = [
    "checkpoint",
    "analysis",
    "variable",
    "group",
    "metric",
    "value",
    "n_total",
    "n_bonafide",
    "n_spoof",
    "eer",
    "auc",
    "note",
]

SCORE_COLUMNS = [
    "checkpoint",
    "label",
    "n",
    "mean",
    "median",
    "p10",
    "p90",
    "fraction_ge_0.5",
    "fraction_ge_0.99",
]


def _resolve(path: str | Path, repo_root: Path) -> Path:
    path = Path(path)
    if not path.is_absolute():
        path = repo_root / path
    return path.resolve()


def _float(value: object) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _fmt(value: object, digits: int = 4) -> str:
    numeric = _float(value)
    return "n/a" if numeric is None else f"{numeric:.{digits}f}"


def _pct(value: object, digits: int = 2) -> str:
    numeric = _float(value)
    return "n/a" if numeric is None else f"{100.0 * numeric:.{digits}f}%"


def _load_scores(run_dir: Path, split: str) -> pd.DataFrame:
    score_path = run_dir / f"scores_{split}.csv"
    if not score_path.is_file():
        raise FileNotFoundError(f"score CSV not found: {score_path}")
    frame = pd.read_csv(score_path)
    required = {"clip_id", "score", "label", "speaker_id"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{score_path} is missing columns: {sorted(missing)}")
    frame["clip_id"] = frame["clip_id"].astype(str)
    return frame


def _group_metrics(group: pd.DataFrame) -> dict[str, object]:
    """Return threshold-free EER/AUC + counts for one labelled score group."""
    spoof = group.loc[group["label"] == 1, "score"].to_numpy(dtype=float)
    bonafide = group.loc[group["label"] == 0, "score"].to_numpy(dtype=float)
    row: dict[str, object] = {
        "n_total": int(len(group)),
        "n_bonafide": int(bonafide.size),
        "n_spoof": int(spoof.size),
        "eer": None,
        "auc": None,
    }
    if spoof.size and bonafide.size:
        row["eer"] = compute_eer(spoof, bonafide).eer
        row["auc"] = compute_auc(spoof, bonafide)
    return row


def _duration_bucket(value: float) -> str:
    if value < 2.0:
        return "<2s"
    if value < 3.0:
        return "2-3s"
    if value < 4.0:
        return "3-4s"
    if value < 6.0:
        return "4-6s"
    return ">=6s"


def _spearman(x: pd.Series, y: pd.Series) -> float | None:
    """Rank correlation without requiring scipy."""
    mask = x.notna() & y.notna()
    xv = x[mask]
    yv = y[mask]
    if len(xv) < 3 or xv.nunique() < 2 or yv.nunique() < 2:
        return None
    xr = xv.rank(method="average").to_numpy(dtype=float)
    yr = yv.rank(method="average").to_numpy(dtype=float)
    return float(np.corrcoef(xr, yr)[0, 1])


def _bootstrap_ci(
    frame: pd.DataFrame,
    n_boot: int,
    seed: int,
) -> dict[str, float | None]:
    """Speaker-clustered percentile bootstrap CI for pooled EER and AUC."""
    if n_boot <= 0:
        return {
            "eer_ci_low": None,
            "eer_ci_high": None,
            "auc_ci_low": None,
            "auc_ci_high": None,
        }
    speakers = sorted(frame["speaker_id"].astype(str).unique())
    spoof_arrays: list[np.ndarray] = []
    bonafide_arrays: list[np.ndarray] = []
    for speaker in speakers:
        subset = frame[frame["speaker_id"] == speaker]
        spoof_arrays.append(
            subset.loc[subset["label"] == 1, "score"].to_numpy(dtype=float)
        )
        bonafide_arrays.append(
            subset.loc[subset["label"] == 0, "score"].to_numpy(dtype=float)
        )

    rng = np.random.default_rng(seed)
    eers = np.empty(n_boot, dtype=float)
    aucs = np.empty(n_boot, dtype=float)
    n_speakers = len(speakers)
    for index in range(n_boot):
        picks = rng.integers(0, n_speakers, size=n_speakers)
        spoof = np.concatenate([spoof_arrays[pick] for pick in picks])
        bonafide = np.concatenate([bonafide_arrays[pick] for pick in picks])
        if not spoof.size or not bonafide.size:
            eers[index] = np.nan
            aucs[index] = np.nan
            continue
        eers[index] = compute_eer(spoof, bonafide).eer
        aucs[index] = compute_auc(spoof, bonafide)

    eers = eers[np.isfinite(eers)]
    aucs = aucs[np.isfinite(aucs)]
    return {
        "eer_ci_low": float(np.percentile(eers, 2.5)),
        "eer_ci_high": float(np.percentile(eers, 97.5)),
        "auc_ci_low": float(np.percentile(aucs, 2.5)),
        "auc_ci_high": float(np.percentile(aucs, 97.5)),
    }


def _speaker_rows(
    checkpoint: str,
    joined: pd.DataFrame,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for speaker, group in joined.groupby("speaker_id", sort=True):
        spoof = group.loc[group["label"] == 1, "score"].to_numpy(dtype=float)
        bonafide = group.loc[group["label"] == 0, "score"].to_numpy(dtype=float)
        row: dict[str, object] = {
            "checkpoint": checkpoint,
            "speaker_id": str(speaker),
            "n_bonafide": int(bonafide.size),
            "n_spoof": int(spoof.size),
            "n_minority": int(min(bonafide.size, spoof.size)),
            "stable": bool(
                min(bonafide.size, spoof.size) >= STABLE_MIN_PER_CLASS
            ),
            "eer": None,
            "auc": None,
            "spoof_recall_at_0.5": (
                float((spoof >= 0.5).mean()) if spoof.size else None
            ),
            "bonafide_recall_at_0.5": (
                float((bonafide < 0.5).mean()) if bonafide.size else None
            ),
        }
        if spoof.size and bonafide.size:
            row["eer"] = compute_eer(spoof, bonafide).eer
            row["auc"] = compute_auc(spoof, bonafide)
        rows.append(row)
    return rows


def _macro_row(
    group: str,
    subset: pd.DataFrame,
) -> dict[str, object]:
    eers = subset["eer"].dropna().to_numpy(dtype=float)
    aucs = subset["auc"].dropna().to_numpy(dtype=float)
    return {
        "axis": "speaker_macro",
        "group": group,
        "n_total": int(subset["n_bonafide"].sum() + subset["n_spoof"].sum()),
        "n_bonafide": int(subset["n_bonafide"].sum()),
        "n_spoof": int(subset["n_spoof"].sum()),
        "eer": float(eers.mean()) if eers.size else None,
        "auc": float(aucs.mean()) if aucs.size else None,
        "note": "macro average over speakers; not a pooled EER",
    }


def _matched_speech_subset(
    frame: pd.DataFrame,
    variable: str,
    n_bins: int,
) -> tuple[pd.DataFrame, int]:
    """Class-balanced subsample within quantile bins of ``variable``."""
    bins = pd.qcut(
        frame[variable],
        q=n_bins,
        labels=False,
        duplicates="drop",
    )
    keep: list[int] = []
    used_bins = 0
    for bin_id in sorted(bins.dropna().unique()):
        subset = frame[bins == bin_id]
        bonafide = subset.index[subset["label"] == 0]
        spoof = subset.index[subset["label"] == 1]
        count = min(len(bonafide), len(spoof))
        if count == 0:
            continue
        keep.extend(bonafide[:count].tolist())
        keep.extend(spoof[:count].tolist())
        used_bins += 1
    return frame.loc[sorted(keep)], used_bins


def _summary_rows(
    checkpoint: str,
    joined: pd.DataFrame,
    speakers: pd.DataFrame,
    n_boot: int,
    seed: int,
) -> tuple[list[dict[str, object]], dict[str, object], dict[str, object]]:
    rows: list[dict[str, object]] = []
    overall = _group_metrics(joined)
    pooled_ci = _bootstrap_ci(joined, n_boot, seed)
    rows.append(
        {
            "checkpoint": checkpoint,
            "axis": "overall",
            "group": "-",
            **overall,
            **pooled_ci,
            "note": "pooled; CI is speaker-clustered bootstrap",
        }
    )

    for bucket in DURATION_BUCKETS:
        group = joined[joined["duration_bucket"] == bucket]
        rows.append(
            {
                "checkpoint": checkpoint,
                "axis": "duration_bucket",
                "group": bucket,
                **_group_metrics(group),
                "note": "",
            }
        )

    for label, mask in (
        ("padded (<4 s)", joined["duration_sec"] < 4.0),
        ("not padded (>=4 s)", joined["duration_sec"] >= 4.0),
    ):
        rows.append(
            {
                "checkpoint": checkpoint,
                "axis": "duration_side",
                "group": label,
                **_group_metrics(joined[mask]),
                "note": "padding/truncation control",
            }
        )

    for label, low, high in DURATION_SUBSETS:
        group = joined[
            (joined["duration_sec"] >= low) & (joined["duration_sec"] <= high)
        ]
        rows.append(
            {
                "checkpoint": checkpoint,
                "axis": "duration_subset",
                "group": label,
                **_group_metrics(group),
                "note": "duration-matched control",
            }
        )

    quintiles = pd.qcut(
        joined["speech_fraction_padded"],
        q=SPEECH_QUINTILES,
        labels=False,
        duplicates="drop",
    )
    for bin_id in sorted(quintiles.dropna().unique()):
        group = joined[quintiles == bin_id]
        rows.append(
            {
                "checkpoint": checkpoint,
                "axis": "speech_fraction_padded_quintile",
                "group": f"q{int(bin_id) + 1}",
                **_group_metrics(group),
                "note": (
                    f"fraction range {group['speech_fraction_padded'].min():.3f}"
                    f"-{group['speech_fraction_padded'].max():.3f}"
                ),
            }
        )

    for variable, label in (
        ("speech_fraction_padded", "padded"),
        ("speech_fraction_content", "content"),
    ):
        matched, used_bins = _matched_speech_subset(
            joined, variable, SPEECH_QUINTILES
        )
        rows.append(
            {
                "checkpoint": checkpoint,
                "axis": "speech_fraction_matched",
                "group": label,
                **_group_metrics(matched),
                "note": (
                    f"class-balanced within {used_bins} quantile bins of "
                    f"{variable}"
                ),
            }
        )

    stable = speakers[speakers["stable"]]
    rows.append(
        {
            "checkpoint": checkpoint,
            **_macro_row("stable_>=20_per_class", stable),
        }
    )
    rows.append(
        {
            "checkpoint": checkpoint,
            **_macro_row("all_speakers", speakers),
        }
    )
    for row in rows:
        row.setdefault("eer_ci_low", None)
        row.setdefault("eer_ci_high", None)
        row.setdefault("auc_ci_low", None)
        row.setdefault("auc_ci_high", None)

    return rows, overall, pooled_ci


def _silence_rows(
    checkpoint: str,
    joined: pd.DataFrame,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []

    # Class-wise distributions.
    for variable in (*SPEECH_VARIABLES, "padding_fraction", "duration_sec"):
        for label, value in (("bonafide", 0), ("spoof", 1)):
            series = joined.loc[joined["label"] == value, variable].dropna()
            if series.empty:
                continue
            for metric, number in (
                ("mean", float(series.mean())),
                ("median", float(series.median())),
                ("p10", float(series.quantile(0.10))),
                ("p90", float(series.quantile(0.90))),
            ):
                rows.append(
                    {
                        "checkpoint": checkpoint,
                        "analysis": "distribution",
                        "variable": variable,
                        "group": label,
                        "metric": metric,
                        "value": number,
                        "n_total": int(len(joined)),
                        "n_bonafide": int((joined["label"] == 0).sum()),
                        "n_spoof": int((joined["label"] == 1).sum()),
                        "eer": None,
                        "auc": None,
                        "note": "",
                    }
                )

    # Score-vs-covariate rank correlations, pooled and within label.
    for variable in (*SPEECH_VARIABLES, "padding_fraction", "duration_sec"):
        for group_label, subset in (
            ("all", joined),
            ("bonafide", joined[joined["label"] == 0]),
            ("spoof", joined[joined["label"] == 1]),
        ):
            rows.append(
                {
                    "checkpoint": checkpoint,
                    "analysis": "spearman",
                    "variable": variable,
                    "group": group_label,
                    "metric": "rho",
                    "value": _spearman(subset[variable], subset["score"]),
                    "n_total": int(len(subset)),
                    "n_bonafide": int((subset["label"] == 0).sum()),
                    "n_spoof": int((subset["label"] == 1).sum()),
                    "eer": None,
                    "auc": None,
                    "note": "rank correlation of score with the covariate",
                }
            )

    # EER by speech-fraction quintile (reuses the summary quintile split).
    quintiles = pd.qcut(
        joined["speech_fraction_padded"],
        q=SPEECH_QUINTILES,
        labels=False,
        duplicates="drop",
    )
    for bin_id in sorted(quintiles.dropna().unique()):
        subset = joined[quintiles == bin_id]
        metrics = _group_metrics(subset)
        rows.append(
            {
                "checkpoint": checkpoint,
                "analysis": "quintile",
                "variable": "speech_fraction_padded",
                "group": f"q{int(bin_id) + 1}",
                "metric": "eer_auc",
                "value": None,
                **metrics,
                "note": (
                    f"fraction range {subset['speech_fraction_padded'].min():.3f}"
                    f"-{subset['speech_fraction_padded'].max():.3f}"
                ),
            }
        )

    # Class-balanced speech-fraction-matched subsets.
    for variable, label in (
        ("speech_fraction_padded", "padded"),
        ("speech_fraction_content", "content"),
    ):
        matched, used_bins = _matched_speech_subset(
            joined, variable, SPEECH_QUINTILES
        )
        metrics = _group_metrics(matched)
        rows.append(
            {
                "checkpoint": checkpoint,
                "analysis": "matched",
                "variable": variable,
                "group": label,
                "metric": "eer_auc",
                "value": None,
                **metrics,
                "note": f"class-balanced within {used_bins} quantile bins",
            }
        )
    return rows


def _score_rows(checkpoint: str, joined: pd.DataFrame) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for label, value in (("bonafide", 0), ("spoof", 1)):
        scores = joined.loc[joined["label"] == value, "score"].to_numpy(
            dtype=float
        )
        rows.append(
            {
                "checkpoint": checkpoint,
                "label": label,
                "n": int(scores.size),
                "mean": float(scores.mean()),
                "median": float(np.median(scores)),
                "p10": float(np.percentile(scores, 10)),
                "p90": float(np.percentile(scores, 90)),
                "fraction_ge_0.5": float((scores >= 0.5).mean()),
                "fraction_ge_0.99": float((scores >= 0.99).mean()),
            }
        )
    return rows


def _pooled_row(
    checkpoint: str,
    joined: pd.DataFrame,
    metrics: dict[str, object],
    ci: dict[str, float | None],
) -> dict[str, object]:
    y = joined["label"].to_numpy(dtype=int)
    scores = joined["score"].to_numpy(dtype=float)
    fixed = compute_threshold_metrics(y, scores, 0.5)
    dev_threshold = CHECKPOINT_THRESHOLDS.get(checkpoint)
    dev = (
        compute_threshold_metrics(y, scores, dev_threshold)
        if dev_threshold is not None
        else {}
    )
    return {
        "checkpoint": checkpoint,
        "eer": metrics["eer"],
        "auc": metrics["auc"],
        **ci,
        "dev_threshold": dev_threshold,
        "fpr_at_0.5": fixed.get("false_positive_rate"),
        "spoof_recall_at_0.5": fixed.get("spoof_recall"),
        "fpr_at_dev": dev.get("false_positive_rate"),
        "spoof_recall_at_dev": dev.get("spoof_recall"),
        "checkpoint_sha256": None,
    }


def _results_markdown(
    pooled: pd.DataFrame,
    summary: pd.DataFrame,
    speakers: pd.DataFrame,
    silence: pd.DataFrame,
    scores: pd.DataFrame,
    manifest_sha256: str,
    bootstrap: int,
    seed: int,
    git_commit: str | None,
    git_dirty: bool | None,
) -> str:
    lines: list[str] = []
    lines.append("# E2.1 — In-the-Wild cross-dataset results\n")
    checkpoint_shas = ", ".join(
        f"`{row['checkpoint']}` `{(row['checkpoint_sha256'] or 'n/a')[:12]}…`"
        for _, row in pooled.iterrows()
    )
    lines.append(
        "Generated by `scripts/e2_1_summarize_itw.py`. **Metric contract:** "
        "split = In-the-Wild eval (full, pooled, 31,779 = 19,963 bonafide / "
        "11,816 spoof); attack subset = *unknown (not provided by the corpus)*; "
        "EER/AUC are *threshold-free*; the frozen E0.3 baseline has no "
        "fine-tuning. The pooled 95% CI is a speaker-clustered percentile "
        f"bootstrap ({bootstrap:,} resamples, seed {seed}). Manifest SHA-256: "
        f"`{manifest_sha256}`. Git commit: `{git_commit or 'unknown'}` "
        f"(dirty: {git_dirty}). Checkpoints: {checkpoint_shas}. Fixed-threshold "
        "columns are descriptive (transferred 2019 dev thresholds and "
        "`p >= 0.5`), not tuned here.\n"
    )

    lines.append("## Pooled + fixed-threshold\n")
    lines.append(
        "| Checkpoint | dev_thr | EER | 95% CI (EER) | AUC | 95% CI (AUC) | "
        "FPR@0.5 | Spoof recall@0.5 | FPR@dev_thr | Spoof recall@dev_thr |"
    )
    lines.append("|---|---:|---:|---|---:|---|---:|---:|---:|---:|")
    for _, row in pooled.iterrows():
        ci_eer = (
            f"{_pct(row['eer_ci_low'])}–{_pct(row['eer_ci_high'])}"
            if _float(row["eer_ci_low"]) is not None
            else "n/a"
        )
        ci_auc = (
            f"{_fmt(row['auc_ci_low'])}–{_fmt(row['auc_ci_high'])}"
            if _float(row["auc_ci_low"]) is not None
            else "n/a"
        )
        lines.append(
            f"| `{row['checkpoint']}` | {_fmt(row['dev_threshold'], 6)} | "
            f"{_pct(row['eer'])} | {ci_eer} | {_fmt(row['auc'])} | {ci_auc} | "
            f"{_pct(row['fpr_at_0.5'])} | {_pct(row['spoof_recall_at_0.5'])} | "
            f"{_pct(row['fpr_at_dev'])} | {_pct(row['spoof_recall_at_dev'])} |"
        )
    lines.append("")

    lines.append("## Per-class score distributions (saturation check)\n")
    lines.append(
        "| Checkpoint | Label | n | Mean | Median | p10 | p90 | "
        "Frac >= 0.5 | Frac >= 0.99 |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for _, row in scores.iterrows():
        lines.append(
            f"| `{row['checkpoint']}` | {row['label']} | {int(row['n'])} | "
            f"{_fmt(row['mean'])} | {_fmt(row['median'])} | "
            f"{_fmt(row['p10'])} | {_fmt(row['p90'])} | "
            f"{_pct(row['fraction_ge_0.5'])} | "
            f"{_pct(row['fraction_ge_0.99'])} |"
        )
    lines.append("")

    lines.append("## Per-speaker summary\n")
    macro = summary[summary["axis"] == "speaker_macro"]
    lines.append("| Checkpoint | Group | Speakers | n (bon/spoof) | Macro EER | Macro AUC |")
    lines.append("|---|---|---:|---:|---:|---:|")
    speaker_counts = speakers.groupby("checkpoint")["speaker_id"].nunique()
    for _, row in macro.iterrows():
        if row["group"] == "stable_>=20_per_class":
            n_speakers = int(
                speakers[
                    (speakers["checkpoint"] == row["checkpoint"])
                    & (speakers["stable"])
                ].shape[0]
            )
        else:
            n_speakers = int(speaker_counts.get(row["checkpoint"], 0))
        lines.append(
            f"| `{row['checkpoint']}` | {row['group']} | {n_speakers} | "
            f"{row['n_total']} ({row['n_bonafide']}/{row['n_spoof']}) | "
            f"{_pct(row['eer'])} | {_fmt(row['auc'])} |"
        )
    lines.append("")
    lines.append(
        "Per-speaker EER uses same-speaker bonafide clips as negatives. The "
        f"macro average weights speakers equally; `stable` requires "
        f">= {STABLE_MIN_PER_CLASS} clips per class. Full table: "
        "`e2_1_itw_per_speaker.csv`.\n"
    )

    lines.append("### Best and worst stable speakers (unweighted checkpoint)\n")
    primary = str(pooled.iloc[0]["checkpoint"]) if not pooled.empty else ""
    stable = speakers[
        (speakers["checkpoint"] == primary)
        & (speakers["stable"])
        & speakers["eer"].notna()
    ].sort_values("eer")
    if not stable.empty:
        lines.append("| Speaker | n (bon/spoof) | EER | AUC |")
        lines.append("|---|---:|---:|---:|")
        selection = pd.concat([stable.head(5), stable.tail(5)])
        for _, row in selection.iterrows():
            lines.append(
                f"| {row['speaker_id']} | {row['n_bonafide']}/{row['n_spoof']} | "
                f"{_pct(row['eer'])} | {_fmt(row['auc'])} |"
            )
    lines.append("")

    lines.append("## Duration breakdown\n")
    for axis, title in (
        ("duration_bucket", "Duration buckets"),
        ("duration_side", "Padded vs not padded (4 s rule)"),
        ("duration_subset", "Duration-matched subsets"),
    ):
        lines.append(f"### {title}\n")
        lines.append("| Checkpoint | Group | n (bon/spoof) | EER | AUC |")
        lines.append("|---|---|---:|---:|---:|")
        subset = summary[summary["axis"] == axis]
        for _, row in subset.iterrows():
            lines.append(
                f"| `{row['checkpoint']}` | {row['group']} | "
                f"{row['n_total']} ({row['n_bonafide']}/{row['n_spoof']}) | "
                f"{_pct(row['eer'])} | {_fmt(row['auc'])} |"
            )
        lines.append("")

    lines.append("## E1.4 silence / non-speech diagnostics\n")
    lines.append("### Class-wise distributions\n")
    lines.append(
        "| Checkpoint | Variable | Label | Mean | Median | p10 | p90 |"
    )
    lines.append("|---|---|---|---:|---:|---:|---:|")
    distributions = silence[silence["analysis"] == "distribution"]
    for (checkpoint, variable, group), subset in distributions.groupby(
        ["checkpoint", "variable", "group"], sort=True
    ):
        values = dict(zip(subset["metric"], subset["value"], strict=True))
        lines.append(
            f"| `{checkpoint}` | {variable} | {group} | "
            f"{_fmt(values.get('mean'))} | {_fmt(values.get('median'))} | "
            f"{_fmt(values.get('p10'))} | {_fmt(values.get('p90'))} |"
        )
    lines.append("")
    lines.append(
        "`speech_fraction_padded` is the E1.4 definition on the model input "
        "(zero padding counts as non-speech). `speech_fraction_content` uses the "
        "unpadded clip, separating natural silence from padding; for clips "
        "longer than 4 s it covers the whole clip, not just the first model "
        "window, so its correlation with the score mixes a whole-clip covariate "
        "with a first-window score.\n"
    )

    lines.append("### Score-vs-covariate rank correlations\n")
    lines.append("| Checkpoint | Variable | Group | Spearman rho |")
    lines.append("|---|---|---|---:|")
    correlations = silence[silence["analysis"] == "spearman"]
    for _, row in correlations.iterrows():
        lines.append(
            f"| `{row['checkpoint']}` | {row['variable']} | {row['group']} | "
            f"{_fmt(row['value'])} |"
        )
    lines.append("")

    lines.append("### EER by speech-fraction quintile (padded)\n")
    lines.append("| Checkpoint | Quintile | n (bon/spoof) | EER | AUC |")
    lines.append("|---|---|---:|---:|---:|")
    quintiles = silence[silence["analysis"] == "quintile"]
    for _, row in quintiles.iterrows():
        lines.append(
            f"| `{row['checkpoint']}` | {row['group']} | "
            f"{row['n_total']} ({row['n_bonafide']}/{row['n_spoof']}) | "
            f"{_pct(row['eer'])} | {_fmt(row['auc'])} |"
        )
    lines.append("")

    lines.append("### Class-balanced speech-fraction-matched subsets\n")
    lines.append("| Checkpoint | Variable | n (bon/spoof) | EER | AUC |")
    lines.append("|---|---|---:|---:|---:|")
    matched = silence[silence["analysis"] == "matched"]
    for _, row in matched.iterrows():
        lines.append(
            f"| `{row['checkpoint']}` | {row['variable']} | "
            f"{row['n_total']} ({row['n_bonafide']}/{row['n_spoof']}) | "
            f"{_pct(row['eer'])} | {_fmt(row['auc'])} |"
        )
    lines.append("")

    lines.append("## Caveats\n")
    lines.append(
        "- No attack/system labels exist, so no per-attack row is possible.\n"
        "- The canonical 4 s window is class-confounded (more bonafide clips are "
        "short and padded); the duration breakdown and matched subsets are the "
        "controls.\n"
        "- The class prior is 37% spoof vs 90% in the 2019 eval, so fixed-"
        "threshold FPR/recall are not comparable across corpora. EER/AUC are "
        "primary.\n"
        "- Scores are uncalibrated (G5); the saturated score distribution is a "
        "diagnostic, not evidence of confidence.\n"
        "- `speech_fraction_content` is a whole-clip covariate; for long clips "
        "it is not restricted to the first 4 s the model sees, so the content-"
        "fraction correlations are slightly misaligned for that subset.\n"
        "- Single frozen model, deterministic inference: only the speaker-"
        "clustered sampling uncertainty is quantified.\n"
        "- The literature reference (ResNet18 + melspec + 4 s = 83.0% ± 7.2 "
        "EER) uses a repeat-short/random-crop-long protocol, not this pad/"
        "truncate chain, so it is a context point, not a like-for-like "
        "comparison.\n"
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs-root",
        default=DEFAULT_RUNS_ROOT,
        help=f"harness output root (default: {DEFAULT_RUNS_ROOT})",
    )
    parser.add_argument(
        "--manifest",
        default=DEFAULT_MANIFEST,
        help=f"In-the-Wild manifest (default: {DEFAULT_MANIFEST})",
    )
    parser.add_argument(
        "--output-root",
        default=DEFAULT_OUTPUT_ROOT,
        help=f"report output root (default: {DEFAULT_OUTPUT_ROOT})",
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=10_000,
        help="speaker-clustered bootstrap resamples; 0 disables (default: 10000)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="bootstrap RNG seed (default: 42)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = REPO_ROOT
    runs_root = _resolve(args.runs_root, repo_root)
    manifest_path = _resolve(args.manifest, repo_root)
    output_root = _resolve(args.output_root, repo_root)
    output_root.mkdir(parents=True, exist_ok=True)

    if not runs_root.is_dir():
        print(f"runs root not found: {runs_root}", file=sys.stderr)
        return 1
    manifest = pd.read_csv(manifest_path)
    manifest["audio_file_name"] = manifest["audio_file_name"].astype(str)

    summary_rows: list[dict[str, object]] = []
    speaker_rows: list[dict[str, object]] = []
    silence_rows: list[dict[str, object]] = []
    score_rows: list[dict[str, object]] = []
    pooled_rows: list[dict[str, object]] = []
    run_git: dict[str, object] = {}

    run_dirs = sorted(p for p in runs_root.iterdir() if p.is_dir())
    for run_dir in run_dirs:
        metrics_path = run_dir / "metrics.json"
        if not metrics_path.is_file():
            print(f"warning: no metrics.json in {run_dir}", file=sys.stderr)
            continue
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        if not run_git:
            run_git = metrics.get("git") or {}
        splits = metrics.get("splits") or {}
        if len(splits) != 1:
            print(
                f"warning: expected one split in {metrics_path}, "
                f"found {len(splits)}",
                file=sys.stderr,
            )
        if not splits:
            continue
        split = next(iter(splits))
        checkpoint = run_dir.name

        scores = _load_scores(run_dir, split)
        joined = scores.merge(
            manifest[
                [
                    "audio_file_name",
                    "duration_sec",
                    "padding_sec",
                    "speech_fraction_padded",
                    "speech_fraction_content",
                ]
            ],
            left_on="clip_id",
            right_on="audio_file_name",
            how="left",
            validate="1:1",
        )
        if joined["duration_sec"].isna().any():
            raise ValueError(
                f"{metrics_path}: scores do not match the manifest clip IDs"
            )
        joined["duration_bucket"] = joined["duration_sec"].map(_duration_bucket)
        joined["padding_fraction"] = joined["padding_sec"] / 4.0

        checkpoint_speakers = pd.DataFrame(
            _speaker_rows(checkpoint, joined)
        )
        rows, overall, pooled_ci = _summary_rows(
            checkpoint,
            joined,
            checkpoint_speakers,
            args.bootstrap,
            args.seed,
        )
        summary_rows.extend(rows)
        speaker_rows.extend(checkpoint_speakers.to_dict("records"))
        silence_rows.extend(_silence_rows(checkpoint, joined))
        score_rows.extend(_score_rows(checkpoint, joined))

        pooled = _pooled_row(checkpoint, joined, overall, pooled_ci)
        pooled["checkpoint_sha256"] = (
            (metrics.get("checkpoint") or {}).get("sha256")
        )
        pooled_rows.append(pooled)

    if not summary_rows:
        print("no runs found; nothing to summarize", file=sys.stderr)
        return 1

    summary = pd.DataFrame(summary_rows)[SUMMARY_COLUMNS]
    speakers = pd.DataFrame(speaker_rows)[SPEAKER_COLUMNS]
    silence = pd.DataFrame(silence_rows)[SILENCE_COLUMNS]
    scores_frame = pd.DataFrame(score_rows)[SCORE_COLUMNS]
    pooled_frame = pd.DataFrame(pooled_rows)

    summary_path = output_root / "e2_1_itw_summary.csv"
    speaker_path = output_root / "e2_1_itw_per_speaker.csv"
    silence_path = output_root / "e2_1_itw_silence.csv"
    scores_path = output_root / "e2_1_itw_scores.csv"
    results_path = output_root / "e2_1_itw_RESULTS.md"

    summary.to_csv(summary_path, index=False)
    speakers.to_csv(speaker_path, index=False)
    silence.to_csv(silence_path, index=False)
    scores_frame.to_csv(scores_path, index=False)
    manifest_sha256 = sha256_file(manifest_path)
    results_path.write_text(
        _results_markdown(
            pooled_frame,
            summary,
            speakers,
            silence,
            scores_frame,
            manifest_sha256,
            args.bootstrap,
            args.seed,
            run_git.get("commit"),
            run_git.get("dirty"),
        ),
        encoding="utf-8",
    )

    print(f"wrote {summary_path}")
    print(f"wrote {speaker_path}")
    print(f"wrote {silence_path}")
    print(f"wrote {scores_path}")
    print(f"wrote {results_path}")
    print("\npooled:")
    print(pooled_frame.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
