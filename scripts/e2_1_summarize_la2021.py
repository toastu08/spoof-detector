#!/usr/bin/env python3
"""Aggregate the E2.1 ASVspoof 2021 LA evaluation into breakdown tables.

Reads the harness output written by::

    python -m spoof_detection.evaluate --manifest manifests/e2_1_asvspoof2021_la.csv ...

which produces, per checkpoint::

    <runs-root>/<checkpoint-stem>/metrics.json
    <runs-root>/<checkpoint-stem>/scores_<split>.csv

and joins the per-clip scores back to the manifest's ``codec``, ``subset`` and
``transmission`` columns to write::

    <output-root>/e2_1_la2021_summary.csv        one row per (checkpoint, axis, group)
    <output-root>/e2_1_la2021_per_attack.csv     per-attack EER/AUC
    <output-root>/e2_1_la2021_RESULTS.md         human-readable comparison

Every row keeps the G4 metric contract.  EER/AUC are threshold-free; the pooled
fixed-threshold columns (``fixed_0.5`` and the transferred 2019 dev threshold)
come straight from ``metrics.json`` and are descriptive operating points, not
tuned thresholds.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from spoof_detection.metrics import (  # noqa: E402
    compute_auc,
    compute_eer,
    compute_threshold_metrics,
)

DEFAULT_RUNS_ROOT = "reports/phase2/e2_1_cross_dataset/runs/asvspoof2021_la"
DEFAULT_MANIFEST = "manifests/e2_1_asvspoof2021_la.csv"
DEFAULT_OUTPUT_ROOT = "reports/phase2/e2_1_cross_dataset"

GROUP_AXES = ("codec", "subset", "transmission")

# Transferred 2019 dev-selected EER thresholds, keyed by checkpoint filename stem.
CHECKPOINT_THRESHOLDS: dict[str, float] = {
    "best_audio_spoof_model_unweighted": 0.839741,
    "best_audio_spoof_model_weighted": 0.752020,
}


def _float(value: object) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _resolve(path: str | Path, repo_root: Path) -> Path:
    path = Path(path)
    if not path.is_absolute():
        path = repo_root / path
    return path.resolve()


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


def _load_scores(run_dir: Path, split: str) -> pd.DataFrame:
    score_path = run_dir / f"scores_{split}.csv"
    if not score_path.is_file():
        raise FileNotFoundError(f"score CSV not found: {score_path}")
    frame = pd.read_csv(score_path)
    if "clip_id" not in frame.columns or "score" not in frame.columns or "label" not in frame.columns:
        raise ValueError(f"{score_path} is missing clip_id/score/label columns")
    frame["clip_id"] = frame["clip_id"].astype(str)
    return frame


def _summary_rows(
    checkpoint: str,
    scores: pd.DataFrame,
    manifest: pd.DataFrame,
) -> list[dict[str, object]]:
    joined = scores.merge(
        manifest[["audio_file_name", "codec", "subset", "transmission"]],
        left_on="clip_id",
        right_on="audio_file_name",
        how="left",
    )
    rows: list[dict[str, object]] = []
    rows.append(
        {"checkpoint": checkpoint, "axis": "overall", "group": "-", **_group_metrics(joined)}
    )
    for axis in GROUP_AXES:
        for group_value, group in joined.groupby(axis, dropna=False, sort=True):
            rows.append(
                {
                    "checkpoint": checkpoint,
                    "axis": axis,
                    "group": str(group_value),
                    **_group_metrics(group),
                }
            )
    return rows


def _per_attack_rows(
    checkpoint: str,
    scores: pd.DataFrame,
    manifest: pd.DataFrame,
) -> list[dict[str, object]]:
    joined = scores.merge(
        manifest[["audio_file_name", "attack_id"]],
        left_on="clip_id",
        right_on="audio_file_name",
        how="left",
    )
    rows: list[dict[str, object]] = []
    for attack_id in sorted(a for a in joined["attack_id"].unique() if a != "-"):
        group = joined[joined["attack_id"] == attack_id]
        spoof = group.loc[group["label"] == 1, "score"].to_numpy(dtype=float)
        bonafide_all = joined.loc[joined["label"] == 0, "score"].to_numpy(dtype=float)
        row: dict[str, object] = {
            "checkpoint": checkpoint,
            "attack_id": attack_id,
            "n_spoof": int(spoof.size),
            "n_bonafide": int(bonafide_all.size),
            "eer": None,
            "auc": None,
        }
        if spoof.size and bonafide_all.size:
            row["eer"] = compute_eer(spoof, bonafide_all).eer
            row["auc"] = compute_auc(spoof, bonafide_all)
        rows.append(row)
    return rows


def _format(value: object, digits: int = 4) -> str:
    numeric = _float(value)
    return "n/a" if numeric is None else f"{numeric:.{digits}f}"


def _results_markdown(
    summary: pd.DataFrame,
    per_attack: pd.DataFrame,
    pooled: list[dict[str, object]],
) -> str:
    lines: list[str] = []
    lines.append("# E2.1 — ASVspoof 2021 LA cross-dataset results\n")
    lines.append(
        "Generated by `scripts/e2_1_summarize_la2021.py`. **Metric contract:** "
        "EER/AUC are *threshold-free*. Split = ASVspoof 2021 LA eval (181,566 = "
        "18,452 bonafide / 163,114 spoof), attacks A07–A19. The fixed-threshold "
        "columns are descriptive operating points (the transferred 2019 dev "
        "threshold), not tuned on this corpus.\n"
    )

    lines.append("## Pooled + fixed-threshold (computed from score CSV)\n")
    lines.append(
        "| Checkpoint | dev_thr | EER | AUC | FPR@0.5 | Spoof recall@0.5 | "
        "FPR@dev_thr | Spoof recall@dev_thr |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in pooled:
        lines.append(
            f"| `{row['checkpoint']}` | {_format(row.get('dev_threshold'), 6)} | "
            f"{_format(row['eer'])} | {_format(row['auc'])} | "
            f"{_format(row['fpr_at_0.5'])} | {_format(row['spoof_recall_at_0.5'])} | "
            f"{_format(row['fpr_at_dev'])} | {_format(row['spoof_recall_at_dev'])} |"
        )
    lines.append("")

    lines.append("## Breakdowns by codec / subset / transmission\n")
    for axis in GROUP_AXES:
        lines.append(f"### {axis}\n")
        lines.append(
            "| Checkpoint | Group | n (bon/spoof) | EER | AUC |"
        )
        lines.append("|---|---|---:|---:|---:|")
        subset = summary[summary["axis"] == axis]
        for _, row in subset.sort_values(["checkpoint", "group"]).iterrows():
            lines.append(
                f"| `{row['checkpoint']}` | {row['group']} | "
                f"{row['n_total']} ({row['n_bonafide']}/{row['n_spoof']}) | "
                f"{_format(row['eer'])} | {_format(row['auc'])} |"
            )
        lines.append("")

    lines.append("## Per-attack EER (A07–A19, spoof vs all bonafide)\n")
    attacks = sorted(per_attack["attack_id"].unique()) if not per_attack.empty else []
    lines.append("| Checkpoint | " + " | ".join(attacks) + " |")
    lines.append("|---|" + "---|" * len(attacks))
    for checkpoint in sorted(per_attack["checkpoint"].unique()):
        values = []
        subset = per_attack[per_attack["checkpoint"] == checkpoint]
        for attack in attacks:
            match = subset[subset["attack_id"] == attack]
            values.append(
                _format(match["eer"].iloc[0]) if not match.empty else "n/a"
            )
        lines.append(f"| `{checkpoint}` | " + " | ".join(values) + " |")
    lines.append("")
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
        help=f"ASVspoof 2021 LA manifest (default: {DEFAULT_MANIFEST})",
    )
    parser.add_argument(
        "--output-root",
        default=DEFAULT_OUTPUT_ROOT,
        help=f"report output root (default: {DEFAULT_OUTPUT_ROOT})",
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
    attack_rows: list[dict[str, object]] = []
    pooled_rows: list[dict[str, object]] = []

    run_dirs = sorted(p for p in runs_root.iterdir() if p.is_dir())
    for run_dir in run_dirs:
        metrics_path = run_dir / "metrics.json"
        if not metrics_path.is_file():
            print(f"warning: no metrics.json in {run_dir}", file=sys.stderr)
            continue
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        splits = metrics.get("splits") or {}
        if not splits:
            print(f"warning: no splits in {metrics_path}, skipping", file=sys.stderr)
            continue
        if len(splits) != 1:
            print(
                f"warning: expected one split in {metrics_path}, found {len(splits)}",
                file=sys.stderr,
            )
        split = next(iter(splits))
        checkpoint = run_dir.name

        scores = _load_scores(run_dir, split)
        summary_rows.extend(_summary_rows(checkpoint, scores, manifest))
        attack_rows.extend(_per_attack_rows(checkpoint, scores, manifest))

        y = scores["label"].to_numpy(dtype=int)
        sc = scores["score"].to_numpy(dtype=float)
        spoof = sc[y == 1]
        bonafide = sc[y == 0]
        fixed = compute_threshold_metrics(y, sc, 0.5)
        dev_threshold = CHECKPOINT_THRESHOLDS.get(checkpoint)
        dev = (
            compute_threshold_metrics(y, sc, dev_threshold)
            if dev_threshold is not None
            else {}
        )
        pooled_rows.append(
            {
                "checkpoint": checkpoint,
                "eer": compute_eer(spoof, bonafide).eer,
                "auc": compute_auc(spoof, bonafide),
                "dev_threshold": dev_threshold,
                "fpr_at_0.5": fixed.get("false_positive_rate"),
                "spoof_recall_at_0.5": fixed.get("spoof_recall"),
                "fpr_at_dev": dev.get("false_positive_rate"),
                "spoof_recall_at_dev": dev.get("spoof_recall"),
            }
        )

    summary = pd.DataFrame(summary_rows)
    per_attack = pd.DataFrame(attack_rows)

    summary_path = output_root / "e2_1_la2021_summary.csv"
    per_attack_path = output_root / "e2_1_la2021_per_attack.csv"
    results_path = output_root / "e2_1_la2021_RESULTS.md"

    if summary.empty:
        print("no runs found; nothing to summarize", file=sys.stderr)
        return 1

    summary.to_csv(summary_path, index=False)
    per_attack.to_csv(per_attack_path, index=False)
    results_path.write_text(
        _results_markdown(summary, per_attack, pooled_rows), encoding="utf-8"
    )

    print(f"wrote {summary_path}")
    print(f"wrote {per_attack_path}")
    print(f"wrote {results_path}")
    print("\n" + summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
