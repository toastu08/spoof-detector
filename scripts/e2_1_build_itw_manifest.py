#!/usr/bin/env python3
"""Build the In-the-Wild manifest for E2.1 (cross-dataset evaluation).

The In-the-Wild release (Müller et al., "Does Audio Deepfake Detection
Generalize?", arXiv:2203.16263) ships a flat audio directory plus a three-column
``meta.csv`` (``file,speaker,label``).  There are no attack/system labels, no
codec column and no source-video IDs, so the E2.1 analyses use speaker and
duration as the breakdown axes.

This script reconciles the metadata against the audio tree and writes a labelled
CSV manifest the frozen E0.3 harness
(``python -m spoof_detection.evaluate --manifest ... --source audio``) already
understands, plus a small provenance JSON.  It also computes the per-clip
covariates the E2.1 report needs: duration, padding/truncation under the
canonical 4-second rule, and the E1.4 speech/non-speech fractions.

Inputs (defaults)::

    data/In-The-Wild/meta.csv
    data/In-The-Wild/release_in_the_wild/<file>.wav

Outputs (defaults)::

    manifests/e2_1_in_the_wild.csv        harness manifest (gitignored)
    manifests/e2_1_in_the_wild.meta.json  provenance summary (tracked)

The builder is read-only with respect to ``data/``.  It fails rather than
reporting a partial manifest: every gate below must pass.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from spoof_detection.dataset import repo_relative, sha256_file  # noqa: E402
from spoof_detection.preprocess import (  # noqa: E402
    SAMPLE_RATE,
    TARGET_LENGTH,
    TARGET_SECONDS,
)
from spoof_detection.shortcuts import (  # noqa: E402
    SPEECH_DB_GAP,
    frame_energy_db,
    speech_mask,
)

DEFAULT_DATA_ROOT = REPO_ROOT / "data" / "In-The-Wild"
DEFAULT_METADATA = DEFAULT_DATA_ROOT / "meta.csv"
DEFAULT_AUDIO_DIR = DEFAULT_DATA_ROOT / "release_in_the_wild"
DEFAULT_OUTPUT = REPO_ROOT / "manifests" / "e2_1_in_the_wild.csv"
DEFAULT_META_OUTPUT = REPO_ROOT / "manifests" / "e2_1_in_the_wild.meta.json"

METADATA_COLUMNS = ["file", "speaker", "label"]
LABEL_MAP = {"bona-fide": 0, "spoof": 1}
EXPECTED_ROWS = 31_779
EXPECTED_COUNTS = {"bona-fide": 19_963, "spoof": 11_816}
EXPECTED_SPEAKERS = 54
EXPECTED_IDS = range(EXPECTED_ROWS)
EXPECTED_TOTAL_HOURS = 37.85

# One-off integrity check performed on 2026-12-05 against the official HF zip
# (LFS SHA-256 below).  The agent fetched the zip's central directory with HTTP
# range requests and compared the CRC32 of every local file; 31,779/31,779 WAVs
# and meta.csv matched.  Recorded here so the provenance claim is auditable
# without re-downloading 8.2 GB.  The pipeline itself stays offline.
SOURCE_REPOSITORY = "https://huggingface.co/datasets/mueller91/In-The-Wild"
SOURCE_COMMIT = "226b68c2ea2d28f3b45ff7e2c564ec2014f3949b"
SOURCE_ARCHIVE = "release_in_the_wild.zip"
SOURCE_ARCHIVE_SIZE = 8_161_489_023
SOURCE_ARCHIVE_SHA256 = (
    "46665f30a6758b45642c659c7e0e80da2ba3d121b064716824a56a010ddf9e1a"
)
SOURCE_METADATA_CRC32 = "35bc542c"

OUTPUT_COLUMNS = [
    "protocol_row",
    "clip_id",
    "audio_file_name",
    "speaker_id",
    "key",
    "label",
    "attack_id",
    "source_wav",
    "duration_sec",
    "n_samples",
    "padding_sec",
    "truncation_sec",
    "speech_fraction_padded",
    "speech_fraction_content",
    "sha256",
]


def _resolve(path: str | Path, repo_root: Path) -> Path:
    path = Path(path)
    if not path.is_absolute():
        path = repo_root / path
    return path.resolve()


def _load_metadata(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"metadata not found: {path}")
    frame = pd.read_csv(path)
    if list(frame.columns) != METADATA_COLUMNS:
        raise ValueError(
            f"{path} must have columns {METADATA_COLUMNS}, "
            f"found {list(frame.columns)}"
        )
    return frame


def _verify_metadata(frame: pd.DataFrame, audio_dir: Path) -> list[str]:
    """Return metadata/tree problems (empty means valid)."""
    problems: list[str] = []
    if len(frame) != EXPECTED_ROWS:
        problems.append(f"expected {EXPECTED_ROWS} rows, found {len(frame)}")
    if frame["file"].duplicated().any():
        problems.append("duplicate file values in metadata")

    counts = frame["label"].value_counts().to_dict()
    for label, expected in EXPECTED_COUNTS.items():
        if counts.get(label, 0) != expected:
            problems.append(
                f"expected {expected} {label!r} rows, found {counts.get(label, 0)}"
            )
    unexpected_labels = set(frame["label"].unique()) - set(LABEL_MAP)
    if unexpected_labels:
        problems.append(f"unexpected labels: {sorted(unexpected_labels)}")

    speaker_count = frame["speaker"].nunique()
    if speaker_count != EXPECTED_SPEAKERS:
        problems.append(
            f"expected {EXPECTED_SPEAKERS} unique speakers, found {speaker_count}"
        )
    if frame["speaker"].isna().any():
        problems.append("missing speaker values")

    # The release uses contiguous integer file names 0..31778.
    stems: list[int] = []
    non_numeric: list[str] = []
    for name in frame["file"].astype(str):
        stem = name.rsplit(".", 1)[0]
        if not stem.isdigit():
            non_numeric.append(name)
        else:
            stems.append(int(stem))
    if non_numeric:
        problems.append(f"non-numeric file names, e.g. {sorted(non_numeric)[:5]}")
    elif sorted(stems) != list(EXPECTED_IDS):
        problems.append("file IDs are not the contiguous range 0..31778")

    if not audio_dir.is_dir():
        problems.append(f"audio directory not found: {audio_dir}")
        return problems
    on_disk = {path.name for path in audio_dir.glob("*.wav")}
    expected = set(frame["file"].astype(str))
    missing = expected - on_disk
    extra = on_disk - expected
    if missing:
        problems.append(
            f"{len(missing)} files missing from audio dir, "
            f"e.g. {sorted(missing)[:5]}"
        )
    if extra:
        problems.append(
            f"{len(extra)} audio files absent from metadata, "
            f"e.g. {sorted(extra)[:5]}"
        )
    return problems


def _analyse_one(
    name: str,
    audio_dir: Path,
) -> dict[str, object]:
    """Decode one clip and return its covariates and hashes."""
    path = audio_dir / name
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()

    info = sf.info(BytesIO(payload))
    if info.samplerate != SAMPLE_RATE:
        raise ValueError(f"{name}: sample rate {info.samplerate} != {SAMPLE_RATE}")
    if info.channels != 1:
        raise ValueError(f"{name}: {info.channels} channels != 1")
    if info.frames <= 0:
        raise ValueError(f"{name}: empty audio")

    y, sr = sf.read(BytesIO(payload), dtype="float32", always_2d=False)
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    if not np.isfinite(y).all():
        raise ValueError(f"{name}: non-finite samples")

    duration = float(info.frames) / float(SAMPLE_RATE)
    fixed = np.zeros(TARGET_LENGTH, dtype=np.float32)
    copy = min(y.size, TARGET_LENGTH)
    fixed[:copy] = y[:copy]

    # E1.4 definition on the model input (includes digital-zero padding).
    padded_mask = speech_mask(fixed, SAMPLE_RATE)
    # Same 30 dB rule on the unpadded clip, to separate natural silence from
    # padding-induced silence.
    content_db = frame_energy_db(y, SAMPLE_RATE)
    content_mask = content_db >= (float(np.max(content_db)) - SPEECH_DB_GAP)

    peak = float(np.max(np.abs(y)))
    if peak == 0.0:
        raise ValueError(f"{name}: all-zero audio")

    return {
        "audio_file_name": name,
        "duration_sec": round(duration, 6),
        "n_samples": int(info.frames),
        "padding_sec": round(max(0.0, TARGET_SECONDS - duration), 6),
        "truncation_sec": round(max(0.0, duration - TARGET_SECONDS), 6),
        "speech_fraction_padded": round(float(padded_mask.mean()), 6),
        "speech_fraction_content": round(float(content_mask.mean()), 6),
        "sha256": digest,
        "pcm_sha256": hashlib.sha256(y.tobytes()).hexdigest(),
        "peak": peak,
        "subtype": info.subtype,
        "format": info.format,
        "size_bytes": len(payload),
    }


def _analysis_frame(
    metadata: pd.DataFrame,
    audio_dir: Path,
    workers: int,
) -> pd.DataFrame:
    names = metadata["file"].astype(str).tolist()
    rows: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(_analyse_one, name, audio_dir) for name in names
        ]
        completed = 0
        for future in futures:
            rows.append(future.result())
            completed += 1
            if completed % 5_000 == 0:
                print(f"  analysed {completed}/{len(names)}", flush=True)
    analysed = pd.DataFrame(rows)
    if len(analysed) != len(names):
        raise RuntimeError("audio analysis did not return one row per clip")
    return analysed


def _build(
    metadata: pd.DataFrame,
    analysis: pd.DataFrame,
    audio_dir: Path,
    repo_root: Path,
) -> pd.DataFrame:
    frame = metadata.copy()
    frame.insert(0, "protocol_row", range(len(frame)))
    frame["clip_id"] = frame["file"].astype(str)
    frame["speaker_id"] = frame["speaker"].astype(str)
    frame["label"] = frame["key"] = frame["label"].map(LABEL_MAP)
    if frame["label"].isna().any():
        raise ValueError("unrecognised label values in metadata")
    frame["key"] = frame["key"].map({0: "bonafide", 1: "spoof"})
    # No attack/system labels exist in the release.
    frame["attack_id"] = "-"
    frame["source_wav"] = [
        repo_relative(audio_dir / name, repo_root)
        for name in frame["file"].astype(str)
    ]

    merged = frame.merge(
        analysis,
        left_on="file",
        right_on="audio_file_name",
        how="left",
        validate="1:1",
    )
    if merged["duration_sec"].isna().any():
        raise RuntimeError("audio analysis did not cover every metadata row")
    return merged[OUTPUT_COLUMNS]


def _verify_output(frame: pd.DataFrame) -> list[str]:
    """Return manifest problems (empty means valid)."""
    problems: list[str] = []
    if len(frame) != EXPECTED_ROWS:
        problems.append(f"expected {EXPECTED_ROWS} rows, found {len(frame)}")
    if frame["clip_id"].duplicated().any():
        problems.append("duplicate clip_id values")
    if not frame["label"].isin([0, 1]).all():
        problems.append("labels must be 0/1")
    if (frame["label"] == 1).sum() != EXPECTED_COUNTS["spoof"]:
        problems.append("spoof count mismatch")
    if not np.allclose(
        frame["duration_sec"],
        frame["n_samples"] / SAMPLE_RATE,
        atol=1e-6,
    ):
        problems.append("duration_sec does not match n_samples")
    for column in ("speech_fraction_padded", "speech_fraction_content"):
        if not frame[column].between(0.0, 1.0).all():
            problems.append(f"{column} outside [0, 1]")
    padding = np.maximum(0.0, TARGET_SECONDS - frame["duration_sec"])
    truncation = np.maximum(0.0, frame["duration_sec"] - TARGET_SECONDS)
    if not np.allclose(frame["padding_sec"], padding, atol=1e-5):
        problems.append("padding_sec does not match the 4 s rule")
    if not np.allclose(frame["truncation_sec"], truncation, atol=1e-5):
        problems.append("truncation_sec does not match the 4 s rule")
    return problems


def _duplicate_summary(
    frame: pd.DataFrame,
    analysis: pd.DataFrame,
) -> dict[str, object]:
    raw_groups = {
        digest: group
        for digest, group in (
            frame.groupby("sha256")["clip_id"].apply(list).items()
        )
        if len(group) > 1
    }
    pcm_groups = {
        digest: group
        for digest, group in (
            analysis.groupby("pcm_sha256")["audio_file_name"].apply(list).items()
        )
        if len(group) > 1
    }
    label_by_file = dict(
        zip(frame["audio_file_name"], frame["label"], strict=True)
    )
    cross_label = [
        group
        for group in pcm_groups.values()
        if len({label_by_file[name] for name in group}) > 1
    ]
    return {
        "raw_sha256_duplicate_groups": len(raw_groups),
        "pcm_sha256_duplicate_groups": len(pcm_groups),
        "cross_label_pcm_duplicate_groups": len(cross_label),
    }


def _label_summary(frame: pd.DataFrame, label: int) -> dict[str, object]:
    subset = frame[frame["label"] == label]
    durations = subset["duration_sec"].to_numpy(dtype=float)
    return {
        "clips": int(len(subset)),
        "hours": round(float(durations.sum() / 3600.0), 3),
        "duration_median_sec": round(float(np.median(durations)), 3),
        "duration_mean_sec": round(float(np.mean(durations)), 3),
        "clips_shorter_than_4s": int((durations < TARGET_SECONDS).sum()),
        "clips_longer_than_4s": int((durations > TARGET_SECONDS).sum()),
        "padding_hours": round(
            float(np.maximum(0.0, TARGET_SECONDS - durations).sum() / 3600.0), 3
        ),
        "truncation_hours": round(
            float(np.maximum(0.0, durations - TARGET_SECONDS).sum() / 3600.0), 3
        ),
        "speech_fraction_padded_median": round(
            float(np.median(subset["speech_fraction_padded"])), 3
        ),
        "speech_fraction_content_median": round(
            float(np.median(subset["speech_fraction_content"])), 3
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metadata",
        default=DEFAULT_METADATA,
        help=f"meta.csv (default: {DEFAULT_METADATA})",
    )
    parser.add_argument(
        "--audio-dir",
        default=DEFAULT_AUDIO_DIR,
        help=f"flat WAV directory (default: {DEFAULT_AUDIO_DIR})",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help=f"output manifest CSV (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--meta-output",
        default=DEFAULT_META_OUTPUT,
        help=f"output provenance JSON (default: {DEFAULT_META_OUTPUT})",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="parallel file-analysis workers (default: 8)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.workers < 1:
        print("error: --workers must be positive", file=sys.stderr)
        return 2

    metadata_path = _resolve(args.metadata, REPO_ROOT)
    audio_dir = _resolve(args.audio_dir, REPO_ROOT)
    output_path = _resolve(args.output, REPO_ROOT)
    meta_output_path = _resolve(args.meta_output, REPO_ROOT)

    metadata = _load_metadata(metadata_path)
    problems = _verify_metadata(metadata, audio_dir)
    if problems:
        print("metadata/tree verification FAILED:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1

    print(f"reconciled {len(metadata)} metadata rows with the audio tree")
    print("analysing audio (hash, 4 s window, speech fractions)...")
    analysis = _analysis_frame(metadata, audio_dir, args.workers)
    frame = _build(metadata, analysis, audio_dir, REPO_ROOT)

    problems = _verify_output(frame)
    duplicates = _duplicate_summary(frame, analysis)
    if duplicates["raw_sha256_duplicate_groups"]:
        problems.append(
            f"{duplicates['raw_sha256_duplicate_groups']} duplicate raw-hash groups"
        )
    if duplicates["pcm_sha256_duplicate_groups"]:
        problems.append(
            f"{duplicates['pcm_sha256_duplicate_groups']} duplicate PCM-hash groups"
        )
    if problems:
        print("manifest verification FAILED:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)
    manifest_sha256 = sha256_file(output_path)

    total_hours = float(frame["duration_sec"].sum() / 3600.0)
    meta_payload = {
        "dataset": "In-the-Wild",
        "paper": (
            "Müller et al., Does Audio Deepfake Detection Generalize? "
            "(arXiv:2203.16263)"
        ),
        "source": {
            "repository": SOURCE_REPOSITORY,
            "commit": SOURCE_COMMIT,
            "archive": SOURCE_ARCHIVE,
            "archive_size_bytes": SOURCE_ARCHIVE_SIZE,
            "archive_sha256": SOURCE_ARCHIVE_SHA256,
            "license": (
                "CC-BY-SA-4.0 per the HF dataset card; the audio is "
                "scrape-derived and is used for evaluation only"
            ),
        },
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": "uv run python scripts/e2_1_build_itw_manifest.py",
        "data_root": repo_relative(DEFAULT_DATA_ROOT, REPO_ROOT),
        "metadata": {
            "path": repo_relative(metadata_path, REPO_ROOT),
            "sha256": sha256_file(metadata_path),
            "crc32": SOURCE_METADATA_CRC32,
            "rows": int(len(metadata)),
        },
        "manifest": {
            "path": repo_relative(output_path, REPO_ROOT),
            "sha256": manifest_sha256,
            "rows": int(len(frame)),
            "split_name": "in_the_wild",
        },
        "validation": {
            "status": "pass",
            "problems": [],
            "gates": [
                "metadata columns file,speaker,label",
                "31,779 rows and 19,963/11,816 labels",
                "54 unique speakers",
                "contiguous file IDs 0..31778",
                "0 missing / 0 extra audio files",
                "16 kHz mono, finite samples, non-empty",
                "0 duplicate raw or PCM hashes",
            ],
        },
        "counts": {
            "total": int(len(frame)),
            "bonafide": int((frame["label"] == 0).sum()),
            "spoof": int((frame["label"] == 1).sum()),
            "speakers": int(frame["speaker_id"].nunique()),
            "total_hours": round(total_hours, 3),
            "expected_total_hours": EXPECTED_TOTAL_HOURS,
        },
        "audio": {
            "files": int(len(analysis)),
            "total_bytes": int(analysis["size_bytes"].sum()),
            "sample_rate": SAMPLE_RATE,
            "channels": 1,
            "format": str(analysis["format"].iloc[0]),
            "subtype": str(analysis["subtype"].iloc[0]),
            "peak_max": round(float(analysis["peak"].max()), 4),
        },
        "duration": {
            "bonafide": _label_summary(frame, 0),
            "spoof": _label_summary(frame, 1),
        },
        "windowing": {
            "policy": "canonical section 4.2 chain; pad short, truncate long",
            "target_seconds": TARGET_SECONDS,
            "target_length": TARGET_LENGTH,
        },
        "speech_fraction": {
            "definition": "E1.4 frame RMS within 30 dB of the clip peak",
            "speech_db_gap": SPEECH_DB_GAP,
            "padded": "computed on the fixed 4 s input (includes zero padding)",
            "content": "computed on the unpadded clip",
        },
        "duplicates": duplicates,
        "remote_integrity": {
            "status": "verified_one_off",
            "checked_at_utc": "2026-12-05",
            "method": (
                "HTTP range request for the zip64 central directory of the "
                "official HF archive; CRC32 of every local file compared to "
                "the archive entry"
            ),
            "result": "31,779/31,779 WAVs and meta.csv byte-identical",
        },
    }
    meta_output_path.parent.mkdir(parents=True, exist_ok=True)
    meta_output_path.write_text(
        json.dumps(meta_payload, indent=2) + "\n", encoding="utf-8"
    )

    print(f"wrote {output_path} ({len(frame)} rows)")
    print(f"manifest SHA-256: {manifest_sha256}")
    print(f"wrote {meta_output_path}")
    print("\nclass balance:")
    print(frame["key"].value_counts().to_string())
    print("\nlabel summary:")
    for key, summary in meta_payload["duration"].items():
        print(f"  {key}: {summary}")
    print(f"\nduplicates: {duplicates}")
    print(f"total hours: {total_hours:.2f} (expected {EXPECTED_TOTAL_HOURS})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
