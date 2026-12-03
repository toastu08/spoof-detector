#!/usr/bin/env python3
"""Build the ASVspoof 2021 LA eval manifest for E2.1 (cross-dataset evaluation).

The ASVspoof 2021 LA speech data ships only a bare trial list of file IDs
(``ASVspoof2021.LA.cm.eval.trl.txt``); the labels and meta-labels are a separate
release (``LA-keys-full.tar.gz``).  This script joins them into one labelled CSV
manifest that the frozen E0.3 harness
(``python -m spoof_detection.evaluate --manifest ... --source audio``) already
understands.

Inputs (all under the extracted ASVspoof 2021 LA tree)::

    keys/LA/CM/trial_metadata.txt           8 whitespace-separated columns
    ASVspoof2019_2021_VCTK_VCC_MetaInfo/
        ASVspoof2021_LA_VCTK_MetaInfo.tsv   VCTK source mapping (optional join)
    flac/                                   the 181,566 eval FLACs

The 8 trial-metadata columns are, in order::

    speaker_id  filename  codec  transmission  attack  key  trim  subset

where ``attack`` is ``A07``..``A19`` or ``bonafide``, ``key`` is
``bonafide``/``spoof``, ``trim`` is ``notrim``/``only_speech`` and ``subset`` is
``eval``/``progress``/``hidden``.  The ``transmission`` column uses ``-`` for the
un-transmitted condition; we normalise that to ``none`` to match the ``none``
codec value (documented in the pre-registration).

Output columns are ordered for the harness: ``protocol_row``, ``audio_file_name``,
``speaker_id``, ``key``, ``label`` (0/1), ``attack_id`` (``-`` for bonafide, to
match the 2019 convention), ``codec``, ``transmission``, ``trim``, ``subset``,
``vctk_id``, ``tts_vc_target_speaker``, ``source_flac``.  Extra metadata columns
past the harness-required set are ignored by the harness but drive the per-codec
/ per-subset / per-transmission breakdowns in ``e2_1_summarize_la2021.py``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from spoof_detection.dataset import repo_relative, sha256_file  # noqa: E402

DEFAULT_DATA_ROOT = REPO_ROOT / "data" / "ASVspoof2021_LA"
DEFAULT_METADATA = DEFAULT_DATA_ROOT / "keys" / "LA" / "CM" / "trial_metadata.txt"
DEFAULT_VCTK_MAP = (
    DEFAULT_DATA_ROOT
    / "ASVspoof2019_2021_VCTK_VCC_MetaInfo"
    / "ASVspoof2021_LA_VCTK_MetaInfo.tsv"
)
DEFAULT_FLAC_DIR = DEFAULT_DATA_ROOT / "flac"
DEFAULT_OUTPUT = REPO_ROOT / "manifests" / "e2_1_asvspoof2021_la.csv"

METADATA_COLUMNS = [
    "speaker_id",
    "audio_file_name",
    "codec",
    "transmission",
    "attack",
    "key",
    "trim",
    "subset",
]

LABEL_MAP = {"bonafide": 0, "spoof": 1}

OUTPUT_COLUMNS = [
    "protocol_row",
    "audio_file_name",
    "speaker_id",
    "key",
    "label",
    "attack_id",
    "codec",
    "transmission",
    "trim",
    "subset",
    "vctk_id",
    "tts_vc_target_speaker",
    "source_flac",
]

EXPECTED_ROWS = 181_566
EXPECTED_COUNTS = {"bonafide": 18_452, "spoof": 163_114}
EXPECTED_CODECS = {"alaw", "ulaw", "g722", "gsm", "opus", "pstn", "none"}
EXPECTED_SUBSETS = {"eval", "progress", "hidden"}
EXPECTED_TRIM = {"notrim", "only_speech"}


def _resolve(path: str | Path, repo_root: Path) -> Path:
    path = Path(path)
    if not path.is_absolute():
        path = repo_root / path
    return path.resolve()


def _load_metadata(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"trial metadata not found: {path}")
    frame = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        names=METADATA_COLUMNS,
        engine="python",
    )
    return frame


def _load_vctk_map(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"VCTK meta-info not found: {path}")
    frame = pd.read_csv(path, sep="\t")
    keep = {
        "ASVspoof_ID": "audio_file_name",
        "VCTK_ID": "vctk_id",
        "TTS_VC_target_speaker": "tts_vc_target_speaker",
    }
    frame = frame[list(keep)].rename(columns=keep)
    return frame


def _verify(frame: pd.DataFrame) -> list[str]:
    """Return a list of problems with the parsed metadata (empty = valid)."""
    problems: list[str] = []
    if len(frame) != EXPECTED_ROWS:
        problems.append(f"expected {EXPECTED_ROWS} rows, found {len(frame)}")

    counts = frame["key"].value_counts().to_dict()
    for key, expected in EXPECTED_COUNTS.items():
        if counts.get(key, 0) != expected:
            problems.append(
                f"expected {expected} {key} rows, found {counts.get(key, 0)}"
            )

    if frame["audio_file_name"].duplicated().any():
        problems.append("duplicate audio_file_name values")

    unexpected_codecs = set(frame["codec"].unique()) - EXPECTED_CODECS
    if unexpected_codecs:
        problems.append(f"unexpected codecs: {sorted(unexpected_codecs)}")
    unexpected_subsets = set(frame["subset"].unique()) - EXPECTED_SUBSETS
    if unexpected_subsets:
        problems.append(f"unexpected subsets: {sorted(unexpected_subsets)}")
    unexpected_trim = set(frame["trim"].unique()) - EXPECTED_TRIM
    if unexpected_trim:
        problems.append(f"unexpected trim values: {sorted(unexpected_trim)}")

    # The attack and key columns must agree: bonafide <-> attack == "bonafide".
    mismatch = (
        (frame["key"] == "bonafide") != (frame["attack"] == "bonafide")
    ).sum()
    if mismatch:
        problems.append(f"key/attack column mismatch on {mismatch} rows")

    # "none" codec must be exactly the untransmitted "-" condition.
    none_codec = (frame["codec"] == "none").sum()
    dash_transmission = (frame["transmission"] == "-").sum()
    if none_codec != dash_transmission or (
        (frame["codec"] == "none") != (frame["transmission"] == "-")
    ).any():
        problems.append(
            "'none' codec is not exactly the '-' transmission condition"
        )

    return problems


def _build(
    metadata: pd.DataFrame,
    vctk_map: pd.DataFrame,
    flac_dir: Path,
    repo_root: Path,
) -> pd.DataFrame:
    frame = metadata.copy()
    frame.insert(0, "protocol_row", range(len(frame)))
    frame["label"] = frame["key"].map(LABEL_MAP)
    if frame["label"].isna().any():
        raise ValueError("unrecognised key values in metadata")

    # Harness convention: attack_id is "-" for bonafide, matching 2019 system_id.
    frame["attack_id"] = frame["attack"].where(frame["attack"] != "bonafide", "-")

    # Normalise the untransmitted condition from "-" to "none".
    frame["transmission"] = frame["transmission"].replace("-", "none")

    frame = frame.merge(vctk_map, on="audio_file_name", how="left")

    frame["source_flac"] = [
        repo_relative(flac_dir / f"{name}.flac", repo_root)
        for name in frame["audio_file_name"]
    ]

    return frame[OUTPUT_COLUMNS]


def _check_flacs(frame: pd.DataFrame, flac_dir: Path) -> list[str]:
    """Return a list of missing/extra FLAC problems (empty = valid)."""
    if not flac_dir.is_dir():
        return [f"FLAC directory not found: {flac_dir}"]
    on_disk = {p.stem for p in flac_dir.glob("*.flac")}
    expected = set(frame["audio_file_name"])
    missing = expected - on_disk
    extra = on_disk - expected
    problems: list[str] = []
    if missing:
        problems.append(f"{len(missing)} metadata files missing from flac/, e.g. {sorted(missing)[:5]}")
    if extra:
        problems.append(f"{len(extra)} flac/ files absent from metadata, e.g. {sorted(extra)[:5]}")
    return problems


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metadata",
        default=DEFAULT_METADATA,
        help=f"CM trial metadata (default: {DEFAULT_METADATA})",
    )
    parser.add_argument(
        "--vctk-map",
        default=DEFAULT_VCTK_MAP,
        help=f"VCTK meta-info TSV (default: {DEFAULT_VCTK_MAP})",
    )
    parser.add_argument(
        "--flac-dir",
        default=DEFAULT_FLAC_DIR,
        help=f"FLAC directory (default: {DEFAULT_FLAC_DIR})",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help=f"output manifest CSV (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--skip-flac-check",
        action="store_true",
        help="skip the FLAC file existence reconciliation",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = REPO_ROOT

    metadata_path = _resolve(args.metadata, repo_root)
    vctk_map_path = _resolve(args.vctk_map, repo_root)
    flac_dir = _resolve(args.flac_dir, repo_root)
    output_path = _resolve(args.output, repo_root)

    metadata = _load_metadata(metadata_path)
    vctk_map = _load_vctk_map(vctk_map_path)

    problems = _verify(metadata)
    if problems:
        print("metadata verification FAILED:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1

    frame = _build(metadata, vctk_map, flac_dir, repo_root)

    if not args.skip_flac_check:
        flac_problems = _check_flacs(frame, flac_dir)
        if flac_problems:
            print("FLAC reconciliation FAILED:", file=sys.stderr)
            for problem in flac_problems:
                print(f"  - {problem}", file=sys.stderr)
            return 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)

    print(f"wrote {output_path} ({len(frame)} rows)")
    print(f"manifest SHA-256: {sha256_file(output_path)}")
    print("\nclass balance:")
    for key, count in frame["key"].value_counts().items():
        print(f"  {key}: {count}")
    print("\ncodec:")
    for codec, count in frame["codec"].value_counts().items():
        print(f"  {codec}: {count}")
    print("\nsubset:")
    for subset, count in frame["subset"].value_counts().items():
        print(f"  {subset}: {count}")
    print("\ntrim:")
    for trim, count in frame["trim"].value_counts().items():
        print(f"  {trim}: {count}")
    print("\nattack_id (spoof):")
    attacks = sorted(a for a in frame["attack_id"].unique() if a != "-")
    print(f"  {attacks}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
