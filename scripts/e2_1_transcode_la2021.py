#!/usr/bin/env python3
"""Re-encode the ASVspoof 2021 LA eval FLACs into a libsndfile-readable form.

The ASVspoof 2021 LA eval FLACs are valid audio, but libsndfile 1.2.2 (bundled
with ``soundfile``/``librosa``) fails to decode ~44% of them with ``FLAC lost
sync`` (libsndfile error 161).  ``ffmpeg`` decodes them correctly.  This script
re-encodes every file through ffmpeg into a derived directory so the frozen
harness's ``--source audio`` path (librosa -> soundfile -> libsndfile) can read
them.

The re-encode is lossless: FLAC -> PCM -> FLAC at 16-bit preserves the samples
bit-for-bit (verified on sampled files), so the section 4.2 mel pipeline sees
identical audio and the preprocessing contract is unchanged.

Output layout::

    data/derived/e2_1_la2021/flac/<name>.flac      re-encoded audio
    data/derived/e2_1_la2021/transcode.json        provenance

The script is idempotent: existing, frame-count-verified outputs are skipped, so
an interrupted run can be resumed.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

DEFAULT_SRC_DIR = "data/ASVspoof2021_LA/flac"
DEFAULT_DST_DIR = "data/derived/e2_1_la2021/flac"


def _resolve(path: str | Path, repo_root: Path) -> Path:
    path = Path(path)
    if not path.is_absolute():
        path = repo_root / path
    return path.resolve()


def _ffmpeg_version(ffmpeg: str) -> str:
    try:
        out = subprocess.run(
            [ffmpeg, "-version"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()
        return out[0] if out else "unknown"
    except (FileNotFoundError, subprocess.CalledProcessError):
        return "unavailable"


def _is_valid(output: Path, expected_frames: int | None) -> bool:
    """True if ``output`` exists, opens, and (if known) has the right length."""
    if not output.is_file():
        return False
    try:
        info = sf.info(output)
        if expected_frames is not None and info.frames != expected_frames:
            return False
        return True
    except Exception:
        return False


def _transcode_one(
    src: Path,
    dst: Path,
    ffmpeg: str,
) -> tuple[str, bool, str]:
    """Re-encode one FLAC; return (name, ok, note)."""
    name = src.stem
    try:
        expected_frames = sf.info(src).frames
    except Exception:
        return name, False, "source header unreadable"

    if _is_valid(dst, expected_frames):
        return name, True, "skipped (existing)"

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".flac.tmp")
    try:
        result = subprocess.run(
            [
                ffmpeg, "-v", "error", "-y",
                "-i", str(src),
                "-c:a", "flac", "-f", "flac", str(tmp),
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            note = (result.stderr or "").strip().splitlines()
            return name, False, f"ffmpeg: {note[-1] if note else 'rc=' + str(result.returncode)}"
        tmp.replace(dst)
        if not _is_valid(dst, expected_frames):
            return name, False, "output failed verification"
        return name, True, "transcoded"
    except Exception as exc:  # noqa: BLE001
        return name, False, f"{type(exc).__name__}: {exc}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--src-dir",
        default=DEFAULT_SRC_DIR,
        help=f"source FLAC directory (default: {DEFAULT_SRC_DIR})",
    )
    parser.add_argument(
        "--dst-dir",
        default=DEFAULT_DST_DIR,
        help=f"destination FLAC directory (default: {DEFAULT_DST_DIR})",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(16, os.cpu_count() or 4),
        help="parallel ffmpeg workers (default: min(16, cpu_count))",
    )
    parser.add_argument(
        "--ffmpeg",
        default="ffmpeg",
        help="ffmpeg executable (default: ffmpeg)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = REPO_ROOT
    src_dir = _resolve(args.src_dir, repo_root)
    dst_dir = _resolve(args.dst_dir, repo_root)

    if not src_dir.is_dir():
        print(f"source directory not found: {src_dir}", file=sys.stderr)
        return 1

    files = sorted(src_dir.glob("*.flac"))
    if not files:
        print(f"no .flac files under {src_dir}", file=sys.stderr)
        return 1

    ffmpeg_version = _ffmpeg_version(args.ffmpeg)
    print(f"transcoding {len(files)} files: {src_dir} -> {dst_dir}")
    print(f"ffmpeg: {ffmpeg_version}")
    print(f"workers: {args.workers}")

    ok = 0
    transcoded = 0
    skipped = 0
    failed: list[tuple[str, str]] = []

    dst_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(_transcode_one, src, dst_dir / f"{src.stem}.flac", args.ffmpeg): src.stem
            for src in files
        }
        for future in as_completed(futures):
            name, good, note = future.result()
            if good:
                ok += 1
                if note == "transcoded":
                    transcoded += 1
                else:
                    skipped += 1
            else:
                failed.append((name, note))
            if (ok + len(failed)) % 20000 == 0:
                print(
                    f"  ...{ok + len(failed)}/{len(files)} "
                    f"(transcoded={transcoded}, skipped={skipped}, failed={len(failed)})",
                    flush=True,
                )

    provenance = {
        "input_dir": str(src_dir),
        "output_dir": str(dst_dir),
        "ffmpeg_version": ffmpeg_version,
        "total": len(files),
        "transcoded": transcoded,
        "skipped_existing": skipped,
        "failed": len(failed),
        "note": (
            "Lossless FLAC->FLAC re-encode via ffmpeg to work around the "
            "libsndfile 1.2.2 FLAC-decoder bug (error 161, 'lost sync') on the "
            "original ASVspoof 2021 LA FLACs. PCM is bit-identical."
        ),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    if failed:
        provenance["failed_files"] = failed[:200]
    (dst_dir.parent / "transcode.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )

    print(f"\nDONE: {ok}/{len(files)} ok "
          f"({transcoded} transcoded, {skipped} skipped), {len(failed)} failed")
    if failed:
        print(f"first failures: {failed[:10]}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
