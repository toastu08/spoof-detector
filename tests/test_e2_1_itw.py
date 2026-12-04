"""Tests for the E2.1 In-the-Wild manifest builder and summarizer."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))


def _load_script(name: str):
    path = REPO_ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _write_wav(path: Path, seconds: float, sample_rate: int = 16_000) -> Path:
    t = np.arange(int(seconds * sample_rate), dtype=np.float32) / sample_rate
    samples = 0.2 * np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, samples, sample_rate, subtype="FLOAT")
    return path


class ManifestBuilderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = _load_script("e2_1_build_itw_manifest.py")

    def test_analyse_one_pads_short_clip(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            audio_dir = Path(temp_dir)
            _write_wav(audio_dir / "short.wav", 1.0)
            result = self.module._analyse_one("short.wav", audio_dir)
        self.assertAlmostEqual(result["duration_sec"], 1.0, places=5)
        self.assertAlmostEqual(result["padding_sec"], 3.0, places=5)
        self.assertAlmostEqual(result["truncation_sec"], 0.0, places=5)
        self.assertEqual(result["n_samples"], 16_000)
        self.assertEqual(len(result["sha256"]), 64)
        self.assertEqual(len(result["pcm_sha256"]), 64)
        self.assertGreater(result["peak"], 0.0)
        self.assertGreaterEqual(result["speech_fraction_padded"], 0.0)
        self.assertLessEqual(result["speech_fraction_padded"], 1.0)
        self.assertGreaterEqual(result["speech_fraction_content"], 0.0)
        self.assertLessEqual(result["speech_fraction_content"], 1.0)

    def test_analyse_one_truncates_long_clip(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            audio_dir = Path(temp_dir)
            _write_wav(audio_dir / "long.wav", 5.0)
            result = self.module._analyse_one("long.wav", audio_dir)
        self.assertAlmostEqual(result["duration_sec"], 5.0, places=5)
        self.assertAlmostEqual(result["padding_sec"], 0.0, places=5)
        self.assertAlmostEqual(result["truncation_sec"], 1.0, places=5)

    def test_analyse_one_rejects_wrong_sample_rate(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            audio_dir = Path(temp_dir)
            sf.write(
                audio_dir / "8k.wav",
                np.zeros(8_000, dtype=np.float32),
                8_000,
                subtype="FLOAT",
            )
            with self.assertRaises(ValueError):
                self.module._analyse_one("8k.wav", audio_dir)

    def test_verify_metadata_rejects_unexpected_size(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            audio_dir = Path(temp_dir)
            _write_wav(audio_dir / "0.wav", 1.0)
            metadata = pd.DataFrame(
                [{"file": "0.wav", "speaker": "A", "label": "spoof"}]
            )
            problems = self.module._verify_metadata(metadata, audio_dir)
        self.assertTrue(any("expected 31779 rows" in item for item in problems))

    def test_build_maps_labels_and_columns(self) -> None:
        metadata = pd.DataFrame(
            [
                {"file": "0.wav", "speaker": "A", "label": "spoof"},
                {"file": "1.wav", "speaker": "A", "label": "bona-fide"},
            ]
        )
        analysis = pd.DataFrame(
            [
                {
                    "audio_file_name": "0.wav",
                    "duration_sec": 1.0,
                    "n_samples": 16_000,
                    "padding_sec": 3.0,
                    "truncation_sec": 0.0,
                    "speech_fraction_padded": 0.5,
                    "speech_fraction_content": 0.9,
                    "sha256": "a" * 64,
                },
                {
                    "audio_file_name": "1.wav",
                    "duration_sec": 5.0,
                    "n_samples": 80_000,
                    "padding_sec": 0.0,
                    "truncation_sec": 1.0,
                    "speech_fraction_padded": 0.8,
                    "speech_fraction_content": 0.85,
                    "sha256": "b" * 64,
                },
            ]
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            audio_dir = Path(temp_dir)
            frame = self.module._build(
                metadata, analysis, audio_dir, REPO_ROOT
            )
        self.assertEqual(list(frame.columns), self.module.OUTPUT_COLUMNS)
        self.assertEqual(frame["label"].tolist(), [1, 0])
        self.assertEqual(frame["key"].tolist(), ["spoof", "bonafide"])
        self.assertEqual(frame["attack_id"].tolist(), ["-", "-"])
        self.assertEqual(frame["clip_id"].tolist(), ["0.wav", "1.wav"])


class SummarizerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = _load_script("e2_1_summarize_itw.py")

    def test_duration_buckets(self) -> None:
        bucket = self.module._duration_bucket
        self.assertEqual(bucket(0.5), "<2s")
        self.assertEqual(bucket(2.0), "2-3s")
        self.assertEqual(bucket(3.0), "3-4s")
        self.assertEqual(bucket(4.0), "4-6s")
        self.assertEqual(bucket(6.0), ">=6s")
        self.assertEqual(bucket(20.0), ">=6s")

    def test_spearman_directions(self) -> None:
        x = pd.Series([1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(
            self.module._spearman(x, pd.Series([10.0, 20.0, 30.0, 40.0])), 1.0
        )
        self.assertAlmostEqual(
            self.module._spearman(x, pd.Series([40.0, 30.0, 20.0, 10.0])), -1.0
        )
        self.assertIsNone(self.module._spearman(x, pd.Series([1.0] * 4)))

    def test_group_metrics_separable(self) -> None:
        frame = pd.DataFrame(
            {
                "label": [1, 1, 0, 0],
                "score": [0.9, 0.8, 0.2, 0.1],
            }
        )
        metrics = self.module._group_metrics(frame)
        self.assertEqual(metrics["n_total"], 4)
        self.assertEqual(metrics["n_bonafide"], 2)
        self.assertEqual(metrics["n_spoof"], 2)
        self.assertAlmostEqual(metrics["eer"], 0.0)
        self.assertAlmostEqual(metrics["auc"], 1.0)

    def test_matched_subset_is_class_balanced(self) -> None:
        # Spoof exists only in the upper half, so only the top bins can match.
        labels = [0] * 40 + [1] * 10 + [1] * 20 + [0] * 30
        frame = pd.DataFrame(
            {
                "label": labels,
                "variable": np.arange(len(labels), dtype=float),
            }
        )
        matched, used_bins = self.module._matched_speech_subset(
            frame, "variable", 5
        )
        self.assertGreater(used_bins, 0)
        self.assertEqual(
            int((matched["label"] == 0).sum()),
            int((matched["label"] == 1).sum()),
        )
        again, _ = self.module._matched_speech_subset(frame, "variable", 5)
        self.assertEqual(matched.index.tolist(), again.index.tolist())

    def test_speaker_rows_flags_small_speakers(self) -> None:
        rows: list[dict[str, object]] = []
        for index in range(80):
            rows.append(
                {
                    "clip_id": f"a{index}",
                    "label": 0 if index < 40 else 1,
                    "score": 0.1 if index < 40 else 0.9,
                    "speaker_id": "big",
                }
            )
        for index in range(6):
            rows.append(
                {
                    "clip_id": f"b{index}",
                    "label": 0 if index < 3 else 1,
                    "score": 0.2 if index < 3 else 0.8,
                    "speaker_id": "small",
                }
            )
        frame = pd.DataFrame(rows)
        speaker_rows = self.module._speaker_rows("ckpt", frame)
        by_speaker = {row["speaker_id"]: row for row in speaker_rows}
        self.assertTrue(by_speaker["big"]["stable"])
        self.assertFalse(by_speaker["small"]["stable"])
        self.assertEqual(by_speaker["big"]["n_bonafide"], 40)
        self.assertEqual(by_speaker["big"]["n_spoof"], 40)
        self.assertEqual(by_speaker["small"]["n_minority"], 3)

    def test_bootstrap_ci_is_ordered_and_bounded(self) -> None:
        rng = np.random.default_rng(0)
        rows = []
        for speaker in ("a", "b", "c"):
            for index in range(20):
                label = index % 2
                rows.append(
                    {
                        "speaker_id": speaker,
                        "label": label,
                        "score": float(
                            rng.uniform(0.3, 0.7)
                            + (0.15 if label else 0.0)
                        ),
                    }
                )
        frame = pd.DataFrame(rows)
        ci = self.module._bootstrap_ci(frame, n_boot=50, seed=42)
        self.assertLessEqual(ci["eer_ci_low"], ci["eer_ci_high"])
        self.assertLessEqual(ci["auc_ci_low"], ci["auc_ci_high"])
        for value in ci.values():
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)


if __name__ == "__main__":
    unittest.main()
