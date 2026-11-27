"""Small regression checks for scoring and reproducible exports."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import clip_features
import evaluate
import export_results


class EvaluationInputTests(unittest.TestCase):
    def setUp(self):
        self.faces = pd.DataFrame(
            {
                "face_id": ["a", "b", "c", "d", "e"],
                "founder_id": ["one", "one", "two", "two", "two"],
                "label": ["neutral", "happy", "surprised", "negative", "neutral"],
            }
        )
        self.preds = pd.DataFrame(
            {
                "face_id": self.faces.face_id,
                "method": "zeroshot",
                "backbone": "ViT-B-16",
                "view": "face",
                "K": "0",
                "seed": "-",
                "pred": self.faces.label,
            }
        )

    def test_missing_face_aborts_before_writing_scores(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(evaluate, "load_faces", return_value=self.faces):
            out = Path(tmp) / "scores"
            with self.assertRaises(SystemExit):
                evaluate.evaluate_split(self.preds.iloc[:-1], "test_random", None, 8, out)
            self.assertFalse(out.exists())

    def test_duplicate_face_aborts_before_writing_scores(self):
        duplicated = pd.concat([self.preds, self.preds.iloc[[0]]], ignore_index=True)
        with tempfile.TemporaryDirectory() as tmp, patch.object(evaluate, "load_faces", return_value=self.faces):
            out = Path(tmp) / "scores"
            with self.assertRaises(SystemExit):
                evaluate.evaluate_split(duplicated, "test_random", None, 8, out)
            self.assertFalse(out.exists())

    def test_evaluation_writes_csv_results_without_markdown_copy(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(evaluate, "load_faces", return_value=self.faces):
            out = Path(tmp) / "scores"
            evaluate.evaluate_split(self.preds, "test_random", None, 8, out)
            self.assertEqual({p.name for p in out.iterdir()}, {"metrics.csv", "per_class.csv", "confusion.csv"})


class ExportInputTests(unittest.TestCase):
    def test_eval_export_ignores_old_generated_markdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "data" / "results" / "eval" / "validation"
            source.mkdir(parents=True)
            for name in ("metrics.csv", "per_class.csv", "confusion.csv"):
                (source / name).write_text("result")
            (source / "summary.md").write_text("obsolete")
            with patch.object(export_results, "ROOT", root), patch.object(export_results, "RES", root / "results"), patch.object(
                export_results, "SOURCE_ROOTS", [root / "data" / "results"]
            ):
                with patch.object(export_results, "TABLE_GROUPS", {"eval": export_results.TABLE_GROUPS["eval"]}):
                    export_results.export_tables()
            published = root / "results" / "tables" / "eval" / "validation"
            self.assertEqual({p.name for p in published.iterdir()}, {"metrics.csv", "per_class.csv", "confusion.csv"})

    def test_partial_table_source_preserves_published_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "data" / "results" / "eval" / "test_random"
            source.mkdir(parents=True)
            (source / "metrics.csv").write_text("new")
            published = root / "results" / "tables" / "eval" / "test_random"
            published.mkdir(parents=True)
            (published / "metrics.csv").write_text("old")
            (published / "summary.md").write_text("published")
            with patch.object(export_results, "ROOT", root), patch.object(export_results, "RES", root / "results"), patch.object(
                export_results, "SOURCE_ROOTS", [root / "data" / "results"]
            ), patch.object(export_results, "TABLE_GROUPS", {"eval": ["*/metrics.csv", "*/summary.md"]}):
                with self.assertRaises(SystemExit):
                    export_results.export_tables()
            self.assertTrue((published / "metrics.csv").exists())
            self.assertEqual((published / "metrics.csv").read_text(), "old")
            self.assertEqual((published / "summary.md").read_text(), "published")

    def test_missing_figure_preserves_published_figures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "figures"
            source.mkdir()
            (source / "a.png").write_bytes(b"new")
            published = root / "results" / "figures"
            published.mkdir(parents=True)
            (published / "a.png").write_bytes(b"old")
            (published / "b.png").write_bytes(b"keep")
            with patch.object(export_results, "RES", root / "results"), patch.object(
                export_results, "FIG_SRC", source
            ), patch.object(export_results, "FIGURES", ["a", "b"]):
                with self.assertRaises(SystemExit):
                    export_results.export_figures()
            self.assertTrue((published / "a.png").exists())
            self.assertEqual((published / "a.png").read_bytes(), b"old")
            self.assertEqual((published / "b.png").read_bytes(), b"keep")

    def test_later_incomplete_table_group_does_not_replace_earlier_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "data" / "results"
            (source / "eval").mkdir(parents=True)
            (source / "eval" / "metrics.csv").write_text("new")
            (source / "rq2").mkdir()
            (source / "rq2" / "metrics.csv").write_text("partial")
            published = root / "results" / "tables"
            for group in ("eval", "rq2"):
                (published / group).mkdir(parents=True)
                (published / group / "metrics.csv").write_text("old")
            (published / "rq2" / "summary.md").write_text("keep")
            with patch.object(export_results, "ROOT", root), patch.object(export_results, "RES", root / "results"), patch.object(
                export_results, "SOURCE_ROOTS", [source]
            ), patch.object(export_results, "TABLE_GROUPS", {"eval": ["metrics.csv"], "rq2": ["metrics.csv", "summary.md"]}):
                with self.assertRaises(SystemExit):
                    export_results.export_tables()
            self.assertEqual((published / "eval" / "metrics.csv").read_text(), "old")

    def test_copy_failure_keeps_published_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            table_source = root / "data" / "results" / "eval"
            table_source.mkdir(parents=True)
            (table_source / "metrics.csv").write_text("new")
            table = root / "results" / "tables" / "eval" / "metrics.csv"
            table.parent.mkdir(parents=True)
            table.write_text("old")
            figure_source = root / "figures"
            figure_source.mkdir()
            (figure_source / "a.png").write_bytes(b"new")
            figure = root / "results" / "figures" / "a.png"
            figure.parent.mkdir()
            figure.write_bytes(b"old")
            with patch.object(export_results, "ROOT", root), patch.object(export_results, "RES", root / "results"), patch.object(
                export_results, "SOURCE_ROOTS", [root / "data" / "results"]
            ), patch.object(export_results, "TABLE_GROUPS", {"eval": ["metrics.csv"]}), patch.object(
                export_results, "FIG_SRC", figure_source
            ), patch.object(export_results, "FIGURES", ["a"]), patch.object(
                export_results.shutil, "copy2", side_effect=OSError("copy failed")
            ):
                with self.assertRaises(OSError):
                    export_results.export_tables()
                with self.assertRaises(OSError):
                    export_results.export_figures()
            self.assertTrue(table.exists())
            self.assertTrue(figure.exists())
            self.assertEqual(table.read_text(), "old")
            self.assertEqual(figure.read_bytes(), b"old")


class FeatureCacheTests(unittest.TestCase):
    def test_changed_crop_is_encoded_again(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            crops = root / "data" / "crops"
            crops.mkdir(parents=True)
            crop = crops / "one.jpg"
            crop.write_bytes(b"original")
            with patch.object(clip_features, "ROOT", root), patch.object(
                clip_features, "CROPS_DIRS", {"face": crops}
            ), patch.object(clip_features, "OUT_DIR", root / "data" / "features"), patch.object(
                clip_features, "pick_device", return_value="cpu"
            ), patch.object(clip_features, "encode", return_value=np.ones((1, 2))) as encode, patch.object(
                sys, "argv", ["clip_features.py", "--models", "RN50"]
            ):
                clip_features.main()
                clip_features.main()
                self.assertEqual(encode.call_count, 1)
                crop.write_bytes(b"changed")
                clip_features.main()
                self.assertEqual(encode.call_count, 2)

    def test_changed_crop_invalidates_interrupted_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            crop = root / "one.jpg"
            crop.write_bytes(b"changed")
            checkpoint = root / "checkpoint"
            checkpoint.mkdir()
            (checkpoint / "crops.txt").write_text("save_every=1\none.jpg")
            np.save(checkpoint / "part_000000.npy", np.array([[1.0, 2.0]]))
            with patch.object(clip_features, "load_model", side_effect=RuntimeError("recompute")):
                with self.assertRaisesRegex(RuntimeError, "recompute"):
                    clip_features.encode("RN50", [crop], "cpu", 1, checkpoint, 1)


if __name__ == "__main__":
    unittest.main()
