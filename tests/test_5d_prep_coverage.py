import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from lynceus.processing.controller import PipelineController
from lynceus.processing.controller_reuse import _effective_reuse, _entry_role_files


class TestEffectiveReusePrep(unittest.TestCase):
    def test_effective_reuse_node_caps_exception_and_missing_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            prev = Path(tmp) / "prev"
            (prev / "artifacts").mkdir(parents=True)
            matched = {
                "n_err": (prev, {"files": ["a.tif"]}),
                "n1": (prev, {"files": ["missing.tif"]}),
                "n2": (prev, {"files": ["missing2.tif"]}),
            }

            def _caps(iid, cfg):
                if iid == "n_err":
                    raise RuntimeError("boom")
                return {"tile_task": True, "barrier_task": iid == "n2"}

            tile_r, bar_r = _effective_reuse(
                ["n_err", "n1", "n2"],
                [("n1", "n2", "stream", "stream")],
                matched,
                {},
                node_caps=_caps,
                entry_role_files=_entry_role_files,
                stream_in_types={"stream"},
            )
            self.assertEqual(tile_r, {"n2"})
            self.assertEqual(bar_r, set())

    def test_effective_reuse_stream_consumer_keeps_upstream_tile_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            prev = Path(tmp) / "prev"
            (prev / "artifacts").mkdir(parents=True)
            (prev / "artifacts" / "out.tif").write_text("ok", encoding="utf-8")
            matched = {
                "n1": (prev, {"files": ["t/tile_0.laz"]}),
                "n2": (prev, {"files": ["out.tif"]}),
            }

            def _caps(iid, cfg):
                if iid == "n1":
                    return {"tile_task": True}
                return {"barrier_task": True}

            tile_r, bar_r = _effective_reuse(
                ["n1", "n2"],
                [("n1", "n2", "stream", "stream")],
                matched,
                {},
                node_caps=_caps,
                entry_role_files=_entry_role_files,
                stream_in_types={"stream"},
            )
            self.assertEqual(tile_r, {"n1"})
            self.assertEqual(bar_r, {"n2"})


class TestSweepSessionPrep(unittest.TestCase):
    def test_sweep_session_removes_tiles_and_empty_dirs_keeps_finals(self):
        ctrl = PipelineController()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session_dir = root / "session"
            artifacts = session_dir / "artifacts"
            tiles_dir = session_dir / "tiles"
            outside = root / "outside.txt"
            outside.write_text("keep", encoding="utf-8")
            artifacts.mkdir(parents=True)
            tiles_dir.mkdir(parents=True)
            final_file = artifacts / "final.tif"
            final_file.write_text("final", encoding="utf-8")
            temp_tile = tiles_dir / "tile_0.laz"
            temp_tile.write_text("tile", encoding="utf-8")
            empty_dir = artifacts / "empty_sub"
            empty_dir.mkdir()

            removed = ctrl._sweep_session(session_dir)
            self.assertEqual(removed, 0)
            self.assertTrue(final_file.is_file())
            self.assertTrue(outside.is_file())

    def test_sweep_session_handles_oserror_on_unlink(self):
        ctrl = PipelineController()
        with tempfile.TemporaryDirectory() as tmp:
            session_dir = Path(tmp) / "session"
            tiles_dir = session_dir / "tiles"
            tiles_dir.mkdir(parents=True)
            temp_tile = tiles_dir / "tile_0.laz"
            temp_tile.write_text("tile", encoding="utf-8")
            with patch.object(Path, "unlink", side_effect=OSError("locked")):
                ctrl._sweep_session(session_dir)
            self.assertTrue(temp_tile.is_file())
