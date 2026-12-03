# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Characterization tests for path handling before the PTH cleanup.

These pin the current behavior: source fingerprints are based on the file
itself, not on how the path is spelled, while instance configs enter node
fingerprints verbatim; project and session metadata round-trip path strings
without normalizing separators.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from lynceus import project as project_io
from lynceus.plugins.importer import import_extension
from lynceus.plugins.manifest import ExtensionManifest
from lynceus.plugins.registry import PluginManager
from lynceus.processing.controller import PipelineController

LOADER = "lynceus.nodes.lidar.source.load_las_laz"


class SourceFingerprintTests(unittest.TestCase):
    def test_path_spellings_share_the_same_source_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.copc.laz"
            path.write_bytes(b"same bytes")
            controller = PipelineController()
            spellings = [str(path), path.as_posix()]
            if os.name == "nt":
                spellings.append(str(path).upper())
            fingerprints = {
                controller._source_fingerprint(spelling)
                for spelling in spellings
            }
            self.assertEqual(len(fingerprints), 1)

    @unittest.skipUnless(hasattr(os, "chdir"), "chdir required")
    def test_relative_and_absolute_paths_share_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "sample.copc.laz"
            path.write_bytes(b"relative bytes")
            controller = PipelineController()
            previous = os.getcwd()
            try:
                os.chdir(folder)
                relative = controller._source_fingerprint("sample.copc.laz")
            finally:
                os.chdir(previous)
            absolute = controller._source_fingerprint(str(path))
            self.assertEqual(relative, absolute)


class NodeFingerprintTests(unittest.TestCase):
    def setUp(self) -> None:
        self.controller = PipelineController()
        self.controller._modules = {"loader": LOADER}
        self.controller._run_operator = None

    def _fingerprint(self, config: dict) -> str:
        return self.controller._node_fingerprints(
            ["loader"], [], {"loader": config}, {}
        )["loader"]

    def test_config_path_is_part_of_the_reuse_key(self) -> None:
        posix = {
            "file_path": "C:/data/sample.copc.laz",
            "__src_fp__:file_path": "abc123",
        }
        windows = {
            "file_path": r"C:\data\sample.copc.laz",
            "__src_fp__:file_path": "abc123",
        }
        self.assertEqual(self._fingerprint(posix), self._fingerprint(posix))
        self.assertNotEqual(self._fingerprint(posix), self._fingerprint(windows))

    def test_src_fp_value_changes_the_reuse_key(self) -> None:
        first = {
            "file_path": "C:/data/sample.copc.laz",
            "__src_fp__:file_path": "aaaa",
        }
        second = {
            "file_path": "C:/data/sample.copc.laz",
            "__src_fp__:file_path": "bbbb",
        }
        self.assertNotEqual(self._fingerprint(first), self._fingerprint(second))


class SerializedPathsTests(unittest.TestCase):
    def test_project_round_trip_keeps_separators_and_double_suffix(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "paths.lynx"
            document = {
                "nodes": [],
                "edges": [],
                "view": {},
                "name": "path characterization",
                "paths": {
                    "posix": "C:/data/sample.copc.laz",
                    "windows": r"C:\data\sample.copc.laz",
                    "relative": "data/sample.copc.laz",
                },
            }
            project_io.save_project(path, document)
            loaded = project_io.load_project(path)
            self.assertEqual(loaded["paths"], document["paths"])

    def test_session_meta_round_trip_keeps_path_strings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "session_meta.json"
            payload = {
                "sources": [
                    {"file": "C:/data/sample.copc.laz"},
                    {"file": r"C:\data\sample.copc.laz"},
                ],
                "session_dir": "C:/out/session",
            }
            path.write_text(json.dumps(payload), encoding="utf-8")
            loaded = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(loaded, payload)


class ExtensionPathTests(unittest.TestCase):
    def test_manifest_root_and_payload_are_resolved_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "pack"
            root.mkdir(parents=True)
            (root / "theme.json").write_text("{}", encoding="utf-8")
            manifest_path = root / "manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "schema_version": 2,
                        "id": "acme-paths",
                        "version": "1.0.0",
                        "kind": "theme",
                        "display_name": "Paths",
                        "author": "Test",
                        "payload": {"palette": "theme.json"},
                    }
                ),
                encoding="utf-8",
            )
            manifest = ExtensionManifest.load(manifest_path)
            self.assertEqual(manifest.root, root.resolve())
            self.assertEqual(
                manifest.palette_file(),
                (root / "theme.json").resolve(),
            )

    def test_extensions_dir_is_stored_resolved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manager = PluginManager(extensions_dir=tmp)
            self.assertEqual(manager.extensions_dir, Path(tmp).resolve())

    def test_imported_node_destination_keeps_relative_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "acme.node.py"
            source.write_text(
                "\n".join(
                    [
                        'NODE_ID = "acme.node"',
                        'NODE_AUTHOR = "Test"',
                        'NODE_NAME = "Node"',
                        'NODE_FOLDER = "acme"',
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            extensions = Path(tmp) / "extensions"
            result = import_extension(source, extensions)
            self.assertEqual(
                result.destination,
                (extensions.resolve() / "nodes" / "acme" / "acme.node.py"),
            )


if __name__ == "__main__":
    unittest.main()
