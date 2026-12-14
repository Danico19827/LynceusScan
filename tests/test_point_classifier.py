# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Tests for the one-class point classifier (train on classified, apply to another cloud)."""

from __future__ import annotations

import tempfile
import unittest
import zipfile
from pathlib import Path

import laspy
import numpy as np
import rasterio
from rasterio.transform import Affine


def _scene(seed: int, density: float, buildings, trees, area: float = 80.0):
    """Synthetic scene: sloped ground, box buildings (roof + walls) and tree blobs."""
    rng = np.random.default_rng(seed)
    xs, ys, zs, cls = [], [], [], []

    def ground_z(x):
        return 0.02 * x

    n_g = int(area * area * density)
    gx = rng.uniform(0, area, n_g)
    gy = rng.uniform(0, area, n_g)
    xs.append(gx), ys.append(gy), zs.append(ground_z(gx) + rng.normal(0, 0.03, n_g))
    cls.append(np.full(n_g, 2))
    for bx, by, w, d, h in buildings:
        n_roof = int(w * d * density)
        rx = rng.uniform(bx, bx + w, n_roof)
        ry = rng.uniform(by, by + d, n_roof)
        xs.append(rx), ys.append(ry), zs.append(ground_z(rx) + h + rng.normal(0, 0.03, n_roof))
        cls.append(np.full(n_roof, 6))
        for fx, fy, length, along_x in (
            (bx, by, w, True), (bx, by + d, w, True), (bx, by, d, False), (bx + w, by, d, False),
        ):
            n_wall = int(length * h * density)
            t = rng.uniform(0, length, n_wall)
            wx = fx + t if along_x else np.full(n_wall, fx)
            wy = np.full(n_wall, fy) if along_x else fy + t
            wz = ground_z(wx) + rng.uniform(0, h, n_wall)
            xs.append(wx), ys.append(wy), zs.append(wz)
            cls.append(np.full(n_wall, 6))
    for tx, ty, radius, height in trees:
        n_t = int(density * 60)
        px = tx + rng.normal(0, radius / 2, n_t)
        py = ty + rng.normal(0, radius / 2, n_t)
        pz = ground_z(px) + rng.uniform(1.0, height, n_t)
        xs.append(px), ys.append(py), zs.append(pz)
        cls.append(np.full(n_t, 5))
    return (
        np.concatenate(xs) + 350000.0,
        np.concatenate(ys) + 7390000.0,
        np.concatenate(zs),
        np.concatenate(cls).astype(np.uint8),
    )


def _write_laz(path: Path, xs, ys, zs, cls, point_format: int = 1) -> None:
    hdr = laspy.LasHeader(version="1.4", point_format=point_format)
    hdr.scales = np.array([0.001, 0.001, 0.001])
    hdr.offsets = np.array([350000.0, 7390000.0, 0.0])
    rec = laspy.ScaleAwarePointRecord.zeros(
        xs.shape[0], point_format=hdr.point_format, scales=hdr.scales, offsets=hdr.offsets
    )
    rec.x, rec.y, rec.z = xs, ys, zs
    rec.classification = cls
    with laspy.open(str(path), mode="w", header=hdr) as writer:
        writer.write_points(rec)


class PointClassifierTests(unittest.TestCase):
    def test_learns_buildings_on_sparse_classified_and_transfers_to_dense_unclassified(self) -> None:
        from lynceus.nodes.ml.apply_point_classifier import tile_apply_point_classifier
        from lynceus.nodes.ml.train_point_classifier import barrier_train_point_classifier

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_b = [(8, 8, 12, 10, 8), (52, 10, 10, 14, 6), (10, 52, 14, 12, 9), (54, 54, 12, 12, 7)]
            train_t = [(30, 30, 3, 8), (40, 62, 3, 7), (68, 36, 3, 9)]
            xs, ys, zs, cls = _scene(1, 6.0, train_b, train_t)
            train_laz = root / "train.laz"
            _write_laz(train_laz, xs, ys, zs, cls)

            out = barrier_train_point_classifier({
                "session_dir": str(root / "sess"),
                "point_cloud_path": str(train_laz),
                "target_class": 6,
                "validation_block_m": 20.0,
                "n_trees": 80,
                "max_samples_per_class": 60000,
            })
            self.assertGreaterEqual(out["f1"], 0.85)
            self.assertTrue(zipfile.is_zipfile(out["ml_model"]))
            self.assertIn("importance:", Path(out["table"]).read_text(encoding="utf-8"))

            # Different layout, 3x denser, NO classification (all class 1)
            test_b = [(14, 20, 16, 9, 10), (50, 46, 11, 13, 5)]
            test_t = [(34, 60, 3, 8), (66, 14, 3, 7)]
            bx, by, bz, bcls = _scene(2, 20.0, test_b, test_t)
            test_laz = root / "test.laz"
            _write_laz(test_laz, bx, by, bz, np.ones_like(bcls))

            res = tile_apply_point_classifier(
                {"tile_id": "t1", "file": str(test_laz)},
                {"session_dir": str(root / "sess_apply"), "in1_path": out["ml_model"], "min_confidence": 0.5},
            )
            with laspy.open(res["output"]) as reader:
                pts = reader.read()
            self.assertIn("class_prob", pts.point_format.dimension_names)
            pred = np.asarray(pts.classification) == 6
            truth = bcls == 6
            tp = int(np.sum(pred & truth))
            precision = tp / max(1, int(pred.sum()))
            recall = tp / max(1, int(truth.sum()))
            f1 = 2 * precision * recall / max(1e-9, precision + recall)
            self.assertGreaterEqual(f1, 0.85, f"precision={precision:.3f} recall={recall:.3f}")
            # Undetected points keep their original class
            self.assertTrue(np.all(np.asarray(pts.classification)[~pred] == 1))

            # Protected classes (e.g. Ground = 2) are never overwritten even at low threshold
            prot_laz = root / "prot.laz"
            _write_laz(prot_laz, bx, by, bz, np.where(bcls == 2, 2, 1))
            res_prot = tile_apply_point_classifier(
                {"tile_id": "t_prot", "file": str(prot_laz)},
                {
                    "session_dir": str(root / "sess_prot"),
                    "in1_path": out["ml_model"],
                    "min_confidence": 0.05,
                    "protect_classes": "2",
                },
            )
            with laspy.open(res_prot["output"]) as reader:
                pts_prot = reader.read()
            self.assertTrue(np.all(np.asarray(pts_prot.classification)[bcls == 2] == 2))

    def test_legacy_format_classification_survives_sample_raster_node(self) -> None:
        from lynceus.nodes.lidar.clean.sample_raster_to_cloud import tile_sample_raster_to_cloud

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            xs = np.array([350005.0, 350015.0, 350025.0, 350035.0])
            ys = np.full(4, 7389995.0)
            cls = np.array([2, 6, 5, 6], dtype=np.uint8)
            laz = root / "legacy.laz"
            _write_laz(laz, xs, ys, np.array([1.0, 2.0, 3.0, 4.0]), cls, point_format=1)
            tif = root / "idx.tif"
            tr = Affine.translation(350000.0, 7390000.0) * Affine.scale(10.0, -10.0)
            with rasterio.open(
                tif, "w", driver="GTiff", height=1, width=4, count=1, dtype="float32", transform=tr
            ) as ds:
                ds.write(np.full((1, 4), 0.5, dtype=np.float32), 1)
            res = tile_sample_raster_to_cloud(
                {"tile_id": "t", "file": str(laz)},
                {"session_dir": str(root / "s"), "in1_path": str(tif), "custom_names": "idx"},
            )
            with laspy.open(res["output"]) as reader:
                out = reader.read()
            self.assertEqual(list(np.asarray(out.classification)), list(cls))

    def test_untrusted_model_types_are_refused(self) -> None:
        import skops.io as sio

        from lynceus.processing import point_classifier

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "evil.lxm"
            with zipfile.ZipFile(path, "w") as zf:
                zf.writestr("meta.json", '{"schema": "lynceus-point-classifier"}')
                zf.writestr("model.skops", sio.dumps(__import__("types").SimpleNamespace(a=1)))
                # SimpleNamespace lives in 'types' -> not in the allow-list
            with self.assertRaises(RuntimeError):
                point_classifier.load_model(str(path))

    def test_multiclass_folder_training_leave_plots_out_and_apply(self) -> None:
        from lynceus.nodes.ml.apply_point_classifier import tile_apply_point_classifier
        from lynceus.nodes.ml.train_point_classifier import barrier_train_point_classifier

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "plots"
            folder.mkdir()
            for idx in range(3):
                bx, by, bz, bcls = _scene(
                    10 + idx,
                    10.0,
                    [(12 + idx, 16, 14, 10, 9)],
                    [(45, 42, 4, 8)],
                )
                _write_laz(folder / f"plot_{idx:02d}.laz", bx, by, bz, bcls)

            out = barrier_train_point_classifier({
                "session_dir": str(root / "sess_mc"),
                "training_folder": str(folder),
                "target_classes": "all",
                "validation_fraction": 0.34,
                "n_trees": 50,
                "max_samples_per_class": 20000,
                "feature_radii": "1, 2, 4",
            })
            self.assertEqual(out["mode"], "multiclass")
            metrics_csv = Path(out["table"]).read_text(encoding="utf-8")
            self.assertIn("leave_plots_out", metrics_csv)
            self.assertIn("macro_f1", metrics_csv)

            tx, ty, tz, tcls = _scene(99, 12.0, [(20, 20, 12, 10, 8)], [(50, 50, 4, 8)])
            test_laz = root / "test_mc.laz"
            _write_laz(test_laz, tx, ty, tz, np.ones_like(tcls))
            res = tile_apply_point_classifier(
                {"tile_id": "t_mc", "file": str(test_laz)},
                {
                    "session_dir": str(root / "sess_apply_mc"),
                    "in1_path": out["ml_model"],
                    "min_confidence": 0.4,
                    "protect_classes": "",
                },
            )
            with laspy.open(res["output"]) as r:
                pts = r.read()
            pred_cls = set(np.unique(np.asarray(pts.classification)).tolist())
            self.assertIn(6, pred_cls)
            self.assertIn(2, pred_cls)

    def test_apply_upgrades_legacy_pdrf3_to_las14_pdrf7_when_class_gt_31(self) -> None:
        from lynceus.nodes.ml.apply_point_classifier import tile_apply_point_classifier
        from lynceus.nodes.ml.train_point_classifier import barrier_train_point_classifier

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bx, by, bz, bcls = _scene(5, 10.0, [(14, 16, 12, 10, 9)], [(44, 42, 4, 8)])
            train_cls = np.where(bcls == 6, 64, bcls).astype(np.uint8)
            train_laz = root / "train64.laz"
            _write_laz(train_laz, bx, by, bz, train_cls, point_format=6)

            out = barrier_train_point_classifier({
                "session_dir": str(root / "sess_tr64"),
                "point_cloud_path": str(train_laz),
                "target_class": 64,
                "n_trees": 30,
                "max_samples_per_class": 20000,
                "feature_radii": "1, 2, 4",
            })

            # Legacy PDRF 3 (has RGB -> must promote to LAS 1.4 PDRF 7)
            hdr = laspy.LasHeader(point_format=3, version="1.2")
            hdr.scales = [0.001, 0.001, 0.001]
            hdr.offsets = [float(bx.min()), float(by.min()), float(bz.min())]
            las = laspy.LasData(hdr)
            las.x, las.y, las.z = bx, by, bz
            las.classification = np.ones_like(bcls)
            las.red = np.full(bx.shape, 100, dtype=np.uint16)
            las.green = np.full(bx.shape, 150, dtype=np.uint16)
            las.blue = np.full(bx.shape, 200, dtype=np.uint16)
            legacy_laz = root / "legacy_pdrf3.laz"
            las.write(str(legacy_laz))

            res = tile_apply_point_classifier(
                {"tile_id": "t_upg", "file": str(legacy_laz)},
                {
                    "session_dir": str(root / "sess_upg"),
                    "in1_path": out["ml_model"],
                    "min_confidence": 0.5,
                    "upgrade_to_las14": True,
                },
            )
            self.assertTrue(res.get("warnings"))
            with laspy.open(res["output"]) as r:
                self.assertEqual(str(r.header.version), "1.4")
                self.assertEqual(int(r.header.point_format.id), 7)
                pts = r.read()
                self.assertIn(64, set(np.unique(np.asarray(pts.classification)).tolist()))


class CloudTileCollectionTests(unittest.TestCase):
    def test_provider_tiles_follow_the_run_format(self) -> None:
        from lynceus.processing.pattern_ml import _collect_cloud_tiles

        with tempfile.TemporaryDirectory() as tmp:
            stream = Path(tmp) / "decimated"
            stream.mkdir()
            (stream / "tag_c0000_r0000.las").write_bytes(b"x")
            ctx = {
                "session_dir": tmp,
                "intermediate_ext": "las",
                "_point_cloud_sources": [
                    {
                        "point_cloud_dir": "decimated",
                        "tiles": [{"tile_id": "tag_c0000_r0000"}],
                    }
                ],
            }
            self.assertEqual(
                [t["file"] for t in _collect_cloud_tiles(ctx)],
                [str(stream / "tag_c0000_r0000.las")],
            )
            # A bundle reused from a LAZ session keeps its own extension.
            ctx["intermediate_ext"] = "laz"
            self.assertEqual(len(_collect_cloud_tiles(ctx)), 1)


class StemFeatureTests(unittest.TestCase):
    def test_column_is_vertical_and_plane_is_level(self) -> None:
        from lynceus.processing.point_features import compute_point_features

        rng = np.random.default_rng(0)
        z = np.linspace(0.0, 6.0, 900)
        trunk = np.column_stack(
            [rng.normal(0.0, 0.03, z.size), rng.normal(0.0, 0.03, z.size), z]
        )
        plane_xy = rng.uniform(-2.0, 2.0, (900, 2))
        plane = np.column_stack([plane_xy[:, 0], plane_xy[:, 1], np.full(900, 5.0)])
        for cloud, column in ((trunk, True), (plane, False)):
            fs = compute_point_features(
                cloud[:, 0], cloud[:, 1], cloud[:, 2],
                radii=(1.0,), height_cells=(4.0,),
            )
            names = list(fs.names)
            values = fs.take()
            aspect = np.nanmedian(values[:, names.index("r1_aspect_ratio")])
            level = np.nanmedian(values[:, names.index("r1_z_level_frac")])
            if column:
                self.assertGreater(aspect, 3.0)
                self.assertLess(level, 0.5)
            else:
                self.assertLess(aspect, 0.5)
                self.assertGreater(level, 0.8)


if __name__ == "__main__":
    unittest.main()
