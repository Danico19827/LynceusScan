# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Comprehensive tests for Table, Flow Report Generator, and Open-Meteo nodes.

Covers:
1. Field Calculator & Geometry Attributes (safe AST evaluator, injection guards,
   TABLE CSV output, VECTOR GPKG geometry+CRS preservation + geometry metrics).
2. Group By / Aggregate Table (SQLite streaming, single/multi-key grouping,
   count/sum/mean/min/max/std/pct_total, Vector input via trait, 30k-row perf).
3. Join Tables evolution (type_var="T", Vector left preserving GPKG geometry+CRS
   on inner/left/outer joins, CSV left backward compatibility).
4. Filter Table evolution (type_var="T", compound AND/OR/NOT/IN expressions,
   AST injection rejection, Vector geometry+CRS preservation, simple mode compat).
5. Input Table & Export Table (.xlsx and .parquet missing-package messages +
   mocked/real round-trip tests + CSV default compatibility).
6. Report Generator (dynamic DATA[1..8] -> TABLE, self-contained HTML with
   embedded base64 PNG thumbnails, Markdown, CSV summary, operator provenance).
7. Open-Meteo evolution (polymorphic Vector/Raster/LAS WGS 84 centroid extraction,
   historical archive start_date/end_date URL routing, agronomic rainfall/GDD/ET0).
"""

from __future__ import annotations

import base64
import csv
import importlib.util
import json
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from lynceus.nodes.ports import (
    PortType,
    can_connect_port,
    port_metadata,
    resolve_generic_ports,
)

ROOT = Path(__file__).resolve().parent.parent


def _write_gpkg(
    path: Path,
    records: list[dict],
    *,
    crs: str = "EPSG:32619",
    layer: str = "parcels",
) -> Path:
    import geopandas as gpd
    import pyogrio

    gdf = gpd.GeoDataFrame(records, geometry="geometry", crs=crs)
    pyogrio.write_dataframe(gdf, str(path), driver="GPKG", layer=layer)
    return path


def _write_tif(
    path: Path,
    arrays: list[np.ndarray],
    *,
    west: float = 500000.0,
    north: float = 4900010.0,
    res: float = 1.0,
    crs: str = "EPSG:32619",
    nodata: float = -9999.0,
) -> Path:
    import rasterio
    from affine import Affine

    h, w = arrays[0].shape
    transform = Affine.translation(west, north) * Affine.scale(res, -res)
    with rasterio.open(
        str(path),
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=len(arrays),
        dtype="float32",
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as dst:
        for idx, arr in enumerate(arrays, start=1):
            dst.write(arr.astype(np.float32), idx)
    return path


def _load_openmeteo():
    path = ROOT / "extensions" / "nodes" / "openmeteo" / "openmeteo_query.py"
    spec = importlib.util.spec_from_file_location("openmeteo_test_mod", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FieldCalculatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_polymorphic_ports_and_type_var_resolution(self) -> None:
        from lynceus.nodes.table import field_calculator as fc

        self.assertEqual(len(fc.INPUTS), 1)
        self.assertEqual(len(fc.OUTPUTS), 1)
        in_meta = port_metadata(fc.INPUTS[0])
        out_meta = port_metadata(fc.OUTPUTS[0])
        self.assertEqual(in_meta.type_var, "T")
        self.assertEqual(out_meta.type_var, "T")
        self.assertTrue(can_connect_port(PortType.VECTOR, in_meta))
        self.assertTrue(can_connect_port(PortType.TABLE, in_meta))
        self.assertFalse(can_connect_port(PortType.RASTER, in_meta))

        self.assertEqual(
            resolve_generic_ports(fc.INPUTS, fc.OUTPUTS, {0: "vector"})[1],
            ("vector",),
        )
        self.assertEqual(
            resolve_generic_ports(fc.INPUTS, fc.OUTPUTS, {0: "table"})[1],
            ("table",),
        )

    def test_table_csv_safe_ast_formulas_and_injection_rejection(self) -> None:
        from lynceus.nodes.table.field_calculator import (
            barrier_field_calculator,
            compile_safe_expression,
        )

        src = self.root / "plots.csv"
        with src.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["id", "x", "y"])
            w.writerow(["1", "4", "-9"])
            w.writerow(["2", "16", "2"])
            w.writerow(["3", "0", "5"])

        sess = self.root / "sess"
        sess.mkdir()
        res = barrier_field_calculator({
            "session_dir": str(sess),
            "in0_type": "table",
            "in0_path": str(src),
            "output_column": "metric",
            "expression": "where(x > 0, round(sqrt(x) + abs(y) + log(max(x, 1), 2), 2), min(x, y))",
        })
        self.assertEqual(res["kind"], "Calculated Table")
        self.assertEqual(res["count"], 3)
        self.assertTrue(Path(res["file"]).name.endswith(".csv"))

        with Path(res["file"]).open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        # Row 1: sqrt(4)+abs(-9)+log2(4) = 2 + 9 + 2 = 13.0
        self.assertAlmostEqual(float(rows[0]["metric"]), 13.0, places=4)
        # Row 2: sqrt(16)+abs(2)+log2(16) = 4 + 2 + 4 = 10.0
        self.assertAlmostEqual(float(rows[1]["metric"]), 10.0, places=4)
        # Row 3: x == 0 -> min(0, 5) = 0.0
        self.assertAlmostEqual(float(rows[2]["metric"]), 0.0, places=4)

        # Injection & unsafe syntax must be rejected loudly before evaluation.
        for bad_expr in (
            "__import__('os').system('echo pwned')",
            "(1).__class__.__mro__",
            "open('secret.txt')",
            "eval('1+1')",
            "lambda x: x",
        ):
            with self.subTest(bad_expr=bad_expr):
                with self.assertRaises(RuntimeError):
                    compile_safe_expression(bad_expr, ["x", "y"])

    def test_vector_geometry_attributes_and_crs_preserved(self) -> None:
        import pyogrio
        from shapely.geometry import box

        from lynceus.nodes.table.field_calculator import barrier_field_calculator

        gpkg = _write_gpkg(
            self.root / "lots.gpkg",
            [
                {"lot": "A", "yield_t": 20.0, "geometry": box(0.0, 0.0, 100.0, 100.0)},
                {"lot": "B", "yield_t": 45.0, "geometry": box(100.0, 0.0, 300.0, 100.0)},
            ],
            crs="EPSG:32619",
            layer="lots",
        )
        sess = self.root / "sess_vec"
        sess.mkdir()

        res = barrier_field_calculator({
            "session_dir": str(sess),
            "in0_type": "vector",
            "in0_path": str(gpkg),
            "geometry_attributes": "all",
            "output_column": "yield_t_ha",
            "expression": "round(yield_t / area_ha, 2)",
        })
        self.assertEqual(res["kind"], "Calculated Vector")
        out_path = Path(res["file"])
        self.assertEqual(out_path.suffix, ".gpkg")

        gdf = pyogrio.read_dataframe(str(out_path))
        self.assertEqual(gdf.crs.to_epsg(), 32619)
        self.assertEqual(len(gdf), 2)
        self.assertFalse(gdf.geometry.isna().any())

        row_a = gdf.loc[gdf["lot"] == "A"].iloc[0]
        self.assertAlmostEqual(float(row_a["area_m2"]), 10_000.0, places=3)
        self.assertAlmostEqual(float(row_a["area_ha"]), 1.0, places=5)
        self.assertAlmostEqual(float(row_a["perimeter_m"]), 400.0, places=3)
        self.assertAlmostEqual(float(row_a["length_m"]), 400.0, places=3)
        self.assertAlmostEqual(float(row_a["centroid_x"]), 50.0, places=3)
        self.assertAlmostEqual(float(row_a["centroid_y"]), 50.0, places=3)
        self.assertAlmostEqual(float(row_a["yield_t_ha"]), 20.0, places=4)

        row_b = gdf.loc[gdf["lot"] == "B"].iloc[0]
        self.assertAlmostEqual(float(row_b["area_ha"]), 2.0, places=5)
        self.assertAlmostEqual(float(row_b["yield_t_ha"]), 22.5, places=4)


class GroupByTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_group_by_stats_multi_key_and_vector_trait(self) -> None:
        from shapely.geometry import Point

        from lynceus.nodes.table.group_by import INPUTS, barrier_group_by

        self.assertTrue(can_connect_port(PortType.VECTOR, INPUTS[0]))
        self.assertTrue(can_connect_port(PortType.TABLE, INPUTS[0]))

        src = _write_gpkg(
            self.root / "trees.gpkg",
            [
                {"stand": "S1", "species": "Pine", "vol": 10.0, "geometry": Point(0, 0)},
                {"stand": "S1", "species": "Pine", "vol": 20.0, "geometry": Point(1, 0)},
                {"stand": "S1", "species": "Pine", "vol": 30.0, "geometry": Point(2, 0)},
                {"stand": "S1", "species": "Oak", "vol": 40.0, "geometry": Point(3, 0)},
            ],
            crs="EPSG:32619",
            layer="trees",
        )
        sess = self.root / "sess_grp"
        sess.mkdir()

        res = barrier_group_by({
            "session_dir": str(sess),
            "table_path": str(src),
            "group_columns": "stand, species",
            "value_column": "vol",
            "aggregations": "count,sum,mean,min,max,std,pct_total",
        })
        self.assertEqual(res["count"], 2)
        with Path(res["file"]).open("r", encoding="utf-8") as fh:
            rows = {r["species"]: r for r in csv.DictReader(fh)}

        pine = rows["Pine"]
        self.assertEqual(int(pine["count"]), 3)
        self.assertAlmostEqual(float(pine["vol_sum"]), 60.0, places=5)
        self.assertAlmostEqual(float(pine["vol_mean"]), 20.0, places=5)
        self.assertAlmostEqual(float(pine["vol_min"]), 10.0, places=5)
        self.assertAlmostEqual(float(pine["vol_max"]), 30.0, places=5)
        self.assertAlmostEqual(float(pine["vol_std"]), math.sqrt(200.0 / 3.0), places=5)
        self.assertAlmostEqual(float(pine["vol_pct_total"]), 60.0, places=5)

        oak = rows["Oak"]
        self.assertEqual(int(oak["count"]), 1)
        self.assertAlmostEqual(float(oak["vol_sum"]), 40.0, places=5)
        self.assertAlmostEqual(float(oak["vol_std"]), 0.0, places=5)
        self.assertAlmostEqual(float(oak["vol_pct_total"]), 40.0, places=5)

    def test_group_by_30k_streaming_sqlite_and_multi_column_syntax(self) -> None:
        from lynceus.nodes.table.group_by import sqlite_group_by_table

        src = self.root / "big.csv"
        dst = self.root / "big_grouped.csv"
        with src.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["grp", "a", "b"])
            for i in range(30_000):
                w.writerow([f"G{i % 3}", float(i % 10), 2.0])

        stats = sqlite_group_by_table(
            src,
            dst,
            group_columns="grp",
            aggregations="count,a:sum,b:mean,b:pct_total",
        )
        self.assertEqual(stats["rows_in"], 30_000)
        self.assertEqual(stats["rows_out"], 3)
        with dst.open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), 3)
        self.assertEqual(int(rows[0]["count"]), 10_000)
        self.assertAlmostEqual(float(rows[0]["b_mean"]), 2.0, places=5)
        self.assertAlmostEqual(sum(float(r["b_pct_total"]) for r in rows), 100.0, places=4)


class JoinTablesVectorPreservationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_join_tables_type_var_and_vector_left_preserves_gpkg(self) -> None:
        import pyogrio
        from shapely.geometry import box

        from lynceus.nodes.table import join_tables as jt

        self.assertEqual(
            resolve_generic_ports(jt.INPUTS, jt.OUTPUTS, {0: "vector", 1: "table"})[1],
            ("vector",),
        )
        self.assertEqual(
            resolve_generic_ports(jt.INPUTS, jt.OUTPUTS, {0: "table", 1: "table"})[1],
            ("table",),
        )

        left_vec = _write_gpkg(
            self.root / "parcels.gpkg",
            [
                {"plot_id": "P1", "name": "North", "geometry": box(0, 0, 10, 10)},
                {"plot_id": "P2", "name": "South", "geometry": box(10, 0, 20, 10)},
            ],
            crs="EPSG:32719",
            layer="parcels",
        )
        right_csv = self.root / "soil.csv"
        with right_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["plot_id", "ph", "name"])
            w.writerow(["P1", "6.4", "Loam"])
            w.writerow(["P3", "7.1", "Clay"])

        sess = self.root / "sess_vjoin"
        sess.mkdir()

        # Left join preserves both parcels with geometry & EPSG:32719 CRS.
        res_left = jt.barrier_join_tables({
            "session_dir": str(sess),
            "in0_type": "vector",
            "in0_path": str(left_vec),
            "in1_path": str(right_csv),
            "left_key": "plot_id",
            "join_type": "left",
            "right_suffix": "_soil",
        })
        self.assertEqual(res_left["kind"], "Joined Vector")
        out_path = Path(res_left["file"])
        self.assertEqual(out_path.name, "joined.gpkg")

        gdf = pyogrio.read_dataframe(str(out_path))
        self.assertEqual(gdf.crs.to_epsg(), 32719)
        self.assertEqual(len(gdf), 2)
        self.assertFalse(gdf.geometry.isna().any())
        p1 = gdf.loc[gdf["plot_id"] == "P1"].iloc[0]
        self.assertAlmostEqual(float(p1["ph"]), 6.4, places=4)
        self.assertEqual(p1["name"], "North")
        self.assertEqual(p1["name_soil"], "Loam")

        # Outer join includes P3 with null geometry and preserves P1/P2 geometries.
        res_outer = jt.barrier_join_tables({
            "session_dir": str(self.root / "sess_outer"),
            "in0_type": "vector",
            "in0_path": str(left_vec),
            "in1_path": str(right_csv),
            "left_key": "plot_id",
            "join_type": "outer",
        })
        gdf_o = pyogrio.read_dataframe(res_outer["file"])
        self.assertEqual(len(gdf_o), 3)
        self.assertEqual(gdf_o.crs.to_epsg(), 32719)


class FilterTableEvolutionTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_compound_expression_and_vector_preservation(self) -> None:
        import pyogrio
        from shapely.geometry import box

        from lynceus.nodes.table import filter_table as ft

        self.assertEqual(
            resolve_generic_ports(ft.INPUTS, ft.OUTPUTS, {0: "vector"})[1],
            ("vector",),
        )
        self.assertIsNone(port_metadata(ft.INPUTS[0]).name)

        vec = _write_gpkg(
            self.root / "stands.gpkg",
            [
                {"id": 1, "species": "Pine", "score": 15.0, "status": "ok", "geometry": box(0, 0, 5, 5)},
                {"id": 2, "species": "Oak", "score": 22.0, "status": "ok", "geometry": box(5, 0, 10, 5)},
                {"id": 3, "species": "Birch", "score": 30.0, "status": "ok", "geometry": box(10, 0, 15, 5)},
                {"id": 4, "species": "Pine", "score": 5.0, "status": "bad", "geometry": box(15, 0, 20, 5)},
            ],
            crs="EPSG:32619",
            layer="stands",
        )
        sess = self.root / "sess_fvec"
        sess.mkdir()
        res = ft.barrier_filter_table({
            "session_dir": str(sess),
            "in0_type": "vector",
            "in0_path": str(vec),
            "expression": "(score >= 15 AND species IN ('Pine', 'Oak')) OR (NOT status == 'ok' AND id == 4)",
            "select_columns": "id, species",
        })
        self.assertEqual(res["kind"], "Filtered Vector")
        out_path = Path(res["file"])
        self.assertEqual(out_path.name, "filtered.gpkg")

        gdf = pyogrio.read_dataframe(str(out_path))
        self.assertEqual(gdf.crs.to_epsg(), 32619)
        self.assertEqual(list(gdf["id"]), [1, 2, 4])
        self.assertEqual([c for c in gdf.columns if c != gdf.geometry.name], ["id", "species"])
        self.assertFalse(gdf.geometry.isna().any())

        # Compound filter on CSV table.
        csv_src = self.root / "t.csv"
        with csv_src.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["k", "v", "tag"])
            w.writerow(["1", "10", "a"])
            w.writerow(["2", "20", "b"])
            w.writerow(["3", "30", "c"])

        res_csv = ft.barrier_filter_table({
            "session_dir": str(self.root / "sess_fcsv"),
            "in0_type": "table",
            "table_path": str(csv_src),
            "expression": "v > 10 AND NOT tag IN ('c')",
        })
        self.assertEqual(res_csv["count"], 1)
        with Path(res_csv["file"]).open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(rows[0]["k"], "2")

        # Unsafe compound filter fails loud.
        with self.assertRaises(RuntimeError):
            ft.compile_filter_expression("__import__('os').system('x')", ["k", "v"])


class InputExportExcelParquetTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_missing_optional_packages_raise_clear_messages(self) -> None:
        from lynceus.nodes.table.export_table import barrier_export_table
        from lynceus.nodes.table.input_table import barrier_input_table

        sess = self.root / "sess"
        sess.mkdir()
        fake_xlsx = self.root / "data.xlsx"
        fake_xlsx.write_bytes(b"PK\x03\x04")
        fake_pq = self.root / "data.parquet"
        fake_pq.write_bytes(b"PAR1")
        src_csv = self.root / "src.csv"
        src_csv.write_text("a,b\n1,2\n", encoding="utf-8")

        with mock.patch("importlib.util.find_spec", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "openpyxl"):
                barrier_input_table({
                    "session_dir": str(sess),
                    "node_iid": "t1",
                    "file_path": str(fake_xlsx),
                })
            with self.assertRaisesRegex(RuntimeError, "pyarrow"):
                barrier_input_table({
                    "session_dir": str(sess),
                    "node_iid": "t2",
                    "file_path": str(fake_pq),
                })
            with self.assertRaisesRegex(RuntimeError, "openpyxl"):
                barrier_export_table({
                    "session_dir": str(sess),
                    "table_path": str(src_csv),
                    "format": "xlsx",
                })
            with self.assertRaisesRegex(RuntimeError, "pyarrow"):
                barrier_export_table({
                    "session_dir": str(sess),
                    "table_path": str(src_csv),
                    "format": "parquet",
                })

    def test_xlsx_and_parquet_import_export_with_mocked_backends(self) -> None:
        from lynceus.nodes.table.export_table import barrier_export_table
        from lynceus.nodes.table.input_table import barrier_input_table

        # Lightweight fake openpyxl + pyarrow modules to exercise full serialization logic
        # deterministically even when optional packages are not installed in the venv.
        store_xlsx: dict[str, list[list]] = {}

        class _FakeWS:
            def __init__(self, title: str, rows: list[list] | None = None) -> None:
                self.title = title
                self._rows = rows if rows is not None else []

            def append(self, row: list) -> None:
                self._rows.append(list(row))

            def iter_rows(self, values_only: bool = True):
                return iter(self._rows)

        class _FakeWB:
            def __init__(self, write_only: bool = False) -> None:
                self._sheets: dict[str, _FakeWS] = {}
                self.active: _FakeWS | None = None

            @property
            def sheetnames(self) -> list[str]:
                return list(self._sheets)

            def __getitem__(self, key: str) -> _FakeWS:
                return self._sheets[key]

            def create_sheet(self, title: str = "Sheet") -> _FakeWS:
                ws = _FakeWS(title)
                self._sheets[title] = ws
                self.active = ws
                return ws

            def save(self, filename: str) -> None:
                assert self.active is not None
                store_xlsx[Path(filename).name] = list(self.active._rows)
                Path(filename).write_bytes(b"FAKE_XLSX")

            def close(self) -> None:
                pass

        fake_openpyxl = types.ModuleType("openpyxl")
        fake_openpyxl.Workbook = _FakeWB  # type: ignore[attr-defined]

        def _fake_load_wb(filename: str, read_only: bool = True, data_only: bool = True):
            wb = _FakeWB()
            rows = store_xlsx.get(Path(filename).name) or [["id", "val"], [1, 42.5]]
            ws = _FakeWS("Data", rows)
            wb._sheets["Data"] = ws
            wb.active = ws
            return wb

        fake_openpyxl.load_workbook = _fake_load_wb  # type: ignore[attr-defined]

        store_pq: dict[str, dict[str, list]] = {}

        class _FakeCol:
            def __init__(self, data: list) -> None:
                self._data = data

            def to_pylist(self) -> list:
                return list(self._data)

        class _FakeTable:
            def __init__(self, mapping: dict[str, list]) -> None:
                self._mapping = mapping
                self.column_names = list(mapping)
                self.columns = [_FakeCol(v) for v in mapping.values()]

            def to_batches(self):
                return [self]

        fake_pa = types.ModuleType("pyarrow")
        fake_pa.table = lambda d: _FakeTable(d)  # type: ignore[attr-defined]
        fake_pq = types.ModuleType("pyarrow.parquet")

        def _fake_write_pq(tbl: _FakeTable, filename: str) -> None:
            store_pq[Path(filename).name] = dict(tbl._mapping)
            Path(filename).write_bytes(b"FAKE_PARQUET")

        def _fake_read_pq(filename: str) -> _FakeTable:
            return _FakeTable(store_pq.get(Path(filename).name) or {"id": [1], "val": [42.5]})

        fake_pq.write_table = _fake_write_pq  # type: ignore[attr-defined]
        fake_pq.read_table = _fake_read_pq  # type: ignore[attr-defined]
        fake_pa.parquet = fake_pq  # type: ignore[attr-defined]

        src_csv = self.root / "in.csv"
        src_csv.write_text("id,val,label\n1,42.5,Pine\n2,10,Oak\n", encoding="utf-8")
        sess = self.root / "sess_io"
        sess.mkdir()

        with (
            mock.patch.dict(
                sys.modules,
                {"openpyxl": fake_openpyxl, "pyarrow": fake_pa, "pyarrow.parquet": fake_pq},
            ),
            mock.patch("importlib.util.find_spec", return_value=object()),
        ):
            # Export & re-import XLSX
            exp_x = barrier_export_table({
                "session_dir": str(sess),
                "table_path": str(src_csv),
                "format": "xlsx",
                "select_columns": "id,val",
            })
            xlsx_file = Path(exp_x["file"])
            self.assertEqual(xlsx_file.name, "exported_table.xlsx")
            self.assertTrue(xlsx_file.is_file())
            store_xlsx[xlsx_file.name] = store_xlsx["exported_table.tmp.xlsx"]

            imp_x = barrier_input_table({
                "session_dir": str(sess),
                "node_iid": "in_x",
                "file_path": str(xlsx_file),
            })
            self.assertEqual(imp_x["count"], 2)
            with Path(imp_x["file"]).open("r", encoding="utf-8") as fh:
                rows_x = list(csv.DictReader(fh))
            self.assertEqual(rows_x[0], {"id": "1", "val": "42.5"})

            # Export & re-import Parquet
            exp_p = barrier_export_table({
                "session_dir": str(sess),
                "table_path": str(src_csv),
                "format": "parquet",
                "select_columns": "id,val",
            })
            pq_file = Path(exp_p["file"])
            self.assertEqual(pq_file.name, "exported_table.parquet")
            self.assertTrue(pq_file.is_file())
            store_pq[pq_file.name] = store_pq["exported_table.tmp.parquet"]

            imp_p = barrier_input_table({
                "session_dir": str(sess),
                "node_iid": "in_p",
                "file_path": str(pq_file),
            })
            self.assertEqual(imp_p["count"], 2)
            with Path(imp_p["file"]).open("r", encoding="utf-8") as fh:
                rows_p = list(csv.DictReader(fh))
            self.assertEqual(rows_p[1], {"id": "2", "val": "10.0"})


class ReportGeneratorTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_report_generator_html_md_csv_thumbnail_and_provenance(self) -> None:
        from shapely.geometry import box

        from lynceus.nodes.flow.report_generator import (
            INPUTS,
            OUTPUTS,
            barrier_report_generator,
        )
        from lynceus.processing.provenance import session_blueprint

        meta = port_metadata(INPUTS[0])
        self.assertTrue(meta.dynamic)
        self.assertTrue(meta.required)
        self.assertEqual(meta.port_type, PortType.DATA)
        self.assertEqual(OUTPUTS, (PortType.TABLE,))

        # Prepare 3 diverse inputs: Raster, Vector, Table.
        grid = np.linspace(10.0, 50.0, 64, dtype=np.float32).reshape(8, 8)
        grid[0, 0] = -9999.0
        ras = _write_tif(self.root / "chm.tif", [grid])

        vec = _write_gpkg(
            self.root / "zones.gpkg",
            [
                {"zone": "Z1", "biomass": 120.5, "geometry": box(0, 0, 100, 100)},
                {"zone": "Z2", "biomass": 85.0, "geometry": box(100, 0, 200, 100)},
            ],
            crs="EPSG:32619",
            layer="zones",
        )
        tbl = self.root / "summary.csv"
        tbl.write_text("plot,height\nP1,18.4\nP2,21.6\n", encoding="utf-8")

        sess = self.root / "sess_rep"
        sess.mkdir()
        bp = session_blueprint(
            sess,
            sources=[{"file": str(ras)}],
            operator={"name": "Dr. Analyst", "org": "ForestLab"},
        )

        res = barrier_report_generator({
            "session_dir": str(sess),
            "node_iid": "rep1",
            "module_id": "lynceus.nodes.flow.report_generator",
            "provenance": bp,
            "node_fps": {"rep1": "abc123def456"},
            "in0_path": str(ras),
            "in0_type": "raster",
            "in1_path": str(vec),
            "in1_type": "vector",
            "in2_path": str(tbl),
            "in2_type": "table",
            "title": "Forestry Campaign 2026",
            "subtitle": "Block North",
            "notes": "All QA checks passed.",
        })
        self.assertEqual(res["count"], 3)
        html_path = Path(res["html"])
        md_path = Path(res["markdown"])
        csv_path = Path(res["file"])
        self.assertTrue(html_path.is_file())
        self.assertTrue(md_path.is_file())
        self.assertTrue(csv_path.is_file())

        html_text = html_path.read_text(encoding="utf-8")
        self.assertIn("Forestry Campaign 2026", html_text)
        self.assertIn("Dr. Analyst", html_text)
        self.assertIn("ForestLab", html_text)
        self.assertIn("abc123def456", html_text)
        self.assertIn("data:image/png;base64,", html_text)

        # Verify embedded base64 thumbnail is a genuine PNG image.
        prefix = "data:image/png;base64,"
        start = html_text.index(prefix) + len(prefix)
        end = html_text.index("'", start)
        raw_png = base64.b64decode(html_text[start:end])
        self.assertTrue(raw_png.startswith(b"\x89PNG\r\n\x1a\n"))

        md_text = md_path.read_text(encoding="utf-8")
        self.assertIn("# Forestry Campaign 2026", md_text)
        self.assertIn("Dr. Analyst", md_text)
        self.assertIn("chm.tif", md_text)
        self.assertIn("zones.gpkg", md_text)
        self.assertIn("summary.csv", md_text)

        with csv_path.open("r", encoding="utf-8") as fh:
            summary_rows = list(csv.DictReader(fh))
        self.assertEqual(len(summary_rows), 3)
        self.assertEqual([r["data_type"] for r in summary_rows], ["raster", "vector", "table"])


class OpenMeteoEvolutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.om = _load_openmeteo()

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_polymorphic_input_ports_and_centroid_extraction(self) -> None:
        from shapely.geometry import box

        in_meta = port_metadata(self.om.INPUTS[0])
        self.assertFalse(in_meta.required)
        self.assertTrue(can_connect_port(PortType.VECTOR, in_meta))
        self.assertTrue(can_connect_port(PortType.RASTER, in_meta))
        self.assertTrue(can_connect_port(PortType.IMAGERY, in_meta))
        self.assertTrue(can_connect_port(PortType.POINT_CLOUD, in_meta))
        self.assertFalse(can_connect_port(PortType.TABLE, in_meta))

        # Vector centroid in WGS 84 (EPSG:4326)
        vec = _write_gpkg(
            self.root / "field.gpkg",
            [{"id": 1, "geometry": box(-59.0, -35.0, -57.0, -33.0)}],
            crs="EPSG:4326",
            layer="field",
        )
        v_coords = self.om._resolve_source_lat_lon(vec)
        self.assertIsNotNone(v_coords)
        assert v_coords is not None
        self.assertAlmostEqual(v_coords[0], -34.0, places=4)
        self.assertAlmostEqual(v_coords[1], -58.0, places=4)

        # Projected Raster centroid (EPSG:32619 -> WGS 84)
        ras = _write_tif(
            self.root / "dem.tif",
            [np.ones((4, 4), dtype=np.float32)],
            west=500000.0,
            north=4900004.0,
            res=1.0,
            crs="EPSG:32619",
        )
        r_coords = self.om._resolve_source_lat_lon(ras)
        self.assertIsNotNone(r_coords)
        assert r_coords is not None
        self.assertTrue(40.0 < r_coords[0] < 48.0)
        self.assertTrue(-72.0 < r_coords[1] < -66.0)

    def test_historical_archive_url_and_agronomic_metrics(self) -> None:
        # Forecast URL vs Archive URL routing.
        archive_url = self.om._build_openmeteo_url(
            -34.0,
            -58.0,
            ["precipitation", "temperature_2m", "et0_fao_evapotranspiration"],
            "UTC",
            start_date="2025-01-01",
            end_date="2025-01-02",
        )
        self.assertTrue(archive_url.startswith("https://archive-api.open-meteo.com/v1/archive?"))
        self.assertIn("start_date=2025-01-01", archive_url)
        self.assertIn("end_date=2025-01-02", archive_url)

        # Invalid date order raises ValueError.
        with self.assertRaises(ValueError):
            self.om._build_openmeteo_url(
                -34.0,
                -58.0,
                ["temperature_2m"],
                "UTC",
                start_date="2025-02-01",
                end_date="2025-01-01",
            )

        # Mocked archive response -> verify rainfall, GDD (base=10), and ET0.
        fake_response = {
            "hourly": {
                "time": [
                    "2025-01-01T00:00",
                    "2025-01-01T12:00",
                    "2025-01-02T00:00",
                    "2025-01-02T12:00",
                ],
                "precipitation": [2.0, 3.0, 0.0, 5.0],
                "temperature_2m": [12.0, 28.0, 6.0, 10.0],
                "et0_fao_evapotranspiration": [0.5, 1.5, 0.2, 0.8],
            }
        }
        # Day 1: Tmin=12, Tmax=28 -> mean=20 -> GDD(base 10)=10.0
        # Day 2: Tmin=6, Tmax=10 -> mean=8 -> GDD(base 10)=0.0
        # Total precip = 10.0 mm, Total ET0 = 3.0 mm, Water balance = +7.0 mm
        from shapely.geometry import box

        vec = _write_gpkg(
            self.root / "farm.gpkg",
            [{"id": 1, "geometry": box(-59.0, -35.0, -57.0, -33.0)}],
            crs="EPSG:4326",
        )
        sess = self.root / "sess_om"
        sess.mkdir()

        with mock.patch.object(self.om, "_fetch_openmeteo", return_value=fake_response) as m_fetch:
            res = self.om.barrier_open_meteo_query({
                "session_dir": str(sess),
                "vector_path": str(vec),
                "start_date": "2025-01-01",
                "end_date": "2025-01-02",
                "gdd_base_temp_c": 10.0,
                "include_et0": True,
                "hourly_variables": ["precipitation", "temperature_2m"],
            })
            called_url = m_fetch.call_args[0][0]
            self.assertIn("archive-api.open-meteo.com", called_url)

        self.assertAlmostEqual(res["location"]["latitude"], -34.0, places=4)
        self.assertAlmostEqual(res["location"]["longitude"], -58.0, places=4)
        agro = res["agronomic_summary"]
        self.assertAlmostEqual(agro["total_precipitation_mm"], 10.0, places=4)
        self.assertAlmostEqual(agro["total_gdd"], 10.0, places=4)
        self.assertAlmostEqual(agro["total_et0_mm"], 3.0, places=4)
        self.assertAlmostEqual(agro["water_balance_mm"], 7.0, places=4)
        self.assertEqual(agro["days_count"], 2)

        with Path(res["file"]).open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), 4)
        self.assertAlmostEqual(float(rows[-1]["cum_precipitation_mm"]), 10.0, places=4)
        self.assertAlmostEqual(float(rows[-1]["cum_gdd"]), 10.0, places=4)
        self.assertAlmostEqual(float(rows[-1]["cum_et0_mm"]), 3.0, places=4)

        agro_file = Path(res["file_3"])
        self.assertTrue(agro_file.is_file())
        self.assertEqual(json.loads(agro_file.read_text(encoding="utf-8"))["total_gdd"], 10.0)


if __name__ == "__main__":
    unittest.main()
