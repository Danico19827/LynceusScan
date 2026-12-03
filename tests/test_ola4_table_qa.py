"""Tests for Ola 4 QA Validator Gate and polymorphic Table ETL nodes."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyogrio
import shapely

from lynceus.nodes.flow.qa_validator_gate import barrier_qa_validator_gate
from lynceus.nodes.table.deduplicate_sort import barrier_deduplicate_sort
from lynceus.nodes.table.schema_mapper import barrier_schema_mapper
from lynceus.nodes.table.text_cleaner import barrier_text_cleaner


def _ctx(session: Path, iid: str, **kw) -> dict:
    d = {"session_dir": str(session), "node_iid": iid, "tile_scope": iid}
    d.update(kw)
    return d


class TestOla4TableAndQA(unittest.TestCase):
    def test_schema_mapper_vector_preserves_geometry(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gdf = gpd.GeoDataFrame(
                {"old_id": ["1", "2"], "extra": ["x", "y"], "note": ["", "ok"]},
                geometry=[shapely.Point(0, 0), shapely.Point(1, 1)],
                crs="EPSG:32719",
            )
            vec_in = root / "in.gpkg"
            pyogrio.write_dataframe(gdf, str(vec_in), driver="GPKG", layer="in")

            res = barrier_schema_mapper(
                _ctx(
                    root,
                    "sm1",
                    in0_path=str(vec_in),
                    in0_type="vector",
                    rename_map="old_id:plot_id",
                    cast_map="plot_id:int",
                    default_values="note=missing",
                    drop_columns="extra",
                    keep_columns="plot_id, note",
                )
            )
            out = pyogrio.read_dataframe(res["file"])
            self.assertEqual(list(out.columns), ["plot_id", "note", "geometry"])
            self.assertEqual(list(out["note"]), ["missing", "ok"])
            self.assertEqual(out.crs.to_epsg(), 32719)

    def test_dedup_sort_top_n_table(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            df = pd.DataFrame({
                "plot": ["A", "A", "A", "B", "B"],
                "tree_id": [1, 2, 2, 3, 4],
                "height": [12.0, 20.0, 15.0, 18.0, 10.0],
            })
            csv_in = root / "trees.csv"
            df.to_csv(csv_in, index=False)

            res = barrier_deduplicate_sort(
                _ctx(
                    root,
                    "ds1",
                    in0_path=str(csv_in),
                    in0_type="table",
                    sort_by="height:desc",
                    dedup_columns="tree_id",
                    keep="first",
                    top_n=1,
                    group_by="plot",
                )
            )
            out = pd.read_csv(res["file"])
            self.assertEqual(len(out), 2)
            self.assertEqual(set(out["plot"]), {"A", "B"})
            self.assertEqual(float(out.loc[out["plot"] == "A", "height"].iloc[0]), 20.0)

    def test_text_cleaner_normalize_regex_split_pad(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            df = pd.DataFrame({"code": ["  á-7  ", " b-42 "]})
            csv_in = root / "codes.csv"
            df.to_csv(csv_in, index=False)

            res = barrier_text_cleaner(
                _ctx(
                    root,
                    "tc1",
                    in0_path=str(csv_in),
                    in0_type="table",
                    columns="code",
                    trim=True,
                    case_mode="upper",
                    strip_accents=True,
                    regex_pattern=r"([A-Z]+-\d+)",
                    regex_mode="extract",
                    split_delimiter="-",
                )
            )
            out = pd.read_csv(res["file"])
            self.assertEqual(list(out["code"]), ["A-7", "B-42"])
            self.assertEqual(list(out["code_1"]), ["A", "B"])
            self.assertEqual(list(out["code_2"].astype(str)), ["7", "42"])

    def test_qa_validator_gate_abort_and_pass(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gdf = gpd.GeoDataFrame(
                {"plot_id": [1, 2], "score": [10.0, 150.0]},
                geometry=[shapely.Point(0, 0), shapely.Point(1, 1)],
                crs="EPSG:32719",
            )
            vec_in = root / "qa.gpkg"
            pyogrio.write_dataframe(gdf, str(vec_in), driver="GPKG", layer="qa")

            with self.assertRaises(RuntimeError):
                barrier_qa_validator_gate(
                    _ctx(
                        root,
                        "qa_fail",
                        in0_path=str(vec_in),
                        in0_type="vector",
                        fail_mode="abort",
                        numeric_range="score:0:100",
                    )
                )

            ok_res = barrier_qa_validator_gate(
                _ctx(
                    root,
                    "qa_pass",
                    in0_path=str(vec_in),
                    in0_type="vector",
                    fail_mode="abort",
                    expected_crs="EPSG:32719",
                    required_columns="plot_id, score",
                    non_null_columns="plot_id",
                    numeric_range="score:0:200",
                )
            )
            self.assertTrue(Path(ok_res["file"]).is_file())
            self.assertTrue(Path(ok_res["qa_report"]).is_file())
