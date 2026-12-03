"""Tests for Ola 4 I/O, Vector QA/Topology, CAD DXF, and OGC/OSM nodes."""

from __future__ import annotations

import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import geopandas as gpd
import numpy as np
import pyogrio
import rasterio
import shapely
from affine import Affine

from lynceus.nodes.raster.ops.export_raster import barrier_export_raster
from lynceus.nodes.vector.export_vector import barrier_export_vector
from lynceus.nodes.vector.fetch_ogc_features import barrier_fetch_ogc_features
from lynceus.nodes.vector.fetch_osm import barrier_fetch_osm
from lynceus.nodes.vector.geometry_converter import barrier_geometry_converter
from lynceus.nodes.vector.input_dxf import barrier_input_dxf
from lynceus.nodes.vector.input_vector import barrier_input_vector
from lynceus.nodes.vector.multipart_singlepart import barrier_multipart_singlepart
from lynceus.nodes.vector.simplify_smooth import barrier_simplify_smooth
from lynceus.nodes.vector.topology_checker import barrier_topology_checker
from lynceus.nodes.vector.validate_repair import barrier_validate_repair
from lynceus.plugins.registry import manager


def _make_ctx(session_dir: Path, iid: str = "n1", **extra) -> dict:
    ctx = {"session_dir": str(session_dir), "node_iid": iid, "tile_scope": iid}
    ctx.update(extra)
    return ctx


class TestOla4IOAndVector(unittest.TestCase):
    def test_discovery_includes_all_ola4_nodes(self) -> None:
        manager.discover()
        ids = {info.node_id for info in manager.list_nodes()}
        expected = {
            "lynceus.nodes.raster.ops.export_raster",
            "lynceus.nodes.vector.input_dxf",
            "lynceus.nodes.vector.fetch_osm",
            "lynceus.nodes.vector.fetch_ogc_features",
            "lynceus.nodes.raster.ops.fetch_ogc_wcs",
            "lynceus.nodes.vector.validate_repair",
            "lynceus.nodes.vector.topology_checker",
            "lynceus.nodes.vector.multipart_singlepart",
            "lynceus.nodes.vector.geometry_converter",
            "lynceus.nodes.vector.simplify_smooth",
            "lynceus.nodes.flow.qa_validator_gate",
            "lynceus.nodes.table.schema_mapper",
            "lynceus.nodes.table.deduplicate_sort",
            "lynceus.nodes.table.text_cleaner",
            "lynceus.nodes.raster.ops.sample_raster_points",
            "lynceus.nodes.raster.ops.zonal_histogram",
            "lynceus.nodes.raster.ops.focal_filter",
            "lynceus.nodes.raster.ops.band_stack_split",
            "lynceus.nodes.raster.ops.gap_fill_raster",
            "lynceus.nodes.raster.ops.multiscale_tpi",
            "lynceus.nodes.lidar.clean.transform_point_cloud",
            "lynceus.nodes.lidar.clean.voxel_downsample",
        }
        missing = expected - ids
        self.assertEqual(missing, set(), f"Missing discovered nodes: {missing}")

    def test_export_raster_cog_gtiff_asc_png(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_tif = root / "dem.tif"
            arr = np.arange(64 * 64, dtype=np.float32).reshape(1, 64, 64)
            tr = Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 4000000.0)
            with rasterio.open(
                src_tif, "w", driver="GTiff", height=64, width=64, count=1,
                dtype="float32", crs="EPSG:32719", transform=tr, nodata=-9999.0,
            ) as ds:
                ds.write(arr)

            for fmt in ("cog", "gtiff", "asc", "png", "jpeg"):
                res = barrier_export_raster(
                    _make_ctx(root, f"exp_{fmt}", in0_path=str(src_tif), format=fmt, output_name=f"out_{fmt}")
                )
                out_p = Path(res["file"])
                self.assertTrue(out_p.is_file(), f"Missing exported raster for {fmt}")
                if fmt in ("cog", "gtiff"):
                    with rasterio.open(out_p) as ds:
                        self.assertEqual(ds.width, 64)
                        self.assertEqual(ds.crs.to_epsg(), 32719)

    def test_vector_export_and_input_kml_kmz_gpx_gdb(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pts = gpd.GeoDataFrame(
                {"name": ["A", "B"]},
                geometry=[shapely.Point(-70.6, -33.4), shapely.Point(-70.5, -33.5)],
                crs="EPSG:4326",
            )
            gpkg_in = root / "pts.gpkg"
            pyogrio.write_dataframe(pts, str(gpkg_in), driver="GPKG", layer="pts")

            for fmt in ("kml", "kmz", "gpx", "gdb"):
                exp = barrier_export_vector(
                    _make_ctx(root, f"vexp_{fmt}", in0_path=str(gpkg_in), format=fmt, output_name=f"v_{fmt}", layer_name="pts")
                )
                exp_p = Path(exp["file"])
                self.assertTrue(exp_p.exists(), f"Missing exported vector for {fmt}")
                if fmt in ("kml", "kmz", "gdb"):
                    reimp = barrier_input_vector(
                        _make_ctx(root, f"vin_{fmt}", file_path=str(exp_p), layer_name="pts" if fmt == "gdb" else "")
                    )
                    gdf_back = pyogrio.read_dataframe(reimp["file"])
                    self.assertEqual(len(gdf_back), 2)

            # Test GPX line export + auto non-empty layer reimport (routes/tracks)
            line_gdf = gpd.GeoDataFrame(
                {"name": ["Track1"]},
                geometry=[shapely.LineString([(-70.6, -33.4), (-70.5, -33.5)])],
                crs="EPSG:4326",
            )
            gpkg_line = root / "line.gpkg"
            pyogrio.write_dataframe(line_gdf, str(gpkg_line), driver="GPKG", layer="line")
            exp_gpx = barrier_export_vector(
                _make_ctx(root, "vexp_gpx_line", in0_path=str(gpkg_line), format="gpx", output_name="track")
            )
            reimp_gpx = barrier_input_vector(
                _make_ctx(root, "vin_gpx_line", file_path=exp_gpx["file"], layer_name="")
            )
            self.assertEqual(len(pyogrio.read_dataframe(reimp_gpx["file"])), 1)

    def test_input_dxf_fallback_or_ezdxf(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            poly_gdf = gpd.GeoDataFrame(
                {"Layer": ["PARCELS"]},
                geometry=[shapely.LineString([(0, 0, 10), (10, 0, 10), (10, 10, 10)])],
                crs=None,
            )
            dxf_path = root / "sample.dxf"
            pyogrio.write_dataframe(poly_gdf, str(dxf_path), driver="DXF")
            res = barrier_input_dxf(_make_ctx(root, "dxf1", file_path=str(dxf_path), assign_crs="EPSG:32719"))
            self.assertTrue(Path(res["file"]).is_file())
            self.assertTrue(Path(res["annotations_file"]).is_file())
            back = pyogrio.read_dataframe(res["file"])
            self.assertEqual(len(back), 1)
            self.assertEqual(back.crs.to_epsg(), 32719)

    def test_fetch_osm_and_ogc_mocked(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            overpass_payload = json.dumps({
                "elements": [
                    {
                        "type": "way",
                        "id": 101,
                        "tags": {"building": "yes", "name": "Barn"},
                        "geometry": [
                            {"lon": -70.0, "lat": -33.0},
                            {"lon": -69.99, "lat": -33.0},
                            {"lon": -69.99, "lat": -32.99},
                            {"lon": -70.0, "lat": -32.99},
                            {"lon": -70.0, "lat": -33.0},
                        ],
                    }
                ]
            }).encode("utf-8")

            class _Resp(io.BytesIO):
                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

            with mock.patch("urllib.request.urlopen", return_value=_Resp(overpass_payload)):
                res = barrier_fetch_osm(
                    _make_ctx(root, "osm1", bbox_wgs84="-70.1,-33.1,-69.9,-32.9", preset="buildings")
                )
                self.assertEqual(res["count"], 1)

            ogc_payload = json.dumps({
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "id": 1,
                        "properties": {"parcel_id": "P-1"},
                        "geometry": {"type": "Point", "coordinates": [-70.0, -33.0]},
                    }
                ],
                "links": [],
            }).encode("utf-8")

            with mock.patch("urllib.request.urlopen", return_value=_Resp(ogc_payload)):
                res2 = barrier_fetch_ogc_features(
                    _make_ctx(root, "ogc1", service_url="https://example.org/collections/parcels/items", protocol="ogc_api")
                )
                self.assertEqual(res2["count"], 1)

    def test_validate_repair_and_topology_checker(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Bowtie invalid polygon + two overlapping squares + gap
            bowtie = shapely.Polygon([(0, 0), (4, 4), (4, 0), (0, 4), (0, 0)])
            p1 = shapely.box(0, 0, 10, 10)
            p2 = shapely.box(8, 0, 18, 10)  # overlap 2x10 = 20
            gdf_bad = gpd.GeoDataFrame({"id": [1, 2, 3]}, geometry=[bowtie, p1, p2], crs="EPSG:32719")
            bad_path = root / "bad.gpkg"
            pyogrio.write_dataframe(gdf_bad, str(bad_path), driver="GPKG", layer="bad")

            rep = barrier_validate_repair(_make_ctx(root, "val1", in0_path=str(bad_path), mode="repair"))
            repaired_gdf = pyogrio.read_dataframe(rep["file"])
            self.assertTrue(bool(repaired_gdf.geometry.is_valid.all()))

            topo = barrier_topology_checker(_make_ctx(root, "topo1", in0_path=str(bad_path), check_mode="overlaps", min_area_m2=1.0))
            issues_gdf = pyogrio.read_dataframe(topo["file"])
            self.assertGreaterEqual(len(issues_gdf), 1)
            self.assertIn("overlap", set(issues_gdf["issue_type"]))

    def test_multipart_converter_and_simplify_smooth(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mp = shapely.MultiPolygon([shapely.box(0, 0, 2, 2), shapely.box(5, 0, 7, 2)])
            gdf = gpd.GeoDataFrame({"grp": ["A"]}, geometry=[mp], crs="EPSG:32719")
            p_in = root / "mp.gpkg"
            pyogrio.write_dataframe(gdf, str(p_in), driver="GPKG", layer="mp")

            exp = barrier_multipart_singlepart(_make_ctx(root, "ms1", in0_path=str(p_in), mode="explode"))
            exp_gdf = pyogrio.read_dataframe(exp["file"])
            self.assertEqual(len(exp_gdf), 2)

            col = barrier_multipart_singlepart(_make_ctx(root, "ms2", in0_path=exp["file"], mode="collect", group_by="grp"))
            self.assertEqual(len(pyogrio.read_dataframe(col["file"])), 1)

            conv = barrier_geometry_converter(_make_ctx(root, "gc1", in0_path=exp["file"], operation="point_on_surface"))
            conv_gdf = pyogrio.read_dataframe(conv["file"])
            self.assertTrue((conv_gdf.geometry.geom_type == "Point").all())

            sm = barrier_simplify_smooth(_make_ctx(root, "ss1", in0_path=exp["file"], operation="smooth_chaikin", smooth_iterations=1))
            sm_gdf = pyogrio.read_dataframe(sm["file"])
            self.assertEqual(len(sm_gdf), 2)
            with (Path(root) / "val_check.csv").open("w", newline="", encoding="utf-8") as fh:
                csv.writer(fh).writerow(["ok"])
