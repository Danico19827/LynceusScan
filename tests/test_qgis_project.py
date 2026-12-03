# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Tests for the session-level QGIS project export (no PyQGIS required).

The project is plain XML inside a ``.qgz`` ZIP: these tests read it back
with the standard library and verify paths, groups, visibility, embedded
renderers, CRS fallback, view extent and the companion manifest.
"""

import json
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

from lynceus.processing.products import OutputProduct
from lynceus.processing.qgis_project import (
    MANIFEST_NAME,
    PROJECT_NAME,
    build_qgis_project,
    build_session_project,
)

_RASTER_QML = """<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.34.0">
  <pipe>
    <rasterrenderer type="singlebandpseudocolor" band="1"
                    classificationMin="0" classificationMax="10"
                    opacity="1" alphaBand="-1">
      <rastershader>
        <colorrampshader colorRampType="INTERPOLATED" classificationMode="1"
                         clip="0" minimumValue="0" maximumValue="10">
          <colorramp type="gradient" name="Test">
            <prop value="Test" type="QString"/>
            <item value="0;0,0,0,255" color="#000000" label="0"/>
            <item value="10;255,255,255,255" color="#ffffff" label="10"/>
          </colorramp>
        </colorrampshader>
      </rastershader>
    </rasterrenderer>
  </pipe>
</qgis>
"""


def _write_raster(
    path: Path,
    *,
    crs: str | None = "EPSG:32633",
    origin: tuple[float, float] = (500000.0, 5000100.0),
    size: int = 4,
    value: float = 1.0,
) -> Path:
    import numpy as np
    import rasterio
    from affine import Affine

    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        str(path),
        "w",
        driver="GTiff",
        width=size,
        height=size,
        count=1,
        dtype="float32",
        crs=crs,
        transform=Affine(1.0, 0.0, origin[0], 0.0, -1.0, origin[1]),
        nodata=-9999.0,
    ) as dataset:
        dataset.write(np.full((1, size, size), value, dtype="float32"))
    return path


def _product(
    path: Path | None,
    viewer: str,
    *,
    iid: str = "n1",
    node_name: str = "Generate DTM",
    name: str | None = None,
    payload_key: str = "file",
    segment: str | None = None,
    segment_index: int | None = None,
) -> OutputProduct:
    return OutputProduct(
        iid=iid,
        node_name=node_name,
        name=name or (path.name if path is not None else "product"),
        viewer=viewer,
        path=str(path) if path is not None else None,
        payload_key=payload_key,
        segment=segment,
        segment_index=segment_index,
    )


def _write_state(
    session: Path,
    outputs: dict,
    modules: dict | None = None,
) -> None:
    session.mkdir(parents=True, exist_ok=True)
    (session / "session_state.json").write_text(
        json.dumps(
            {
                "node_outputs": outputs,
                "node_modules": modules or {},
            }
        ),
        encoding="utf-8",
    )


def _write_meta(session: Path, meta: dict) -> None:
    session.mkdir(parents=True, exist_ok=True)
    (session / "session_meta.json").write_text(
        json.dumps(meta), encoding="utf-8"
    )


def _project_xml(project: Path) -> str:
    with zipfile.ZipFile(project) as archive:
        return archive.read("lynceus.qgs").decode("utf-8")


def _manifest(root: Path) -> dict:
    return json.loads((root / MANIFEST_NAME).read_text(encoding="utf-8"))


class ProjectBuilderTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "20260101_000000"
        self.root.mkdir(parents=True)
        (self.root / "artifacts").mkdir()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_builds_relative_layers_groups_and_renderer(self) -> None:
        tif = _write_raster(self.root / "artifacts" / "dtm_mosaic.tif")
        (tif.with_suffix(".qml")).write_text(_RASTER_QML, encoding="utf-8")
        result = build_session_project(
            self.root, products=[_product(tif, "raster")]
        )
        assert result is not None
        self.assertTrue(result.project.is_file())
        self.assertTrue(result.manifest.is_file())
        xml = _project_xml(result.project)
        tree = ET.fromstring(xml)

        sources = [node.text for node in tree.iter("datasource") if node.text]
        self.assertEqual(sources, ["./artifacts/dtm_mosaic.tif"])
        self.assertNotIn(str(self.root).replace("\\", "/"), xml)
        groups = [node.get("name") for node in tree.iter("layer-tree-group")]
        self.assertIn("Products", groups)
        layers = list(tree.iter("layer-tree-layer"))
        self.assertEqual(len(layers), 1)
        self.assertEqual(layers[0].get("checked"), "Qt::Checked")
        self.assertIn("singlebandpseudocolor", xml)
        self.assertIn("brightnesscontrast", xml)

        manifest = _manifest(self.root)
        self.assertEqual(manifest["project"], PROJECT_NAME)
        self.assertEqual(manifest["layers"][0]["path"], "artifacts/dtm_mosaic.tif")
        self.assertTrue(manifest["layers"][0]["style_embedded"])
        self.assertTrue(manifest["layers"][0]["visible"])
        self.assertEqual(manifest["counts"]["layers"], 1)


    def test_manifest_records_crs_extent_and_counts(self) -> None:
        _write_meta(self.root, {"crs": "EPSG:32633"})
        tif = _write_raster(self.root / "artifacts" / "dtm.tif", size=4)
        result = build_session_project(
            self.root, products=[_product(tif, "raster")]
        )
        assert result is not None
        manifest = _manifest(self.root)
        self.assertEqual(manifest["crs"], "EPSG:32633")
        self.assertEqual(manifest["crs_source"], "session")
        xmin, ymin, xmax, ymax = manifest["extent"]
        self.assertAlmostEqual(xmin, 500000.0)
        self.assertAlmostEqual(ymin, 5000096.0)
        self.assertAlmostEqual(xmax, 500004.0)
        self.assertAlmostEqual(ymax, 5000100.0)
        self.assertEqual(manifest["counts"], {
            "layers": 1, "raster": 1, "vector": 0, "table": 0,
            "point_cloud": 0, "skipped": 0,
        })

    def test_crs_fallback_keeps_project_georeferenced(self) -> None:
        _write_meta(self.root, {"crs": "Unknown"})
        tif = _write_raster(
            self.root / "artifacts" / "dtm.tif", crs=None,
            origin=(500000.0, 5000100.0),
        )
        result = build_session_project(
            self.root, products=[_product(tif, "raster")]
        )
        assert result is not None
        manifest = _manifest(self.root)
        self.assertEqual(manifest["crs"], "EPSG:3857")
        self.assertEqual(manifest["crs_source"], "fallback")
        xml = _project_xml(result.project)
        self.assertIn("<authid>EPSG:3857</authid>", xml)
        self.assertIn("<DefaultViewExtent", xml)
        self.assertIn('version="4.2.1-Belém do Pará"', xml)

    def test_project_follows_the_qgis_4_schema(self) -> None:
        _write_meta(self.root, {"crs": "EPSG:32633"})
        tif = _write_raster(self.root / "artifacts" / "dtm.tif")
        result = build_session_project(
            self.root, products=[_product(tif, "raster")]
        )
        assert result is not None
        xml = _project_xml(result.project)
        tree = ET.fromstring(xml)
        self.assertEqual(tree.get("version"), "4.2.1-Belém do Pará")
        self.assertIsNotNone(tree.get("saveDateTime"))
        self.assertIsNotNone(tree.get("saveUser"))
        self.assertNotIn("<mapcanvas", xml)
        self.assertIsNotNone(tree.find(".//main-annotation-layer"))
        self.assertIsNotNone(tree.find(".//custom-order"))
        layer = tree.find(".//maplayer")
        assert layer is not None
        self.assertIsNotNone(layer.find("noData"))
        self.assertIsNotNone(layer.find("map-layer-style-manager"))
        self.assertIsNotNone(layer.find("pipe/resamplingStage"))
        self.assertIsNotNone(layer.find("pipe/provider/resampling"))
        group = tree.find('.//layer-tree-group[@name="Products"]')
        assert group is not None
        self.assertIn("wms-group-request-mode", group.attrib)
        layer_node = tree.find(".//layer-tree-layer")
        assert layer_node is not None
        self.assertIn("legend_split_behavior", layer_node.attrib)
        self.assertIsNotNone(layer_node.find("customproperties"))

    def test_default_view_extent_covers_every_layer(self) -> None:
        _write_meta(self.root, {"crs": "EPSG:32633"})
        first = _write_raster(
            self.root / "artifacts" / "dtm.tif", origin=(500000.0, 5000100.0)
        )
        second = _write_raster(
            self.root / "artifacts" / "dsm.tif", origin=(5000100.0, 5000200.0)
        )
        result = build_session_project(
            self.root,
            products=[_product(first, "raster"), _product(second, "raster")],
        )
        assert result is not None
        tree = ET.fromstring(_project_xml(result.project))
        view = tree.find(".//DefaultViewExtent")
        self.assertIsNotNone(view)
        assert view is not None
        self.assertAlmostEqual(float(view.get("xmin")), 500000.0)
        self.assertAlmostEqual(float(view.get("ymin")), 5000096.0)
        self.assertAlmostEqual(float(view.get("xmax")), 5000104.0)
        self.assertAlmostEqual(float(view.get("ymax")), 5000200.0)

    def test_segment_layers_are_hidden_when_final_products_exist(self) -> None:
        final = _write_raster(self.root / "artifacts" / "dtm_mosaic.tif")
        first = _write_raster(
            self.root / "lotes" / "segment_0000" / "artifacts" / "dtm_0.tif"
        )
        second = _write_raster(
            self.root / "lotes" / "segment_0001" / "artifacts" / "dtm_1.tif"
        )
        products = [
            _product(
                first, "raster", iid="a", segment="Segment 1/2",
                segment_index=0, name="dtm.tif",
            ),
            _product(
                second, "raster", iid="a", segment="Segment 2/2",
                segment_index=1, name="dtm.tif",
            ),
            _product(final, "raster", iid="a", name="dtm_mosaic.tif"),
        ]
        result = build_session_project(self.root, products=products)
        assert result is not None
        manifest = _manifest(self.root)
        self.assertEqual(
            [layer["visible"] for layer in manifest["layers"]],
            [False, False, True],
        )
        self.assertEqual(
            [layer["group"][0] for layer in manifest["layers"]],
            ["Segments", "Segments", "Consolidated"],
        )
        tree = ET.fromstring(_project_xml(result.project))
        checked = {
            node.get("name"): node.get("checked")
            for node in tree.iter("layer-tree-layer")
        }
        self.assertEqual(checked["dtm_mosaic.tif"], "Qt::Checked")
        self.assertEqual(checked["dtm.tif (2)"], "Qt::Unchecked")
        groups = {
            node.get("name"): node.get("checked")
            for node in tree.iter("layer-tree-group")
        }
        self.assertEqual(groups["Segments"], "Qt::Unchecked")
        self.assertEqual(groups["Consolidated"], "Qt::Checked")

    def test_segments_stay_visible_without_final_products(self) -> None:
        first = _write_raster(
            self.root / "lotes" / "segment_0000" / "artifacts" / "dtm.tif"
        )
        second = _write_raster(
            self.root / "lotes" / "segment_0001" / "artifacts" / "dtm_1.tif"
        )
        products = [
            _product(
                first, "raster", iid="a", segment="Segment 1/2",
                segment_index=0,
            ),
            _product(
                second, "raster", iid="a", segment="Segment 2/2",
                segment_index=1,
            ),
        ]
        result = build_session_project(self.root, products=products)
        assert result is not None
        manifest = _manifest(self.root)
        self.assertTrue(all(layer["visible"] for layer in manifest["layers"]))
        self.assertEqual(
            [layer["group"][:2] for layer in manifest["layers"]],
            [["Segments", "Segment 1/2"], ["Segments", "Segment 2/2"]],
        )

    def test_exports_session_point_clouds_and_skips_images_json_and_external_sources(self) -> None:
        tif = _write_raster(self.root / "artifacts" / "dtm.tif")
        laz = self.root / "artifacts" / "cloud.laz"
        laz.write_bytes(b"")
        png = self.root / "artifacts" / "preview.png"
        png.write_bytes(b"")
        data = self.root / "artifacts" / "info.json"
        data.write_text("{}", encoding="utf-8")
        outside = Path(self._tmp.name) / "outside.tif"
        _write_raster(outside)
        external = self.root / "input.laz"
        external.write_bytes(b"")
        products = [
            _product(tif, "raster"),
            _product(laz, "point_cloud", iid="p", payload_key="file"),
            _product(None, "point_cloud", iid="pt", payload_key="tiles", name="tiles"),
            _product(png, "image", iid="i"),
            _product(data, "json", iid="j"),
            _product(
                outside, "raster", iid="o", name="outside.tif",
            ),
            _product(
                external, "point_cloud", iid="s", payload_key="source",
            ),
            _product(
                Path(self.root) / "artifacts" / "gone.tif", "raster",
                iid="g",
            ),
        ]
        result = build_session_project(self.root, products=products)
        assert result is not None
        manifest = _manifest(self.root)
        self.assertEqual(manifest["counts"]["layers"], 2)
        self.assertEqual(manifest["counts"]["point_cloud"], 1)
        self.assertEqual(manifest["counts"]["skipped"], 6)
        reasons = {item["path"]: item["reason"] for item in manifest["skipped"]}
        self.assertEqual(reasons["tiles"], "missing path")
        self.assertIn("unsupported viewer", reasons[str(png)])
        self.assertEqual(reasons[str(external)], "external source")
        self.assertIn("outside the session folder", reasons[str(outside)])
        xml = _project_xml(result.project)
        self.assertIn('layerType="PointCloud"', xml)
        self.assertIn('<provider encoding="UTF-8">pdal</provider>', xml)
        self.assertIn("./artifacts/cloud.laz", xml)

    def test_csv_tables_use_the_delimited_text_provider(self) -> None:
        csv = self.root / "artifacts" / "grid_metrics.csv"
        csv.write_text("gid,h_mean\n1,2.5\n", encoding="utf-8")
        result = build_session_project(
            self.root,
            products=[_product(csv, "table_csv", payload_key="stats_csv")],
        )
        assert result is not None
        manifest = _manifest(self.root)
        self.assertEqual(manifest["layers"][0]["kind"], "table")
        self.assertEqual(manifest["counts"]["table"], 1)
        xml = _project_xml(result.project)
        self.assertIn(
            '<provider encoding="UTF-8">delimitedtext</provider>', xml
        )
        self.assertIn("type=csv", xml)

    def test_corrupt_qml_falls_back_to_default_renderer(self) -> None:
        tif = _write_raster(self.root / "artifacts" / "dtm.tif")
        (tif.with_suffix(".qml")).write_text("<not-qml", encoding="utf-8")
        result = build_session_project(
            self.root, products=[_product(tif, "raster")]
        )
        assert result is not None
        layer = _manifest(self.root)["layers"][0]
        self.assertFalse(layer["style_embedded"])
        self.assertIn("unreadable QML", layer["style_error"])
        self.assertIn("singlebandgray", _project_xml(result.project))

    def test_gpkg_vector_carries_crs_extent_and_geometry(self) -> None:
        import geopandas as gpd
        from shapely.geometry import box

        gpkg = self.root / "artifacts" / "grid_metrics.gpkg"
        frame = gpd.GeoDataFrame(
            {"h_mean": [1.5]},
            geometry=[box(500000, 5000000, 5000100, 5000100)],
            crs="EPSG:32633",
        )
        frame.to_file(gpkg, driver="GPKG")
        result = build_session_project(
            self.root,
            products=[_product(gpkg, "vector", node_name="Grid Metrics")],
        )
        assert result is not None
        manifest = _manifest(self.root)
        self.assertEqual(manifest["counts"]["vector"], 1)
        self.assertEqual(manifest["crs"], "EPSG:32633")
        xmin, ymin, xmax, ymax = manifest["extent"]
        self.assertAlmostEqual(xmin, 500000.0)
        self.assertAlmostEqual(ymin, 5000000.0)
        xml = _project_xml(result.project)
        self.assertIn('<provider encoding="UTF-8">ogr</provider>', xml)
        self.assertIn('geometry="Polygon"', xml)
        self.assertIn("<authid>EPSG:32633</authid>", xml)

    def test_no_exportable_products_leaves_no_project(self) -> None:
        png = self.root / "artifacts" / "preview.png"
        png.write_bytes(b"")
        self.assertIsNone(
            build_qgis_project(
                self.root,
                products=[
                    _product(png, "image", payload_key="preview"),
                    _product(None, "point_cloud", payload_key="tiles", name="tiles"),
                ],
            )
        )
        self.assertFalse((self.root / PROJECT_NAME).exists())
        self.assertFalse((self.root / MANIFEST_NAME).exists())
        self.assertIsNone(build_qgis_project(self.root / "missing"))

    def test_relative_paths_survive_moving_the_session(self) -> None:
        tif = _write_raster(self.root / "artifacts" / "dtm.tif")
        result = build_session_project(
            self.root, products=[_product(tif, "raster")]
        )
        assert result is not None
        moved = Path(self._tmp.name) / "moved"
        shutil.copytree(self.root, moved)
        xml = _project_xml(moved / PROJECT_NAME)
        self.assertIn("./artifacts/dtm.tif", xml)
        self.assertNotIn(str(self.root).replace("\\", "/"), xml)
        self.assertTrue((moved / "artifacts" / "dtm.tif").is_file())

    def test_rebuild_replaces_files_without_leaving_temp(self) -> None:
        tif = _write_raster(self.root / "artifacts" / "dtm.tif")
        products = [_product(tif, "raster")]
        first = build_session_project(self.root, products=products)
        second = build_session_project(self.root, products=products)
        assert first is not None and second is not None
        self.assertEqual(
            list(self.root.glob("*.tmp")) + list(self.root.glob(".*.tmp")), []
        )
        with zipfile.ZipFile(second.project) as archive:
            self.assertEqual(archive.namelist(), ["lynceus.qgs"])

    def test_build_reads_the_session_catalog_from_disk(self) -> None:
        _write_meta(self.root, {"crs": "EPSG:32633"})
        tif = _write_raster(self.root / "artifacts" / "dtm.tif")
        _write_state(
            self.root,
            {"a": {"file": str(tif)}},
            {"a": "lynceus.nodes.lidar.terrain.generate_dtm"},
        )
        project = build_qgis_project(self.root)
        self.assertIsNotNone(project)
        assert project is not None
        manifest = _manifest(self.root)
        self.assertEqual(manifest["layers"][0]["name"], "dtm.tif")
        self.assertIn("Generate DTM", manifest["layers"][0]["group"])


if __name__ == "__main__":
    unittest.main()
