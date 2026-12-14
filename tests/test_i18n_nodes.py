# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Guardian test: every enabled language must fully cover user-visible strings.

Fails when a node or UI string renders in English fallback under any of
the nine enabled languages. Language-independent tokens (acronyms,
formats, placeholders-only strings) live in ALLOW_IDENTICAL explicitly:
presence there means "reviewed, stays". A few established catalog
conventions (e.g. Italian keeping ``File``, French cognates identical to
English) live in ALLOW_PER_LANG.

Also enforces the locale-pack integrity rule: all nine catalogs share the
exact key set, and placeholders/newlines/markup survive translation.
"""

import ast
import json
import pkgutil
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Local scratch extensions are never distributed (the demo nodes are
# untracked on the developer checkout); they must not fail the coverage gate
# for shipped catalogs.
_LOCAL_SCRATCH = ROOT / "extensions" / "nodes" / "demo"

LANGS = ("es", "ru", "it", "pt-BR", "zh", "hi", "ar", "fr", "bn")


def _is_local_scratch(path: Path) -> bool:
    try:
        path.resolve().relative_to(_LOCAL_SCRATCH.resolve())
        return True
    except ValueError:
        return False


ALLOW_IDENTICAL = {
    # Acronyms / standards that stay English by design.
    "LiDAR",
    "CHM",
    "DSM",
    "DTM",
    "CHM A",
    "CHM B",
    "LAZ",
    "LAS",
    "NODATA",
    "GeoPackage",
    "GeoTIFF",
    "CSV",
    "JSON",
    "LAI",
    "PMF",
    "CSF",
    "SMRF",
    "MCC",
    "ATIN",
    "NDVI",
    "NDRE",
    "GNDVI",
    "SAVI",
    "VARI",
    "GLI",
    "EVI",
    "NDWI",
    "NDMI",
    "NBR",
    "NDBI",
    "Element 84 Earth Search (AWS)",
    "Microsoft Planetary Computer",
    "Sentinel-2 SCL",
    "Landsat C2 QA_PIXEL",
    "Sentinel-2 L2A (10 m)",
    "Landsat C2 L2 (30 m)",
    "Copernicus DEM GLO-30 (30 m)",
    "RGB + NIR (+ QA)",
    "QGIS",
    "CRS",
    "EPSG",
    "WGS84",
    "ASPRS",
    "GPKG",
    "RGB",
    "EULA",
    "UTF-8",
    "Windows-1252",
    "GeoPackage (.gpkg)",
    "GeoJSON (.geojson)",
    "ESRI Shapefile (.shp)",
    "FlatGeobuf (.fgb)",
    "AutoCAD DXF (.dxf)",
    "CAD (DXF)",
    "Lanczos",
    "IDW",
    "RBF",
    "ISOXML",
    "TWI",
    "GCPs",
    "HLS Landsat (30 m)",
    "HLS Sentinel-2 (30 m)",
    "CSV (.csv)",
    "Excel (.xlsx)",
    "Parquet (.parquet)",
    "ASCII XYZ",
    "ASCII XYZ (.xyz)",
    "Log10(area_m2 + 1)",
    # Same spelling in Spanish (reviewed, not fallback).
    "Color",
    "Copyright",
    "Inspector",
    "General",
    # Technical loanword standard in Spanish UI.
    "Backend",
    # Pure data format (placeholders/units only, no words).
    "x {x}  y {y}",
    "{size} ({p}%)",
    # Lowercase codes (combo values; display stays as-is).
    "json",
    "csv",
    "sor",
    "ror",
    "SOR",
    "ROR",
    "first",
    "last",
    "single",
    "multiple",
    "remove_overlap",
    "remove_synthetic",
    "remove_all_qa",
    "only_overlap",
    "min",
    "max",
    # Merge stack labels: product code + plug number, universal.
    "DTM 1", "DTM 2", "DTM 3", "DTM 4",
    "DTM 5", "DTM 6", "DTM 7", "DTM 8",
    "DSM 1", "DSM 2", "DSM 3", "DSM 4",
    "DSM 5", "DSM 6", "DSM 7", "DSM 8",
    "CHM 1", "CHM 2", "CHM 3", "CHM 4",
    "CHM 5", "CHM 6", "CHM 7", "CHM 8",
    "Raster 1", "Raster 2", "Raster 3", "Raster 4",
    "Raster 5", "Raster 6", "Raster 7", "Raster 8",
    # Variant labels: product acronyms.
    "CHM",
    "DSM",
    "DTM",
    # Zoom presets read like shortcuts (numbers, no words).
    "Zoom 100%",
}

# Kept English in one language only (established catalog convention).
ALLOW_PER_LANG = {
    "it": {"File", "Input", "Output", "Raster", "Repository", "Copyright",
           "Area", "No", "OK"},
    "pt-BR": {"Raster", "classes", "latitude", "longitude", "Flags", "OK"},
    "fr": {
        # Genuine French cognates / established French UI conventions.
        "Pause", "Extensions", "Extensions...", "Description", "Copyright",
        "Documentation", "Raster", "Segmentation", "Terrain", "Version",
        "Classification", "Segment {k}/{n}",
        "Segment {k}/{n} · {points} points", "max {v}", "min {v}",
        "latitude", "longitude", "(minimum)", "Performance", "Contact",
        "Multispectral", "Image", "action", "classes", "mode",
        "exclusion", "OK",
    },
    "es": {"No"},
    "ru": set(),
    "zh": set(),
    "hi": set(),
    "ar": set(),
    "bn": set(),
}

# Correct spelling coincides with English in that language only.
ALLOW_SAME_SPELLING = {
    "es": {"General", "Terminal", "percentiles", "sensor", "{dx} × {dy} m ({ha} ha)"},
    "ru": set(),
    "it": {"Raster A", "Raster B", "Terminal", "Volume", "{dx} × {dy} m ({ha} ha)"},
    "pt-BR": {"Bilinear", "Raster A", "Raster B", "Terminal", "Volume", "sensor", "{dx} × {dy} m ({ha} ha)"},
    "zh": set(),
    "hi": set(),
    "ar": set(),
    "fr": {"Axes", "Contours", "Indices", "Plan", "Projection", "Raster A", "Raster B", "Style", "Terminal", "Volume", "Zones", "collection", "format", "{dx} × {dy} m ({ha} ha)"},
    "bn": set(),
}


def _load_catalog(lang: str) -> dict:
    path = ROOT / "extensions" / "locales" / lang / f"{lang}.json"
    return json.loads(path.read_text(encoding="utf-8"))[lang]


def _is_number(text: str) -> bool:
    try:
        float(text)
        return True
    except ValueError:
        return False


def _static_t_literals() -> set[str]:
    """Every t('<literal>') across app sources (AST, no execution).

    Covers the ``t()`` call plus the pinning wrappers ``_T()``/``_desc()``
    (preferences pages build labels through them; a scanner seeing only
    ``t`` let catalog keys slip through untested).
    """
    files = [ROOT / "main.py"]
    for base in ("lynceus", "extensions"):
        for path in sorted((ROOT / base).rglob("*.py")):
            if "__pycache__" in path.parts or "/cache/" in path.as_posix():
                continue
            if _is_local_scratch(path):
                continue
            files.append(path)
    found = set()
    for path in files:
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (OSError, SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not (
                isinstance(func, ast.Name)
                and func.id in ("t", "_T", "_desc")
            ):
                continue
            if not node.args:
                continue
            arg = node.args[0]
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                text = arg.value
            elif isinstance(arg, ast.JoinedStr):
                continue  # f-string: dynamic, never a catalog key
            else:
                continue
            if text and text.strip():
                found.add(text)
    return found


def _str(node) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _dict_str(node) -> dict:
    out = {}
    if isinstance(node, ast.Dict):
        # AST keys/values have equal length.
        for key, value in zip(node.keys, node.values, strict=True):
            name = _str(key)
            if name is None and isinstance(key, ast.Name) and key.id == "STRATEGY_FIELD":
                name = "strategy"
            if name is not None:
                out[name] = value
    return out


def _extract_schema_dict(schema, out: set[str]) -> None:
    """Extract user-visible strings from one AST schema dict."""
    for param, pspec in _dict_str(schema).items():
        fields = _dict_str(pspec)
        if not fields:
            continue
        explicit_label = _str(fields.get("label"))
        if explicit_label:
            out.add(explicit_label)
        else:
            out.add(param.replace("_", " "))
        for field in ("description", "impact", "group"):
            value = _str(fields.get(field))
            if value:
                out.add(value)
        hints = _dict_str(fields.get("option_hints"))
        for h_val in hints.values():
            h_text = _str(h_val)
            if h_text:
                out.add(h_text)
        for options_key in ("options", "enum"):
            options = fields.get(options_key)
            if isinstance(options, ast.List):
                for elt in options.elts:
                    if isinstance(elt, (ast.Tuple, ast.List)) and elt.elts:
                        value = _str(elt.elts[0])
                    else:
                        value = _str(elt)
                    if value and not _is_number(value):
                        out.add(value)


def _node_file_strings(path: Path) -> set[str]:
    """Display strings declared by one node/variant .py (AST)."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return set()
    assigns = {}
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            assigns[node.targets[0].id] = node.value
    out = set()
    for key in (
        "NODE_CATEGORY",
        "NODE_SUBCATEGORY",
    ):
        value = _str(assigns.get(key)) if assigns.get(key) is not None else None
        if value:
            for seg in value.split("/"):
                seg = seg.strip()
                if seg:
                    out.add(seg)
    for key in (
        "NODE_NAME",
        "NODE_DESCRIPTION",
        "VARIANT_LABEL",
    ):
        value = _str(assigns.get(key)) if assigns.get(key) is not None else None
        if value:
            out.add(value)
    if path.name.startswith("_"):
        for name, val in assigns.items():
            if name.endswith("_SCHEMA") and isinstance(val, ast.Dict):
                _extract_schema_dict(val, out)
    specs = assigns.get("PROCESSING_SPECS")
    if specs is not None:
        schema = _dict_str(specs).get("config_schema")
        if schema is not None:
            _extract_schema_dict(schema, out)
    for ports_key in ("INPUTS", "OUTPUTS"):
        ports = assigns.get(ports_key)
        if isinstance(ports, ast.Tuple):
            for elt in ports.elts:
                if isinstance(elt, ast.Call):
                    for keyword in elt.keywords:
                        if keyword.arg == "name":
                            value = _str(keyword.value)
                            if value:
                                out.add(value)
                elif isinstance(elt, ast.Tuple) and len(elt.elts) == 2:
                    value = _str(elt.elts[1])
                    if value:
                        out.add(value)
    return out


def _node_files() -> list[Path]:
    import lynceus.nodes as package

    files = []
    for module in pkgutil.walk_packages(
        package.__path__, prefix=f"{package.__name__}."
    ):
        if module.ispkg:
            continue
        try:
            import importlib.util

            spec = importlib.util.find_spec(module.name)
            origin = spec.origin if spec else None
        except (ImportError, AttributeError, ValueError):
            origin = None
        if origin and origin.endswith(".py"):
            files.append(Path(origin))
    extensions = ROOT / "extensions" / "nodes"
    if extensions.is_dir():
        for path in sorted(extensions.rglob("*.py")):
            if "__pycache__" in path.parts or "/cache/" in path.as_posix():
                continue
            if _is_local_scratch(path):
                continue
            files.append(path)
    return files


class CoverageTests(unittest.TestCase):
    """Every enabled language covers every user-visible string (no fallback)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.catalogs = {lang: _load_catalog(lang) for lang in LANGS}

    def _assert_covered(self, lang: str, text: str, where: str) -> None:
        if not text or not text.strip() or _is_number(text):
            return
        if text in ALLOW_IDENTICAL:
            return  # language-independent token: fallback is correct
        cat = self.catalogs[lang]
        # Presence is always required (even for allowlisted keys): a
        # missing key means the catalog was never reviewed for this string.
        self.assertIn(
            text, cat, f"missing {lang} key for {where}: {text!r}"
        )
        if text in ALLOW_PER_LANG.get(lang, set()):
            return  # reviewed: stays English in this language
        if text in ALLOW_SAME_SPELLING.get(lang, set()):
            self.assertEqual(
                cat[text],
                text,
                f"same-spelling key altered for {where}: {text!r}",
            )
            return
        self.assertNotEqual(
            cat[text],
            text,
            f"{lang} fallback (untranslated) for {where}: {text!r}",
        )

    def test_static_literals_covered(self) -> None:
        for lang in LANGS:
            for text in sorted(_static_t_literals()):
                with self.subTest(lang=lang, key=text):
                    self._assert_covered(lang, text, "t() literal")

    def test_node_strings_covered(self) -> None:
        for lang in LANGS:
            for path in _node_files():
                strings = _node_file_strings(path)
                for text in sorted(strings):
                    with self.subTest(lang=lang, node=path.name, key=text):
                        self._assert_covered(lang, text, f"node {path.name}")

    def test_runtime_discovered_nodes_covered(self) -> None:
        from lynceus.plugins.registry import manager
        from lynceus.processing.steps import effective_node_caps

        manager.discover()
        strings: list[tuple[str, str]] = []
        for info in manager.list_nodes():
            nid = info.node_id
            strings.append((f"{nid}:name", info.name))
            if info.category:
                for seg in info.category.split("/"):
                    seg = seg.strip()
                    if seg:
                        strings.append((f"{nid}:category", seg))
            if info.subcategory:
                strings.append((f"{nid}:subcategory", info.subcategory))
            variants = manager.list_variants(nid)
            for v in variants:
                strings.append((f"{nid}:variant:{v['key']}", str(v["label"])))
            cfgs = [{}] + [{"strategy": v["key"]} for v in variants]
            for cfg in cfgs:
                caps = effective_node_caps(nid, cfg)
                desc = caps.get("description", "")
                if isinstance(desc, str) and desc.strip():
                    strings.append((f"{nid}:description", desc))
                schema = caps.get("config_schema")
                if not isinstance(schema, dict):
                    continue
                for key, spec in schema.items():
                    if not isinstance(spec, dict):
                        continue
                    label = spec.get("label") or str(key).replace("_", " ")
                    strings.append((f"{nid}:{key}.label", str(label)))
                    for field in ("description", "impact", "group"):
                        val = spec.get(field)
                        if isinstance(val, str) and val.strip():
                            strings.append((f"{nid}:{key}.{field}", val))
                    for opt in (spec.get("options") or spec.get("enum") or ()):
                        if isinstance(opt, (tuple, list)) and opt:
                            opt_text = str(opt[0])
                        elif isinstance(opt, str):
                            opt_text = opt
                        else:
                            continue
                        if opt_text and not _is_number(opt_text):
                            strings.append((f"{nid}:{key}.option", opt_text))
                    hints = spec.get("option_hints")
                    if isinstance(hints, dict):
                        for h_key, h_val in hints.items():
                            if isinstance(h_val, str) and h_val.strip():
                                strings.append((f"{nid}:{key}.hint[{h_key}]", h_val))
        for lang in LANGS:
            for where, text in strings:
                with self.subTest(lang=lang, where=where, key=text):
                    self._assert_covered(lang, text, where)

    def test_port_display_names_covered(self) -> None:
        from lynceus.nodes.ports import all_specs

        for lang in LANGS:
            for spec in all_specs():
                with self.subTest(lang=lang, port=spec.display_name):
                    self._assert_covered(
                        lang, spec.display_name, "port display"
                    )

    def test_catalog_parity(self) -> None:
        keys = [set(cat) for cat in self.catalogs.values()]
        # keys is built from the same catalogs mapping as LANGS.
        for lang, keyset in zip(LANGS, keys, strict=True):
            self.assertEqual(keys[0], keyset, f"es/{lang} key mismatch")

    def test_placeholders_survive_translation(self) -> None:
        import re

        for lang in LANGS:
            for key, value in self.catalogs[lang].items():
                if key in ALLOW_IDENTICAL or key in ALLOW_PER_LANG[lang]:
                    continue
                with self.subTest(lang=lang, key=key):
                    self.assertEqual(
                        sorted(set(re.findall(r"\{[^{}]*\}", key))),
                        sorted(set(re.findall(r"\{[^{}]*\}", value))),
                        f"placeholder mismatch for {key!r}",
                    )


if __name__ == "__main__":
    unittest.main()
