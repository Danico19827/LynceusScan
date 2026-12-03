"""Tests for the strategy-node contract (family + variants).

Covers the per-instance resolution shared by the engine and the UI: variant
discovery, port resolution, effective capabilities, provenance fingerprints,
and DAG wiring. Stdlib + engine/domain modules only (no Qt, no real runs).
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from lynceus.nodes._variants import (
    current_variant_key,
    resolved_ports,
    strategy_options,
    variant_meta,
)
from lynceus.nodes.ports import PortType
from lynceus.plugins.registry import PluginManager, manager
from lynceus.processing.controller import PipelineController
from lynceus.processing.steps import build_dag, effective_node_caps

FAMILY = "lynceus.nodes.raster.ops.terrain_derivatives"
INPUT_RASTER = "lynceus.nodes.raster.input_raster"
STATIC_TABLE = "lynceus.nodes.table.input_table"
SLOPE_TASK = "barrier_terrain_slope"
HILL_TASK = "barrier_terrain_hillshade"
RASTER = PortType.RASTER
TABLE = PortType.TABLE


class VariantDiscoveryTests(unittest.TestCase):
    def test_family_registered_without_ports(self) -> None:
        manager.discover()
        info = manager.node_info(FAMILY)
        self.assertIsNotNone(info)
        inputs, outputs = manager.load_ports(FAMILY)
        self.assertEqual(inputs, ())
        self.assertEqual(outputs, ())

    def test_variants_are_discovered_by_key(self) -> None:
        keys = [v["key"] for v in manager.list_variants(FAMILY)]
        self.assertEqual(
            keys,
            [
                "aspect",
                "curvature",
                "hillshade",
                "multidirectional_hillshade",
                "roughness",
                "slope",
                "tpi",
                "tri",
            ],
        )
        opts = strategy_options(FAMILY)
        self.assertEqual([k for k, _label in opts], keys)

    def test_variant_metadata_includes_strategy_labels(self) -> None:
        opts = dict(strategy_options(FAMILY))
        self.assertIn("slope", opts)
        self.assertIn("hillshade", opts)

    def test_unknown_variant_is_empty(self) -> None:
        self.assertEqual(list(manager.list_variants("no.such.family")), [])
        self.assertEqual(variant_meta(FAMILY, "nope"), {})


class ResolutionTests(unittest.TestCase):
    def test_current_variant_key_requires_clean_string(self) -> None:
        self.assertIsNone(current_variant_key(FAMILY, {}))
        self.assertIsNone(current_variant_key(FAMILY, None))
        self.assertIsNone(current_variant_key(FAMILY, {"strategy": "  "}))
        self.assertIsNone(current_variant_key(FAMILY, {"strategy": 7}))
        self.assertEqual(current_variant_key(FAMILY, {"strategy": "slope"}), "slope")

    def test_resolved_ports_follow_strategy(self) -> None:
        self.assertEqual(resolved_ports(FAMILY, None), ((), ()))
        self.assertEqual(resolved_ports(FAMILY, {"strategy": "slope"}), ((RASTER,), (RASTER,)))
        self.assertEqual(resolved_ports(FAMILY, {"strategy": "hillshade"}), ((RASTER,), (RASTER,)))

    def test_non_variant_module_keeps_static_ports(self) -> None:
        inputs, outputs = resolved_ports(STATIC_TABLE, None)
        self.assertEqual(inputs, ())
        self.assertEqual(outputs, (TABLE,))

    def test_effective_caps_switch_with_strategy(self) -> None:
        base_caps = effective_node_caps(FAMILY, None)
        self.assertIsNone(base_caps.get("barrier_task"))
        slope_caps = effective_node_caps(FAMILY, {"strategy": "slope"})
        self.assertEqual(slope_caps.get("barrier_task").__name__, SLOPE_TASK)
        self.assertEqual(slope_caps.get("output_files"), {"raster": "slope.tif"})
        self.assertEqual(slope_caps.get("qml"), {"slope.tif": "slope"})
        hill_caps = effective_node_caps(FAMILY, {"strategy": "hillshade"})
        self.assertEqual(hill_caps.get("barrier_task").__name__, HILL_TASK)
        self.assertEqual(hill_caps.get("qml"), {"hillshade.tif": "hillshade"})

    def test_unrelated_node_keeps_static_caps(self) -> None:
        caps = effective_node_caps(STATIC_TABLE, None)
        self.assertEqual(caps.get("barrier_task").__name__, "barrier_input_table")


class FingerprintTests(unittest.TestCase):
    def setUp(self) -> None:
        self.ctrl = PipelineController()
        self.ctrl._modules = {"a": FAMILY, "b": FAMILY}

    def test_strategies_define_different_fingerprints(self) -> None:
        slope_fps = self.ctrl._node_fingerprints(
            ["a", "b"], [], {"a": {"strategy": "slope"}, "b": {"strategy": "slope"}}, {}
        )
        mixed_fps = self.ctrl._node_fingerprints(
            ["a", "b"], [], {"a": {"strategy": "slope"}, "b": {"strategy": "hillshade"}}, {}
        )
        self.assertEqual(slope_fps["a"], slope_fps["b"])
        self.assertNotEqual(mixed_fps["a"], mixed_fps["b"])

    def test_module_bundle_globs_follow_variant(self) -> None:
        self.assertEqual(
            self.ctrl._module_bundle_globs(FAMILY, {"strategy": "slope"}),
            ("slope.tif",),
        )
        self.assertEqual(
            self.ctrl._module_bundle_globs(FAMILY, {"strategy": "hillshade"}),
            ("hillshade.tif",),
        )
        self.assertEqual(self.ctrl._module_bundle_globs(FAMILY, None), ())


class DagTests(unittest.TestCase):
    def test_chained_strategy_instances_serialize_merges(self) -> None:
        tasks = build_dag(
            ["a", "b", "chm"],
            [
                ("a", "b", RASTER, RASTER),
                ("b", "chm", RASTER, RASTER),
            ],
            [],
            {"session_dir": "unused"},
            modules={
                "a": FAMILY,
                "b": FAMILY,
                "chm": "lynceus.nodes.lidar.terrain.generate_chm",
            },
            configs={
                "a": {"strategy": "slope"},
                "b": {"strategy": "slope"},
            },
        )
        by_id = {t.task_id: t for t in tasks}
        self.assertEqual(by_id["chm|merge"].deps, {"b|merge"})
        self.assertEqual(by_id["b|merge"].deps, {"a|merge"})
        self.assertEqual(by_id["a|merge"].deps, set())

    def test_consumer_injects_provider_path_by_port(self) -> None:
        from lynceus.processing.executor import _task_ctx

        tasks = build_dag(
            ["in", "chm"],
            [("in", "chm", RASTER, RASTER)],
            [],
            {"session_dir": "unused"},
            modules={"in": INPUT_RASTER, "chm": "lynceus.nodes.lidar.terrain.generate_chm"},
            configs={},
        )
        chm_task = next(t for t in tasks if t.task_id == "chm|merge")
        # Resolve through the production envelope-unwrapper (barrier args
        # travel wrapped since F4): the contract is a resolvable ctx, not
        # a positional shape.
        ctx = _task_ctx(chm_task)
        self.assertEqual(
            ctx.get("raster_path"),
            r"unused\in\raster.tif",
        )
        self.assertEqual(
            ctx.get("in0_path"),
            r"unused\in\raster.tif",
        )


class RegistryHardeningTests(unittest.TestCase):
    """load_ports must keep AST-read fields; disabled families skip variants."""

    NODE_SRC = (
        'NODE_ID = "test.subcat"\n'
        'NODE_NAME = "Subcat Node"\n'
        'NODE_CATEGORY = "Test"\n'
        'NODE_SUBCATEGORY = "Subgroup"\n'
        "INPUTS = ()\n"
        "def _outs():\n"
        "    from lynceus.nodes.ports import PortType\n"
        "    return (PortType.TABLE,)\n"
        "OUTPUTS = _outs()\n"
    )
    VARIANT_SRC = (
        'VARIANT_OF = "test.family"\n'
        'VARIANT_KEY = "k1"\n'
        'VARIANT_LABEL = "K One"\n'
    )

    def test_load_ports_keeps_subcategory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "node_subcat.py").write_text(self.NODE_SRC, encoding="utf-8")
            mgr = PluginManager(extensions_dir=tmp)
            mgr.discover()
            before = mgr.node_info("test.subcat")
            self.assertIsNotNone(before)
            self.assertIsNone(before.outputs)  # dynamic: AST cannot read it
            inputs, outputs = mgr.load_ports("test.subcat")
            self.assertEqual(inputs, ())
            self.assertEqual(outputs, (TABLE,))
            after = mgr.node_info("test.subcat")
            self.assertEqual(after.subcategory, "Subgroup")
            self.assertEqual(after.category, "Test")

    def test_disabled_family_skips_extension_variant(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "variant_k1.py").write_text(self.VARIANT_SRC, encoding="utf-8")
            enabled = PluginManager(extensions_dir=tmp)
            enabled.discover()
            self.assertEqual(
                [v["key"] for v in enabled.list_variants("test.family")], ["k1"]
            )
            disabled = PluginManager(
                extensions_dir=tmp, disabled_provider=lambda: {"test.family"}
            )
            disabled.discover()
            self.assertEqual(list(disabled.list_variants("test.family")), [])


if __name__ == "__main__":
    unittest.main()
