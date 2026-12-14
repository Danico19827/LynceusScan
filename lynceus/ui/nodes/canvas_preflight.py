# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Pre-run preferences, graph preflight sizing, and dialog-driven config application."""

from __future__ import annotations

import os

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QDialog

from lynceus.processing.executor import effective_memory_budget, workers_for_percent
from lynceus.processing.tiler import memory_budget_for_percent
from lynceus.ui.settings_keys import (
    ACCEL_BACKEND_KEY,
    ACCEL_DEVICE_KEY,
    ACCEL_MODE_KEY,
    CPU_PERCENT_DEFAULT,
    CPU_PERCENT_KEY,
    KEEP_INTERMEDIATES_DEFAULT,
    KEEP_INTERMEDIATES_KEY,
    MEMORY_PERCENT_DEFAULT,
    MEMORY_PERCENT_KEY,
    OPERATOR_NAME_KEY,
    OPERATOR_ORG_KEY,
    PREFLIGHT_QUIET_KEY,
    SETTINGS_APP,
    SETTINGS_ORG,
)


def _setting_bool(key: str, default: bool) -> bool:
    """Read a bool QSetting without ever breaking on junk values."""
    try:
        value = QSettings(SETTINGS_ORG, SETTINGS_APP).value(key, default)
    except Exception:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() not in ("", "0", "false", "no", "off")


def _config_int(configs: dict | None, iid: str, key: str) -> int:
    """Integer config value, junk-tolerant (never breaks run start)."""
    try:
        return int((configs.get(iid) or {}).get(key) or 0)
    except (AttributeError, TypeError, ValueError):
        return 0


def _is_loader_caps(caps: dict) -> bool:
    """Capabilities predicate matching tiling source nodes."""
    try:
        return bool((caps or {}).get("triggers_tiling"))
    except AttributeError:
        return False


def _total_ram_bytes() -> float | None:
    """Physical RAM for budget advice; None when unreadable."""
    from lynceus.processing.hardware import system_memory_bytes

    total = system_memory_bytes()
    return float(total) if total > 0 else None


def _run_preferences() -> dict:
    """Performance preferences for the next run (Preferences dialog)."""
    settings = QSettings(SETTINGS_ORG, SETTINGS_APP)
    mode = settings.value(ACCEL_MODE_KEY, "auto") or "auto"
    if mode not in {"auto", "on", "off"}:
        mode = "auto"
    backend = settings.value(ACCEL_BACKEND_KEY, "auto") or "auto"
    if backend not in {"auto", "cpu", "cuda", "opencl", "directml"}:
        backend = "auto"
    op_name = str(settings.value(OPERATOR_NAME_KEY, "") or "").strip()
    op_org = str(settings.value(OPERATOR_ORG_KEY, "") or "").strip()
    ceiling_bytes = memory_budget_for_percent(
        settings.value(MEMORY_PERCENT_KEY, MEMORY_PERCENT_DEFAULT)
    )
    return {
        "max_workers": workers_for_percent(
            settings.value(CPU_PERCENT_KEY, CPU_PERCENT_DEFAULT),
            os.cpu_count() or 4,
        ),
        "memory_budget_bytes": effective_memory_budget(ceiling_bytes),
        "acceleration_mode": mode,
        "acceleration_backend": backend,
        "acceleration_device": settings.value(ACCEL_DEVICE_KEY, "") or "",
        "keep_intermediates": _setting_bool(
            KEEP_INTERMEDIATES_KEY, KEEP_INTERMEDIATES_DEFAULT
        ),
        "operator": {"name": op_name, "org": op_org}
        if (op_name or op_org)
        else None,
    }


def _has_tiff_output(caps: dict) -> bool:
    outputs = caps.get("output_files") or {}
    return any(
        str(name).lower().endswith((".tif", ".tiff"))
        for name in outputs.values()
    )


def _loader_segmentation_settings(
    configs: dict, loader_iids: list[str]
) -> tuple[int, bool]:
    if not loader_iids:
        return 0, False
    first_iid = loader_iids[0]
    first_cfg = configs.get(first_iid) or {}
    seg_cap = _config_int(configs, first_iid, "max_points_per_part")
    seg_independent = (
        not first_cfg["merge_segments"]
        if "merge_segments" in first_cfg
        else False
    )
    return seg_cap, seg_independent


def _loader_tile_size_m(configs: dict, nodes) -> float:
    """Resolve the active loader's ``tile_size_m`` or fall back to 100 m."""
    from lynceus.processing.preflight import DEFAULT_TILE_SIZE_M
    from lynceus.processing.steps import discover_node_capabilities

    for iid, mid in nodes or ():
        nid = mid or ""
        if not nid:
            continue
        if discover_node_capabilities(nid).get("triggers_tiling"):
            val = (configs.get(iid) or {}).get("tile_size_m")
            try:
                fval = float(val)
                if fval > 0.0:
                    return fval
            except (TypeError, ValueError):
                pass
            break
    return DEFAULT_TILE_SIZE_M


def _loader_projection_settings(configs: dict, nodes) -> tuple[str, str]:
    """Resolve the active loader's ``(reproject_mode, target_crs)``."""
    from lynceus.processing.crs_metric import (
        CRS_MODE_AUTO_UTM,
        normalize_reproject_mode,
    )
    from lynceus.processing.steps import discover_node_capabilities

    for iid, mid in nodes or ():
        nid = mid or ""
        if not nid:
            continue
        if discover_node_capabilities(nid).get("triggers_tiling"):
            cfg = configs.get(iid) or {}
            mode = normalize_reproject_mode(cfg.get("reproject_mode"))
            target_crs = str(cfg.get("target_crs") or "").strip()
            return mode, target_crs
    return CRS_MODE_AUTO_UTM, ""


def _collect_preflight_graph_stats(
    canvas, nodes, configs: dict
) -> tuple[list[float], bool, bool, int, bool]:
    """Gather weight factors, merge/mosaic flags, and segmentation settings."""
    from lynceus.processing.steps import effective_node_caps

    factors: list[float] = []
    merge_on = False
    has_mosaic = False
    loader_iids: list[str] = []
    for iid, mid in nodes:
        item = canvas._item_by_iid.get(iid)
        nid = item.node_id() if item is not None else (mid or "")
        if not nid:
            continue
        caps = effective_node_caps(nid, configs.get(iid))
        if caps.get("tile_task") is not None:
            factors.append(caps.get("tile_weight_factor", 1.0))
        if caps.get("triggers_tiling"):
            loader_iids.append(iid)
            if _config_int(configs, iid, "merge_sparse_below") > 0:
                merge_on = True
        if _has_tiff_output(caps):
            has_mosaic = True
    seg_cap, seg_independent = _loader_segmentation_settings(
        configs, loader_iids
    )
    return factors, merge_on, has_mosaic, seg_cap, seg_independent


def _apply_preflight_dialog_result(
    canvas, nodes, dialog, advice, prefs: dict
) -> dict:
    """Apply accepted preflight suggestions to canvas nodes and run overrides."""
    if advice.ask_reproject and dialog.keep_source_crs():
        canvas._apply_node_config(
            nodes,
            "reproject_mode",
            "source",
            _is_loader_caps,
        )
    if dialog.apply_merge_floor() and advice.merge_floor_suggest > 0:
        canvas._apply_merge_floor(nodes, advice.merge_floor_suggest)
    if dialog.apply_segments() > 0:
        canvas._apply_segments(nodes, dialog.apply_segments())
    overrides: dict = {}
    if dialog.enable_cache() and not prefs["keep_intermediates"]:
        overrides["keep_intermediates"] = True
    if dialog.apply_workers() > 0:
        overrides["max_workers"] = dialog.apply_workers()
    if dialog.apply_memory() > 0:
        overrides["memory_budget_bytes"] = dialog.apply_memory()
    if dialog.apply_resolution() > 0:
        canvas._apply_node_config(
            nodes,
            "resolution",
            dialog.apply_resolution(),
            lambda caps: isinstance(caps.get("config_schema"), dict)
            and "resolution" in caps["config_schema"],
        )
    return overrides


def run_preflight_for_canvas(
    canvas,
    nodes,
    source_paths: dict,
    queued_files: list[str] | None,
) -> dict | None:
    """Header-only run sizing (item 44): overrides dict, or None to abort."""
    from lynceus.processing.preflight import build_preflight

    if _setting_bool(PREFLIGHT_QUIET_KEY, False):
        return {}
    source_list = (
        list(queued_files)
        if queued_files
        else [p for p in source_paths.values() if p]
    )
    if not source_list:
        return {}
    prefs = _run_preferences()
    configs = canvas._pipeline_configs()
    (
        factors,
        merge_on,
        has_mosaic,
        seg_cap,
        seg_independent,
    ) = _collect_preflight_graph_stats(canvas, nodes, configs)
    resolved_nodes = [
        (iid, (canvas._item_by_iid[iid].node_id() if iid in canvas._item_by_iid else mid))
        for iid, mid in nodes
    ]
    tile_size_m = _loader_tile_size_m(configs, resolved_nodes)
    reproject_mode, target_crs = _loader_projection_settings(
        configs, resolved_nodes
    )
    advice = build_preflight(
        source_list,
        factors,
        workers=prefs["max_workers"],
        tile_size_m=tile_size_m,
        budget_bytes=prefs["memory_budget_bytes"],
        cache_enabled=prefs["keep_intermediates"],
        merge_enabled=merge_on,
        has_mosaic=has_mosaic,
        total_ram_bytes=_total_ram_bytes(),
        seg_cap=seg_cap,
        segment_independent=seg_independent,
        adaptive=True,
        reproject_mode=reproject_mode,
        target_crs=target_crs,
    )
    if advice is None or not advice.has_advice:
        return {}
    from lynceus.ui.preflight_dialog import (
        OPEN_PERFORMANCE,
        SHOW_LOADER,
        PreflightDialog,
    )

    dialog = PreflightDialog(canvas, advice)
    code = dialog.exec()
    if dialog.dont_show_again():
        QSettings(SETTINGS_ORG, SETTINGS_APP).setValue(
            PREFLIGHT_QUIET_KEY, True
        )
    if code == OPEN_PERFORMANCE:
        canvas.open_preferences_requested.emit("Performance")
        return None
    if code == SHOW_LOADER:
        canvas._focus_loader(nodes)
        return None
    if code != QDialog.DialogCode.Accepted:
        return None
    return _apply_preflight_dialog_result(canvas, nodes, dialog, advice, prefs)


def merge_enabled_for_canvas(canvas, nodes) -> bool:
    """Whether any loader in scope already fuses sparse tiles."""
    from lynceus.processing.steps import discover_node_capabilities

    configs = canvas._pipeline_configs()
    for iid, _ in nodes:
        item = canvas._item_by_iid.get(iid)
        nid = item.node_id() if item is not None else ""
        if not nid:
            continue
        if not discover_node_capabilities(nid).get("triggers_tiling"):
            continue
        if _config_int(configs, iid, "merge_sparse_below") > 0:
            return True
    return False


def focus_loader_on_canvas(canvas, nodes) -> None:
    """Select the first loader so its Tiling settings show in context."""
    from lynceus.processing.steps import discover_node_capabilities

    for iid, _ in nodes:
        item = canvas._item_by_iid.get(iid)
        if item is None:
            continue
        try:
            caps = discover_node_capabilities(item.node_id())
        except Exception:
            continue
        if caps.get("triggers_tiling"):
            canvas._sync_selection_to([item])
            canvas.ensureVisible(item)
            return


def apply_node_config_on_canvas(
    canvas, nodes, key: str, value, requires
) -> int:
    """Write one config key into matching nodes (project state)."""
    from lynceus.processing.steps import discover_node_capabilities

    applied = 0
    for iid, _ in nodes:
        item = canvas._item_by_iid.get(iid)
        if item is None:
            continue
        try:
            caps = discover_node_capabilities(item.node_id())
        except Exception:
            continue
        if not requires(caps):
            continue
        config = item.pipeline_config()
        if config.get(key) == value:
            continue
        config[key] = value
        item.set_pipeline_config(config)
        canvas.on_config_changed(iid)
        if canvas._selected_item is item:
            canvas.inspector_refresh_requested.emit()
        applied += 1
    return applied


def apply_merge_floor_on_canvas(canvas, nodes, floor: int) -> None:
    """Write the suggested floor into loader configs (project state)."""
    try:
        floor_value = int(floor)
    except (TypeError, ValueError):
        return
    if floor_value <= 0:
        return
    canvas._apply_node_config(
        nodes,
        "merge_sparse_below",
        floor_value,
        lambda caps: bool(caps.get("triggers_tiling")),
    )


def apply_segments_on_canvas(canvas, nodes, cap: int) -> None:
    """Write the suggested batch cap + independent mode into loaders."""
    try:
        cap_value = int(cap)
    except (TypeError, ValueError):
        return
    if cap_value <= 0:
        return
    canvas._apply_node_config(
        nodes, "max_points_per_part", cap_value, _is_loader_caps
    )
    canvas._apply_node_config(nodes, "merge_segments", False, _is_loader_caps)
