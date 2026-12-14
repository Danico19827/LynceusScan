# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Pre-flight advisor math (domain, no Qt).

Runs in the GUI thread before a run starts (once per queue, never blocking)
to size the workload from LAS/LAZ headers alone: total points, bbox area,
expected tile count, and a rough peak working set built from the executor's
per-point estimate times each tile node's ``tile_weight_factor``. The result
is advisory: thresholds and factors are documented heuristics refined with
session telemetry (``session_meta.run_metrics.peak_memory_mb``), not a hard
gate -- the executor's dispatch throttle remains the enforcement layer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from lynceus.processing.crs_metric import (
    CRS_MODE_AUTO_UTM,
    CRS_MODE_CUSTOM,
    CRS_MODE_SOURCE,
    normalize_reproject_mode,
    plan_metric_crs,
    resolve_source_reproject_plan,
)
from lynceus.processing.executor import _BYTES_PER_POINT_EST
from lynceus.processing.point_counts import read_header

#: Default tile side when the run does not override it (matches the engine).
DEFAULT_TILE_SIZE_M = 100.0

#: A cloud above this size (points) is worth the "enable cache for this
#: run" suggestion when enrichment would otherwise restart from scratch.
CACHE_POINTS_THRESHOLD = 80_000_000
#: ...or a chain this long (tile nodes in scope) warrants the same advice.
CACHE_NODE_THRESHOLD = 4

#: Advise opening Performance when the estimated peak reaches this fraction
#: of the configured memory budget: the predictive gate (budget * 0.70)
#: will already throttle, so tighter settings buy headroom.
RAM_ADVICE_RATIO = 0.70

#: Suggest sparse-tile merging when the estimated base tiles reach this
#: count while averaging below the auto floor: thousands of micro-tiles
#: mean file/task/merge overhead dominates the run.
MERGE_TILE_THRESHOLD = 20_000
#: Suggest independent segments when the full mosaic would not fit but a
#: bounded batch would: at least this many segments (fewer is pointless)
#: and at most this many (more is session spam).
SEGMENTS_MIN_COUNT = 2
SEGMENTS_MAX_COUNT = 200
#: Segment point cap targets a mosaic at most this fraction of the budget
#: (same headroom policy as the RAM advice).
SEGMENT_BUDGET_RATIO = 0.50
#: Auto floor targets this many supertiles, bounded both ways so per-task
#: working sets stay comfortable and the suggestion stays sane on small
#: clouds. Deterministic from source size (never ambient RAM) so tilings
#: stay portable across machines.
MERGE_TARGET_SUPERTILES = 3000
MERGE_FLOOR_MIN = 50_000
MERGE_FLOOR_MAX = 2_000_000

#: Full-extent mosaic working set model: float32 cells times working
#: copies (merge + post-process passes). Barriers materialize whole
#: mosaics, so this term — not per-tile math — decides feasibility on
#: wide sparse surveys. Reference 1 m cells (documented assumption in
#: the message); coarser products scale it down quadratically.
MOSAIC_BYTES_PER_CELL = 4.0
MOSAIC_WORKING_COPIES = 3.0
#: Coarsest product resolution the auto-adjust proposes (m): respects the
#: terrain nodes' schema maximum (finer control stays manual).
RESOLUTION_MAX_M = 5.0
#: Raising the memory budget only helps while the need fits in physical
#: RAM with headroom left for the OS/GUI/pool. Beyond that only a
#: coarser resolution (or the windowed engine) helps.
BUDGET_HEADROOM_RATIO = 0.90


def suggested_merge_floor(total_points: int) -> int:
    """Deterministic AUTO floor from source size (~3000 supertiles)."""
    try:
        total = int(total_points)
    except (TypeError, ValueError):
        total = 0
    return max(MERGE_FLOOR_MIN, min(
        MERGE_FLOOR_MAX, max(1, total // MERGE_TARGET_SUPERTILES)))


@dataclass
class Preflight:
    """Advisory sizing for one run (or one queue iteration).

    Everything is an estimate from headers; ``est_peak_bytes`` assumes every
    worker holds one tile of the heaviest in-scope factor at once, which is
    the steady-state ceiling for a tuned pipeline.
    """

    total_points: int
    area_m2: float | None
    tile_count_est: int
    per_tile_points: int
    heaviest_factor: float
    tile_nodes: int
    workers: int
    est_peak_bytes: float
    budget_bytes: float | None
    cache_enabled: bool
    ask_cache: bool
    ask_ram: bool
    merge_floor_suggest: int = 0
    ask_mosaic: bool = False
    mosaic_bytes_est: float = 0.0
    workers_suggest: int = 0
    resolution_suggest: float = 0.0
    ram_budget_suggest: float = 0.0
    segments_cap_suggest: int = 0
    segments_count_est: int = 0
    reproject_from_crs: str = ""
    reproject_to_crs: str = ""
    reproject_reason: str = ""
    reproject_linear_scale: float = 1.0
    reproject_area_scale: float = 1.0
    raw_area_m2: float | None = None
    ask_reproject: bool = False
    reproject_warning: str = ""

    @property
    def has_advice(self) -> bool:
        return (
            self.ask_cache or self.ask_ram or self.merge_floor_suggest > 0
            or self.ask_mosaic or self.segments_cap_suggest > 0
            or self.ask_reproject or bool(self.reproject_warning)
        )


def _bbox_area(bounds: tuple[float, float, float, float] | None) -> float:
    if bounds is None:
        return 0.0
    return max(0.0, float(bounds[2]) - float(bounds[0])) * max(
        0.0, float(bounds[3]) - float(bounds[1])
    )


def _summarize_sources(
    source_files: list[str],
    *,
    reproject_mode: str = CRS_MODE_AUTO_UTM,
    target_crs: str = "",
) -> dict:
    """Summarize total points, true metric area, and reprojection advice."""
    norm_mode = normalize_reproject_mode(reproject_mode)
    custom = str(target_crs or "").strip()
    total_points = 0
    metric_boxes: list[tuple[str, tuple[float, float, float, float]]] = []
    raw_min_x = raw_min_y = float("inf")
    raw_max_x = raw_max_y = float("-inf")
    any_raw = False
    reproj_from = ""
    reproj_to = ""
    reproj_reason = ""
    reproj_lin = 1.0
    reproj_area = 1.0
    ask_reproject = False
    reproj_warn = ""

    for path in source_files:
        header = read_header(path)
        if header is None:
            continue
        total_points += int(header["point_count"])
        raw_linear_bounds = header.get("bounds")
        if raw_linear_bounds is not None:
            any_raw = True
            raw_min_x = min(raw_min_x, float(raw_linear_bounds[0]))
            raw_min_y = min(raw_min_y, float(raw_linear_bounds[1]))
            raw_max_x = max(raw_max_x, float(raw_linear_bounds[2]))
            raw_max_y = max(raw_max_y, float(raw_linear_bounds[3]))

        crs_wkt = str(header.get("crs_wkt") or "").strip()
        crs_epsg = header.get("crs_epsg")
        crs_text = crs_wkt or (f"EPSG:{int(crs_epsg)}" if crs_epsg is not None else "")

        plan = None
        if norm_mode != CRS_MODE_SOURCE and (
            crs_text or norm_mode == CRS_MODE_CUSTOM or int(header.get("vlr_count") or 0) > 0
        ):
            if crs_text:
                plan = plan_metric_crs(
                    crs_text,
                    header.get("raw_bounds"),
                    mode=norm_mode,
                    custom_crs=custom,
                    strict=False,
                )
            else:
                plan = resolve_source_reproject_plan(
                    path, mode=norm_mode, custom_crs=custom, strict=False
                )

        if plan is not None and plan.active and plan.target_bounds is not None:
            metric_boxes.append((plan.target_crs, plan.target_bounds))
            if not reproj_to:
                reproj_from = plan.source_crs
                reproj_to = plan.target_crs
                reproj_reason = plan.reason
                reproj_lin = float(plan.linear_scale)
                reproj_area = float(plan.area_scale)
                if norm_mode == CRS_MODE_AUTO_UTM:
                    ask_reproject = True
        else:
            if raw_linear_bounds is not None:
                metric_boxes.append(("", raw_linear_bounds))
            if (
                plan is not None
                and norm_mode == CRS_MODE_AUTO_UTM
                and plan.reason in ("multi_zone", "polar")
                and not reproj_to
                and not reproj_warn
            ):
                reproj_from = plan.source_crs
                reproj_reason = plan.reason
                reproj_lin = float(plan.linear_scale)
                reproj_area = float(plan.area_scale)
                reproj_warn = plan.reason

    raw_area_m2 = (
        float((raw_max_x - raw_min_x) * (raw_max_y - raw_min_y))
        if (any_raw and raw_max_x > raw_min_x and raw_max_y > raw_min_y)
        else None
    )
    area_m2: float | None = None
    if metric_boxes:
        distinct_crss = {crs for crs, _ in metric_boxes}
        if len(distinct_crss) <= 1:
            if len(metric_boxes) == 1:
                val = _bbox_area(metric_boxes[0][1])
                area_m2 = float(val) if val > 0.0 else None
            else:
                try:
                    import shapely

                    geoms = [
                        shapely.box(b[0], b[1], b[2], b[3])
                        for _, b in metric_boxes
                        if b[2] > b[0] and b[3] > b[1]
                    ]
                    if geoms:
                        val = float(shapely.unary_union(geoms).area)
                        area_m2 = val if val > 0.0 else None
                except Exception:
                    summed = sum(_bbox_area(b) for _, b in metric_boxes)
                    if summed > 0.0:
                        area_m2 = float(summed)
        else:
            summed = sum(_bbox_area(b) for _, b in metric_boxes)
            if summed > 0.0:
                area_m2 = float(summed)

    return {
        "total_points": total_points,
        "area_m2": area_m2,
        "raw_area_m2": raw_area_m2,
        "reproject_from_crs": reproj_from,
        "reproject_to_crs": reproj_to,
        "reproject_reason": reproj_reason,
        "reproject_linear_scale": reproj_lin,
        "reproject_area_scale": reproj_area,
        "ask_reproject": ask_reproject,
        "reproject_warning": reproj_warn,
    }


def build_preflight(
    source_files: list[str],
    tile_factors: list[float],
    *,
    workers: int,
    tile_size_m: float = DEFAULT_TILE_SIZE_M,
    budget_bytes: float | None = None,
    cache_enabled: bool = False,
    merge_enabled: bool = False,
    has_mosaic: bool = False,
    total_ram_bytes: float | None = None,
    seg_cap: int = 0,
    segment_independent: bool = False,
    adaptive: bool = False,
    reproject_mode: str = CRS_MODE_AUTO_UTM,
    target_crs: str = "",
) -> Preflight | None:
    """Size a run from header data; ``None`` when nothing is readable.

    ``tile_factors`` are the ``tile_weight_factor`` values of every tile node
    in scope (1.0 for undeclared). ``budget_bytes`` is the Performance memory
    preference. Unreadable sources only shrink the estimate -- the advisor
    must never block a run, so an unreadable file yields ``None`` advice.
    ``merge_enabled`` silences the sparse-merge suggestion when the loader
    already fuses (suggest-only by design: tiling knobs live in the
    project, never as phantom per-run overrides). ``has_mosaic`` flags a
    raster-mosaic barrier in scope so the whole-grid working set (which
    per-tile math cannot see) is sized too. ``total_ram_bytes`` lets the
    mosaic advice prefer raising the budget (quality preserved) when the
    need fits in physical RAM, falling back to coarser resolution only
    when no setting could fit it. ``segment_independent`` silences the
    independent-segments suggestion when the loader already runs that
    way; ``seg_cap`` carries the configured batch cap (0 = unset) so the
    suggestion only fires when batching would actually change shape.
    """
    if not source_files:
        return None
    summary = _summarize_sources(
        source_files, reproject_mode=reproject_mode, target_crs=target_crs
    )
    total_points = summary["total_points"]
    area = summary["area_m2"]
    if total_points <= 0:
        return None
    tile_size = max(1.0, float(tile_size_m))
    tile_count = 1
    if area is not None:
        tile_count = max(1, int(math.ceil(area / (tile_size * tile_size))))
    per_tile = max(1, int(math.ceil(total_points / max(1, tile_count))))
    heaviest = 1.0
    if tile_factors:
        values = []
        for f in tile_factors:
            try:
                values.append(float(f))
            except (TypeError, ValueError):
                values.append(0.0)
        heaviest = max([1.0] + [v for v in values if v > 0.0])
    ask_cache = (
        not cache_enabled
        and (total_points >= CACHE_POINTS_THRESHOLD or len(tile_factors) >= CACHE_NODE_THRESHOLD)
    )
    merge_floor_suggest = 0
    if (
        not merge_enabled
        and tile_count >= MERGE_TILE_THRESHOLD
        and per_tile < suggested_merge_floor(total_points)
    ):
        merge_floor_suggest = suggested_merge_floor(total_points)
    # Size for the recommended configuration: with a suggested merge the
    # fused tiles (not the micro-tile average) drive per-worker peaks.
    per_tile_eff = max(per_tile, merge_floor_suggest)
    est_peak = float(workers) * per_tile_eff * _BYTES_PER_POINT_EST * heaviest
    try:
        budget = float(budget_bytes) if budget_bytes is not None else 0.0
    except (TypeError, ValueError):
        budget = 0.0
    per_worker = max(1, int(per_tile_eff * _BYTES_PER_POINT_EST * heaviest))
    if adaptive:
        # Adaptive AIMD scales workers dynamically: only warn when a single tile
        # already approaches the effective RAM budget.
        ask_ram = bool(budget > 0.0 and per_worker >= RAM_ADVICE_RATIO * budget)
        workers_suggest = 0
    else:
        ask_ram = bool(budget > 0.0 and est_peak >= RAM_ADVICE_RATIO * budget)
        workers_suggest = 0
        if ask_ram and budget > 0.0:
            workers_suggest = max(1, int(budget * RAM_ADVICE_RATIO // per_worker))
            if workers_suggest >= max(1, int(workers or 1)):
                workers_suggest = 0
    ask_mosaic = False
    mosaic_bytes_est = 0.0
    resolution_suggest = 0.0
    ram_budget_suggest = 0.0
    if has_mosaic and area is not None and budget > 0.0:
        mosaic_bytes_est = (
            float(area) * MOSAIC_BYTES_PER_CELL * MOSAIC_WORKING_COPIES)
        if mosaic_bytes_est >= RAM_ADVICE_RATIO * budget:
            ask_mosaic = True
            need = mosaic_bytes_est / RAM_ADVICE_RATIO
            try:
                total_ram = float(total_ram_bytes) if (
                    total_ram_bytes is not None) else 0.0
            except (TypeError, ValueError):
                total_ram = 0.0
            if total_ram > 0.0 and need <= BUDGET_HEADROOM_RATIO * total_ram:
                # Fits in the machine: raise the budget (bytes, rounded
                # up to GiB), keep full resolution.
                ram_budget_suggest = (
                    math.ceil(need / 1024 ** 3) * 1024 ** 3)
            else:
                res = 1.0
                est = mosaic_bytes_est
                while est >= RAM_ADVICE_RATIO * budget and res < RESOLUTION_MAX_M:
                    res *= 2.0
                    est /= 4.0
                resolution_suggest = min(res, RESOLUTION_MAX_M)
    segments_cap_suggest = 0
    segments_count = 0
    if (
        not segment_independent
        and has_mosaic
        and area is not None
        and budget > 0.0
        and mosaic_bytes_est >= RAM_ADVICE_RATIO * budget
    ):
        # The full mosaic would not fit: size per-segment batches from
        # headers so each segment mosaic stays within headroom. A
        # configured cap that already fits is kept as-is.
        try:
            density = total_points / float(area)
        except (ArithmeticError, TypeError, ValueError):
            density = 0.0
        if density > 0.0:
            def _seg_fits(cap_value: int) -> bool:
                cells = cap_value / density
                return (
                    cells * MOSAIC_BYTES_PER_CELL * MOSAIC_WORKING_COPIES
                    <= SEGMENT_BUDGET_RATIO * budget
                )

            try:
                configured = int(seg_cap or 0)
            except (TypeError, ValueError):
                configured = 0
            if configured > 0 and _seg_fits(configured):
                candidate = configured
            else:
                candidate = int(
                    SEGMENT_BUDGET_RATIO * budget
                    / (MOSAIC_BYTES_PER_CELL * MOSAIC_WORKING_COPIES)
                    * density
                )
            if candidate > 0:
                n_seg = int(math.ceil(total_points / candidate))
                if SEGMENTS_MIN_COUNT <= n_seg <= SEGMENTS_MAX_COUNT:
                    segments_cap_suggest = int(candidate)
                    segments_count = int(n_seg)
    return Preflight(
        total_points=total_points,
        area_m2=area,
        tile_count_est=tile_count,
        per_tile_points=per_tile,
        heaviest_factor=heaviest,
        tile_nodes=len(tile_factors),
        workers=max(1, int(workers or 1)),
        est_peak_bytes=est_peak,
        budget_bytes=budget_bytes,
        cache_enabled=cache_enabled,
        ask_cache=ask_cache,
        ask_ram=ask_ram,
        merge_floor_suggest=merge_floor_suggest,
        ask_mosaic=ask_mosaic,
        mosaic_bytes_est=mosaic_bytes_est,
        workers_suggest=workers_suggest,
        resolution_suggest=resolution_suggest,
        ram_budget_suggest=ram_budget_suggest,
        segments_cap_suggest=segments_cap_suggest,
        segments_count_est=(
            segments_count if segments_cap_suggest > 0 else 0),
        reproject_from_crs=summary["reproject_from_crs"],
        reproject_to_crs=summary["reproject_to_crs"],
        reproject_reason=summary["reproject_reason"],
        reproject_linear_scale=summary["reproject_linear_scale"],
        reproject_area_scale=summary["reproject_area_scale"],
        raw_area_m2=summary["raw_area_m2"],
        ask_reproject=summary["ask_reproject"],
        reproject_warning=summary["reproject_warning"],
    )


_WINDOWED_GRID_NODES = frozenset({
    "lynceus.nodes.lidar.analysis.canopy_penetration",
    "lynceus.nodes.lidar.analysis.flightline_coverage",
    "lynceus.nodes.lidar.analysis.intensity_ortho",
    "lynceus.nodes.lidar.analysis.point_density",
    "lynceus.nodes.lidar.terrain.generate_dsm",
    "lynceus.nodes.lidar.terrain.generate_dtm",
    "lynceus.nodes.lidar.terrain.classify_ground_atin",
    "lynceus.nodes.lidar.terrain.classify_ground_csf",
    "lynceus.nodes.lidar.terrain.classify_ground_mcc",
    "lynceus.nodes.lidar.terrain.classify_ground_pmf",
    "lynceus.nodes.lidar.terrain.classify_ground_smrf",
})


def _schema_param_defaults(schema: dict | None) -> dict[str, object]:
    """Flatten config_schema param defaults into a plain {key: default} map."""
    defaults: dict[str, object] = {}
    if not isinstance(schema, dict):
        return defaults
    for key, spec in schema.items():
        if key == "groups" and isinstance(spec, (list, tuple)):
            for group in spec:
                if not isinstance(group, dict):
                    continue
                for param in group.get("params") or ():
                    if isinstance(param, dict) and param.get("key"):
                        defaults[str(param["key"])] = param.get("default")
        elif isinstance(spec, dict) and "default" in spec:
            defaults[str(key)] = spec.get("default")
    return defaults


def _resolve_grid_param(caps: dict, cfg: dict | None) -> tuple[str, float]:
    """Return active (param_name, resolution_m) for a grid-allocating node."""
    keys = tuple(caps.get("grid_resolution_keys") or ("resolution", "cell_size"))
    cfg_map = cfg if isinstance(cfg, dict) else {}
    defaults = _schema_param_defaults(caps.get("config_schema"))
    for source in (cfg_map, defaults):
        for key in keys:
            raw = source.get(key)
            if raw is None:
                continue
            try:
                val = float(raw)
            except (TypeError, ValueError):
                continue
            if math.isfinite(val) and val > 0.0:
                return str(key), val
    fallback = str(keys[0]) if keys else "resolution"
    return fallback, 1.0


def check_tile_grid_budgets(
    nodes,
    configs: dict[str, dict] | None = None,
    *,
    tile_size_m: float = DEFAULT_TILE_SIZE_M,
    workers: int = 1,
    budget_bytes: int | None = None,
    node_caps_fn=None,
) -> list[dict]:
    """Inspect graph nodes before dispatch for per-worker tile grid RAM overruns.

    Returns a list of finding dicts for every node whose worst-case single-tile
    grid allocation (at the resolved resolution and ``tile_size_m``) exceeds the
    configured per-worker grid budget. Each finding identifies the culprit node,
    offending resolution parameter, computed sizing, actionable suggestions, and
    whether the node has windowed/sub-block execution support.
    """
    from lynceus.processing.raster.budget import (
        DEFAULT_RASTER_GRID_BUDGET_BYTES,
        _format_grid_budget_suggestions,
    )

    try:
        tile_side = float(tile_size_m or 0.0)
    except (TypeError, ValueError):
        tile_side = 0.0
    if not math.isfinite(tile_side) or tile_side <= 0.0:
        return []

    worker_count = max(1, int(workers or 1))
    effective_budget = (
        max(1, int(budget_bytes) // worker_count)
        if budget_bytes is not None and int(budget_bytes) > 0
        else DEFAULT_RASTER_GRID_BUDGET_BYTES
    )
    cfgs = configs or {}

    if isinstance(nodes, dict):
        items = list(nodes.items())
    else:
        items = [
            (n[0], n[1]) if isinstance(n, (tuple, list)) and len(n) >= 2 else (n, n)
            for n in (nodes or ())
        ]

    if node_caps_fn is None:
        from lynceus.plugins.registry import manager
        from lynceus.processing.steps import effective_node_caps
    else:
        manager = None
        effective_node_caps = None

    findings: list[dict] = []
    for iid, raw_mid in items:
        mid = (
            (manager.resolve_node_id(raw_mid) or raw_mid)
            if manager is not None
            else str(raw_mid)
        )
        cfg = cfgs.get(iid) or {}
        if node_caps_fn is not None:
            caps = node_caps_fn(iid, mid, cfg) or {}
        else:
            caps = effective_node_caps(mid, cfg) or {}

        try:
            grid_bpc = float(caps.get("grid_bytes_per_cell") or 0.0)
        except (TypeError, ValueError):
            grid_bpc = 0.0
        if grid_bpc <= 0.0:
            continue

        param_name, resolution_m = _resolve_grid_param(caps, cfg)
        cells = max(1, math.ceil(tile_side / resolution_m) + 1)
        estimated_bytes = int(cells * cells * grid_bpc)
        if estimated_bytes <= effective_budget:
            continue

        windowed_supported = bool(caps.get("windowed_tile_grid")) or (
            mid in _WINDOWED_GRID_NODES
        )
        suggestions = _format_grid_budget_suggestions(
            estimated_bytes,
            effective_budget,
            resolution_m=resolution_m,
            param_name=param_name,
            tile_size_m=tile_side,
            workers=worker_count,
        )
        mode_note = (
            "Windowed execution supported (will strip-split at runtime)."
            if windowed_supported
            else "No windowed fallback available for this node."
        )
        findings.append({
            "iid": iid,
            "node_id": mid,
            "param_name": param_name,
            "resolution_m": resolution_m,
            "tile_size_m": tile_side,
            "rows": cells,
            "cols": cells,
            "estimated_bytes": estimated_bytes,
            "budget_bytes": effective_budget,
            "windowed_supported": windowed_supported,
            "suggestions": suggestions,
            "message": (
                f"Node {mid} ({iid}): tile grid at {param_name}={resolution_m:g} m "
                f"({cells:,} x {cells:,} cells, tile_size_m={tile_side:g} m) "
                f"would require {estimated_bytes // (1024 ** 2):,} MiB, above the "
                f"per-worker grid budget ({effective_budget // (1024 ** 2):,} MiB). "
                f"{mode_note} {suggestions}"
            ),
        })
    return findings