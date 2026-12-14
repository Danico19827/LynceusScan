# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Pipeline orchestration, session management, and execution control.

This module is Qt-free. It receives the typed node graph and source paths,
then reports events through callbacks invoked by the worker thread. The canvas
adapts those callbacks to queued Qt signals.

Responsibilities:
- complete execution: tiling followed by the per-tile DAG
- cancellation, pause, and resume
- session persistence for tiles, completed nodes, and barrier outputs
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
import threading
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any, NamedTuple

from lynceus.nodes.ports import can_connect_port, get_display_name, port_metadata
from lynceus.nodes._variants import resolved_ports
from lynceus.plugins.registry import manager
from lynceus.processing import controller_batches as _batches
from lynceus.processing.controller_batches import _DeferredPlan
from lynceus.processing import controller_finalize as _finalize
from lynceus.processing.controller_finalize import _FinalizeResult
from lynceus.processing import controller_reuse as _reuse
from lynceus.processing import controller_sources as _sources
from lynceus.processing import controller_tiling as _tiling
from lynceus.processing.controller_tiling import (
    _legacy_cache_matches,
    _tiling_param_tag,
)
from lynceus.processing import controller_vrt as _vrt
from lynceus.processing.controller_vrt import (
    _segment_raster_groups as _segment_raster_groups,
)
from lynceus.processing import controller_telemetry as _telemetry
from lynceus.processing import preflight as _preflight
from lynceus.processing.acceleration import (
    VALID_BACKENDS,
    VALID_MODES,
    resolve_acceleration,
)
from lynceus.processing.controller_reuse import (
    _module_source_files as _module_source_files,
    _noop_barrier,
)
from lynceus.processing.controller_telemetry import (
    _failure_reason,
    _tiling_message as _tiling_message,
)
from lynceus.processing.executor import (
    create_pool,
    default_workers,
    run_dag,
)
from lynceus.processing import provenance as prov
from lynceus.processing.raster import RASTER_CELL_SIZE
from lynceus.processing.steps import (
    _resolve_tile_domains,
    build_ctx,
    build_dag,
    compile_pipeline,
    discover_node_capabilities,
    effective_node_caps,
)
from lynceus.processing.tiler import LiDARTiler, default_memory_budget_bytes

logger = logging.getLogger(__name__)






def default_output_root() -> Path:
    """Return the absolute, CWD-independent session root.

    The panel, the controller and session deletion must agree on a single
    location even when the app is launched from a different working directory;
    a CWD-relative ``output`` made sessions silently unreachable across
    launches (no reuse) and let the panel "delete" a folder that was really a
    different one under Explorer. Anchor it to the package root.

    Frozen (installer) builds anchor it to the non-roaming user data dir
    instead: sessions must never land inside the install dir (read-only
    under Program Files, wiped on update, and left behind on uninstall).
    """
    import sys

    if getattr(sys, "frozen", False):
        from lynceus.plugins.store import local_data_root

        return local_data_root() / "output"
    return Path(__file__).resolve().parents[2] / "output"


def resolve_output_root(custom_root: str = "") -> Path:
    """Active output root: the configured one (item 43) or the default.

    ``custom_root`` mirrors the ``OUTPUT_ROOT_KEY`` QSettings value (the
    Preferences > General > Output folder): a non-empty absolute path wins;
    a relative one becomes a subfolder of the default root; an empty string
    keeps ``default_output_root()``. ``~`` is expanded. Existing sessions
    are never migrated: switching the root only redirects future runs, so
    old sessions remain reachable on their original disk location.
    """
    custom = (custom_root or "").strip()
    if custom:
        path = Path(custom).expanduser()
        if not path.is_absolute():
            path = default_output_root() / path
        return path
    return default_output_root()






def _safe_dir_name(name: str) -> str:
    """Build a filesystem-safe directory name from a source filename.

    Separators and invalid characters are replaced while preserving readable
    names, for example ``My File (1).laz -> my_file_1``.
    """
    name = os.path.splitext(name)[0]  # noqa: PTH122  # session slug is serialized
    cleaned = re.sub(r"[^A-Za-z0-9_.\-]+", "_", name)
    cleaned = re.sub(r"_{2,}", "_", cleaned).strip("._")
    return cleaned.lower() or "source"


class PipelineCallbacks:
    """Optional callbacks invoked from the worker thread.

    ``on_message(text, kind)`` reports progress, state, warnings, or errors.
    ``kind`` is one of ``info``, ``action``, ``success``, ``warning``, or
    ``error``. Other callbacks report node status, tile counts, completion,
    progress, cancellation, per-segment starts/outputs and the final
    consolidated outputs. ``on_run_closed`` fires once the pool is torn
    down after the run (post-cleanup): chained drivers (file queues) must
    start the next run from there, never from ``on_finished`` (the old
    pool is still alive until cleanup joins it). ``on_barrier_outputs``
    publishes each barrier payload at completion (incremental gallery);
    ``on_barrier_started`` announces a barrier dispatch (phase chip).
    ``on_qgis_project`` reports the session project path once the post-run
    sweep and QGIS export finish.
    """

    def __init__(
        self,
        on_message: Callable[[str, str], None] | None = None,
        on_node_status: Callable[[str, str], None] | None = None,
        on_tile_count: Callable[[int], None] | None = None,
        on_finished: Callable[[dict, list, int, list, dict], None] | None = None,
        on_progress: Callable[[int, int], None] | None = None,
        on_cancelled: Callable[[], None] | None = None,
        on_segment_started: Callable[[int, int, int], None] | None = None,
        on_segment_outputs: Callable[[int, int, dict], None] | None = None,
        on_consolidated_outputs: Callable[[dict], None] | None = None,
        on_run_closed: Callable[[], None] | None = None,
        on_barrier_outputs: Callable[[str, dict], None] | None = None,
        on_barrier_started: Callable[[str], None] | None = None,
        on_qgis_project: Callable[[str], None] | None = None,
        on_download_progress: Callable[[str], None] | None = None,
    ):
        self.on_message = on_message
        self.on_node_status = on_node_status
        self.on_tile_count = on_tile_count
        self.on_cancelled = on_cancelled
        self.on_finished = on_finished
        self.on_progress = on_progress
        self.on_segment_started = on_segment_started
        self.on_segment_outputs = on_segment_outputs
        self.on_consolidated_outputs = on_consolidated_outputs
        self.on_run_closed = on_run_closed
        self.on_barrier_outputs = on_barrier_outputs
        self.on_barrier_started = on_barrier_started
        self.on_qgis_project = on_qgis_project
        self.on_download_progress = on_download_progress



class _RunPrep(NamedTuple):
    """Return container for the run preparation and gates phase."""

    iids: list[str]
    edges: list
    configs: dict
    source_paths: dict
    tiling_plan: dict[str, dict]
    tiling_triggers: list


class _SessionPlan(NamedTuple):
    """Return container for the session/batch planning phase."""

    session_dir: Path
    segments: list[list[dict]] | None
    batches: list[tuple[Path, list[dict]]]


class _SourceTiling(NamedTuple):
    """Return container for the P1 source-tiling phase."""

    session_root: Path
    source_fps: dict[str, str]
    tiles_dir: Path | None
    tiling: Any
    tiles: list[dict]
    session_crs: str | None


class _BatchOutcome(NamedTuple):
    """Return container for the P5 batch loop."""

    outputs: dict
    tile_results: list
    failed: int
    run_metrics: dict
    cancelled: bool
    segment_output_payloads: list[dict]
    batch_verdicts: list
    run_failed_nodes: dict


class PipelineController:
    """Qt-free pipeline orchestrator. Construct it on the GUI thread."""

    _CANCEL_POOL_JOIN_TIMEOUT = 3.0

    def __init__(self):
        self._pool = None
        self._worker_thread: threading.Thread | None = None
        self._state = "idle"  # idle | running | paused | cancelling
        self._cancel = threading.Event()
        self._pause = threading.Event()
        self._pause.set()
        # Optional gate called from the WORKER thread for each module id;
        # must NOT touch Qt. Returns None to allow, else the reason text.
        self.eula_checker: Callable[[str], str | None] | None = None

        self._session_dir: Path | None = None
        self._session_state: dict = {}
        self._tiles_seen = 0
        # Instance ID to module ID for the active run/session.
        self._modules: dict[str, str] = {}

        # Progress state for the active DAG.
        self._last_tasks = []
        self._node_task_total: dict[str, int] = {}
        self._node_task_done: dict[str, int] = {}
        self._stage_total: dict[str, int] = {}
        self._stage_done: dict[str, int] = {}
        self._node_failed: set[str] = set()
        # Metrics from the most recent run.
        self._run_start_iso: str = ""
        self.last_metrics: dict = {}
        # QGIS project generated after the latest run's sweep (best-effort).
        self.qgis_project: Path | None = None

        # Nodes reused in the active run from previous-session artifacts.
        self._reused_iids: set[str] = set()
        self._reused_outputs: dict[str, dict] = {}
        self._reused_tiles: set[str] = set()
        self._reused_barriers: set[str] = set()
        self._reused_prev: dict[str, tuple] = {}
        # Source tag of each node's tiling domain (bundle attribution).
        self._instance_tags: dict[str, str] = {}
        self._run_intermediate_ext: str = "laz"
        self._run_max_workers: int | None = None
        self._run_tiles_tmp: Path | None = None
        self._run_memory_budget_bytes: int | None = None
        self._run_operator: dict | None = None
        # Public policy for the future UI toggle: auto | on | off.
        self.acceleration_mode = "auto"
        self.acceleration_backend = "auto"
        self.acceleration_device_id = ""
        self._acceleration = resolve_acceleration(
            self.acceleration_mode,
            self.acceleration_backend,
            self.acceleration_device_id,
        )

    # ------------------------------------------------------------------
    # Public API (GUI thread).
    # ------------------------------------------------------------------

    @property
    def state(self) -> str:
        return self._state

    @property
    def session_dir(self) -> Path | None:
        return self._session_dir

    @property
    def session_state(self) -> dict:
        return self._session_state

    def set_acceleration_mode(self, mode: str) -> None:
        """Set the optional numerical acceleration policy for the next run."""
        if mode not in VALID_MODES:
            raise ValueError("acceleration mode must be 'auto', 'on' or 'off'")
        self.acceleration_mode = mode

    def set_acceleration_backend(
        self, backend: str = "auto", device_id: str = ""
    ) -> None:
        """Select a backend/device for the next run (Preferences UI)."""
        if backend not in VALID_BACKENDS:
            raise ValueError(
                "acceleration backend must be auto, cpu, cuda, opencl or directml"
            )
        self.acceleration_backend = backend
        self.acceleration_device_id = device_id or ""

    def run(
        self,
        nodes: list,
        edges: list,
        source_paths: dict[str, str],
        cb: PipelineCallbacks,
        session_root=None,
        configs: dict | None = None,
        max_workers: int | None = None,
        memory_budget_bytes: int | None = None,
        operator: dict | None = None,
        keep_intermediates: bool = True,
        file_overrides: dict[str, str] | None = None,
        project_name: str = "",
        project_path: str = "",
    ) -> None:
        """Start a complete pipeline run in a background worker.

        ``nodes`` contains ``(instance_id, module_id)`` pairs. ``source_paths``
        maps every LiDAR loader instance to its file; an empty mapping denotes
        a barrier-only graph. ``configs`` contains per-instance overrides, and
        ``session_root`` selects the parent directory for this run.
        ``max_workers``/``memory_budget_bytes`` are performance preferences
        (Preferences > Performance): they never enter node fingerprints.
        ``operator`` (``{"name", "org"}``) is embedded in provenance sidecars
        and salts fingerprints (attribution changes recompute).
        ``keep_intermediates`` (Preferences, default on) keeps per-tile
        intermediates and the shared tile cache so identical re-runs reuse
        previous sessions. Off: the session keeps only final products and
        every run re-tiles and recomputes from scratch. The flag never
        enters fingerprints (it changes which files remain, not bytes).
        ``file_overrides`` maps one file-backed instance to the file THIS
        run uses (file queues, ``--source``): loader files replace their
        ``source_paths`` entry, product-input files their config key. The
        caller's mappings are never mutated; the overridden file seeds
        fingerprints like a picked one.
        """
        self._run_max_workers = max_workers
        self._run_memory_budget_bytes = memory_budget_bytes
        self._run_project_name = str(project_name or "").strip()
        self._run_project_path = str(project_path or "").strip()
        self._run_operator = operator
        self._run_keep_intermediates = bool(keep_intermediates)
        self._begin_run()
        self._worker_thread = threading.Thread(
            target=self._run_worker,
            args=(
                nodes, edges, source_paths, cb, session_root, configs,
                max_workers, memory_budget_bytes, keep_intermediates,
                dict(file_overrides or {}),
            ),
            daemon=True,
        )
        self._worker_thread.start()

    def shutdown(self, timeout: float = 5.0) -> None:
        """Cancel any active run and drain the worker pool before process exit."""
        if self._state in ("running", "paused"):
            self.cancel()
        thread = self._worker_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        pool = self._pool
        if pool is not None:
            try:
                pool.terminate()
                pool.join()
            except Exception:
                pass
            self._pool = None

    def cancel(self) -> None:
        if self._state not in ("running", "paused"):
            return
        self._state = "cancelling"
        self._cancel.set()
        self._pause.set()  # Release a paused worker.

    def pause(self) -> None:
        if self._state != "running":
            return
        self._state = "paused"
        self._pause.clear()

    def resume(self) -> None:
        if self._state != "paused":
            return
        self._state = "running"
        self._pause.set()

    # ------------------------------------------------------------------
    # Startup / cleanup
    # ------------------------------------------------------------------

    def _begin_run(self) -> None:
        self._state = "running"
        self._cancel.clear()
        self.qgis_project = None
        self._run_main_session_dir = None
        self._pause.set()
        self._run_start_iso = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
        self._tilings = {}
        self._run_flag_counts = {}
        self._run_density_counts = {}

    def _close_pool(self, pool, *, cancelling: bool) -> None:
        if pool is None:
            return
        if cancelling:
            try:
                pool.close()
            except Exception:
                pass
            joiner = threading.Thread(target=pool.join, daemon=True)
            joiner.start()
            joiner.join(timeout=self._CANCEL_POOL_JOIN_TIMEOUT)
            if joiner.is_alive():
                logger.warning(
                    "Worker pool did not drain within %.1fs after cancel; "
                    "terminating workers",
                    self._CANCEL_POOL_JOIN_TIMEOUT,
                )
                try:
                    pool.terminate()
                    pool.join()
                except Exception:
                    logger.debug("Pool terminate/join failed", exc_info=True)
                joiner.join(timeout=1.0)
            return
        pool.close()
        pool.join()

    def _cleanup(self, cb: PipelineCallbacks) -> None:
        cancelling = self._state == "cancelling" or self._cancel.is_set()
        pool = self._pool
        self._pool = None
        if pool is not None:
            self._close_pool(pool, cancelling=cancelling)
        self._cancel.clear()
        self._pause.set()
        if self._state == "cancelling":
            self._state = "idle"
            if cb.on_message:
                cb.on_message("Pipeline cancelled", "success")
            if cb.on_cancelled:
                cb.on_cancelled()
        else:
            self._state = "idle"
        # The pool is joined above: chained drivers may start the next run.
        if cb.on_run_closed is not None:
            try:
                cb.on_run_closed()
            except Exception:
                logger.warning("on_run_closed callback failed", exc_info=True)

    def _module_label(self, iid: str) -> str:
        """Return a readable instance label using the module short name."""
        return self._modules.get(iid, iid).rsplit(".", 1)[-1]

    def _node_display_name(self, iid: str) -> str:
        """Return NODE_NAME with a module-name fallback."""
        module_id = self._modules.get(iid, iid)
        try:
            info = manager.node_info(module_id)
            if info is not None and info.name:
                return info.name
        except Exception as exc:
            logger.debug("node_info lookup failed for %s: %s", module_id, exc)
        return self._module_label(iid)

    def _record_run_abort(
        self, exc: BaseException, cb: PipelineCallbacks | None = None
    ) -> str:
        """Record an escaping run exception as node failures (F0).

        Per-task failures persist through the batch epilogue, but an
        exception escaping ``_run_batch`` (or the batch loop) skips it:
        without this, the session stays ``"running"`` on disk with no
        reason. Pending nodes fail with ``run aborted: ...`` and the
        state/meta/results files persist best-effort. Returns the reason.
        """
        reason = _failure_reason(exc)
        if not hasattr(self, "_node_failed"):
            self._node_failed = set()
        if not hasattr(self, "_node_failures"):
            self._node_failures = {}
        for iid in list(getattr(self, "_node_task_total", {}) or {}):
            if iid not in self._node_failed:
                self._node_failed.add(iid)
                self._node_failures.setdefault(
                    iid, f"run aborted: {reason}"
                )
                if cb is not None and cb.on_node_status:
                    cb.on_node_status(iid, "error")
        if not hasattr(self, "_session_state") or not isinstance(
            self._session_state, dict
        ):
            self._session_state = {}
        try:
            self._session_state["failed_nodes"] = sorted(self._node_failed)
            self._session_state["failure_reasons"] = dict(
                self._node_failures)
            self._session_state["pipeline_status"] = "failed"
            self._save_session_state()
            self._update_session_meta("failed")
            self._write_results([])
        except Exception:
            logger.warning("Abort record persistence failed", exc_info=True)
        return reason

    # ------------------------------------------------------------------
    # Session management.
    # ------------------------------------------------------------------

    def _new_session_dir(self, session_root=None) -> Path:
        base = Path(session_root) if session_root else default_output_root()
        return base / datetime.now().strftime("%Y%m%d_%H%M%S")

    def _session_root_name(self, trigger_iids, source_paths) -> str:
        """Return a stable session root name for the run sources.

        Single-source runs retain the readable filename for cache compatibility.
        Multi-source runs use stable source tags: ``multi_<tag1>_<tag2>``.
        """
        if len(trigger_iids) == 1:
            return _safe_dir_name(Path(source_paths[trigger_iids[0]]).name)
        tags = []
        for iid in trigger_iids:
            fp = self._source_fingerprint(source_paths[iid])
            tags.append(hashlib.sha1(fp.encode()).hexdigest()[:8])
        return "multi_" + "_".join(tags)

    # ------------------------------------------------------------------
    # Session cache: per-run artifacts and cross-session reuse.
    #
    # Each run writes to its own artifact directory. Node fingerprints include
    # upstream fingerprints, so unchanged products can be hard-linked from a
    # previous session without overwriting either run.
    #
    # Tiled source data is shared through cache/tiles/<src_fp>/ while unchanged.
    # ------------------------------------------------------------------

    _source_fingerprint = staticmethod(_reuse._source_fingerprint)

    def _choose_intermediate_format(self, source_paths: dict | None) -> str:
        """Resolve the intermediate point-cloud extension for this run (P2a)."""
        from lynceus.processing.stream_format import (
            choose_intermediate_format,
            format_enabled,
        )

        override = format_enabled()
        if override:
            logger.info(f"[Controller] Intermediate format forced to '{override}'")
            return override
        total_points = 0
        import laspy

        for _iid, path in (source_paths or {}).items():
            if not path:
                continue
            try:
                with laspy.open(str(path)) as reader:
                    total_points += int(reader.header.point_count)
            except Exception:
                continue
        fmt = choose_intermediate_format(total_points=total_points)
        logger.info(
            f"[Controller] Intermediate format '{fmt}' "
            f"({total_points:,} source points)"
        )
        return fmt

    def _cache_root(self, session_root=None) -> Path:
        base = Path(session_root) if session_root else default_output_root()
        return base / "cache"

    def _run_tiles_dir_for(
        self,
        session_root,
        source_fp: str,
        fmt: str = "laz",
        tiling_plan: dict | None = None,
    ) -> Path:
        """Per-source tile directory for this run.

        With intermediates kept, tiles live in the shared ``cache/tiles/``
        tree so identical re-runs skip re-tiling. Otherwise they go to a
        per-run temp dir (deleted by the end-of-run sweep, always): every
        run re-tiles from the source, and no tile cache accumulates.
        """
        if getattr(self, "_run_keep_intermediates", True):
            tiles_dir = self._tiles_dir(session_root, source_fp, fmt, tiling_plan)
        else:
            if self._run_tiles_tmp is None:
                base = (
                    Path(session_root)
                    if session_root
                    else default_output_root()
                )
                base.mkdir(parents=True, exist_ok=True)
                self._run_tiles_tmp = Path(
                    tempfile.mkdtemp(prefix="_tiles_tmp_", dir=str(base))
                )
            param_tag = _tiling_param_tag(tiling_plan)
            base_leaf = f"{source_fp}_{param_tag}" if param_tag else source_fp
            leaf = (
                base_leaf
                if not fmt or fmt == "laz"
                else f"{base_leaf}_{fmt}"
            )
            tiles_dir = self._run_tiles_tmp / leaf
        tiles_dir.mkdir(parents=True, exist_ok=True)
        return tiles_dir

    def _tiles_dir(
        self,
        session_root,
        source_fp: str,
        fmt: str = "laz",
        tiling_plan: dict | None = None,
    ) -> Path:
        root = self._cache_root(session_root) / "tiles"
        legacy = root / (
            source_fp if not fmt or fmt == "laz" else f"{source_fp}_{fmt}"
        )
        param_tag = _tiling_param_tag(tiling_plan)
        if not param_tag:
            return legacy
        # Non-default tiling parameters get a parameter-tagged directory so
        # incompatible caches never cross-contaminate; reuse a matching legacy
        # directory only when it already holds a validated manifest for this config.
        isolated = root / (
            f"{source_fp}_{param_tag}"
            if not fmt or fmt == "laz"
            else f"{source_fp}_{param_tag}_{fmt}"
        )
        if (
            not (isolated / "tiling_manifest.json").is_file()
            and _legacy_cache_matches(legacy, tiling_plan, fmt)
        ):
            return legacy
        return isolated

    def _artifacts_root(self, session_dir: Path) -> Path:
        """Return the self-contained artifact root for one session."""
        return session_dir / "artifacts"

    def _provenance_path(self, session_dir: Path) -> Path:
        return session_dir / "provenance.json"

    def _node_caps(self, iid: str, configs: dict | None = None) -> dict:
        """Per-instance capabilities (strategy-aware) for a canvas node."""
        module_id = self._modules.get(iid, iid)
        return effective_node_caps(module_id, (configs or {}).get(iid))

    def _module_bundle_globs(self, module_id: str, config: dict | None = None):
        return _reuse._module_bundle_globs(
            module_id, config,
            intermediate_ext=getattr(self, "_run_intermediate_ext", "laz"),
        )

    def _node_fingerprints(
        self,
        iids: list[str],
        edges: list,
        configs: dict | None,
        source_fps: dict[str, str],
        scope: str = "",
        seg_sig: str = "",
    ) -> dict[str, str]:
        source_crss = {
            iid: str(getattr(tiling, "reproject_crs", "") or "")
            for iid, tiling in (getattr(self, "_tilings", None) or {}).items()
            if getattr(tiling, "reproject_crs", "")
        }
        return _reuse._node_fingerprints(
            iids, edges, configs, source_fps, scope, seg_sig,
            modules=self._modules,
            registry=getattr(self, "_registry", None),
            operator=getattr(self, "_run_operator", None),
            source_crss=source_crss,
        )

    _find_reusable = staticmethod(_reuse._find_reusable)
    _bundle_complete = staticmethod(_reuse._bundle_complete)
    _rebase_payload = staticmethod(_reuse._rebase_payload)
    _STREAM_IN_TYPES = _reuse._STREAM_IN_TYPES
    _entry_role_files = staticmethod(_reuse._entry_role_files)
    _materialize_bundle = staticmethod(_reuse._materialize_bundle)

    def _effective_reuse(
        self, order: list, edges: list, matched: dict, configs: dict | None
    ) -> tuple[set, set]:
        return _reuse._effective_reuse(
            order, edges, matched, configs,
            node_caps=self._node_caps,
            entry_role_files=self._entry_role_files,
            stream_in_types=self._STREAM_IN_TYPES,
        )

    def _module_bundle_files(
        self, artifacts: Path, module_id: str, config: dict | None = None,
        iid: str | None = None,
        exclude_iids: set[str] | frozenset[str] = frozenset(),
    ) -> list[str]:
        return _reuse._module_bundle_files(
            artifacts, module_id, config, iid, exclude_iids,
            bundle_globs=self._module_bundle_globs,
        )

    def _save_provenance(
        self,
        session_dir: Path,
        source_fps: dict[str, str] | str,
        tiles_dir: Path,
        fps: dict[str, str],
        order: list[str],
        tiles: list,
        node_outputs: dict | None = None,
        configs: dict | None = None,
    ) -> dict[str, dict]:
        """Persists provenance.json with the fingerprint and products of each node."""
        def _entry(
            iid: str,
            artifacts: Path,
            entry_fps: dict[str, str],
            order_set: set[str],
            outputs_map: dict,
            cfg_map: dict,
        ) -> dict | None:
            entry = _finalize._provenance_node_entry(
                iid,
                artifacts,
                entry_fps,
                order_set,
                outputs_map,
                cfg_map,
                modules=self._modules,
                node_caps=self._node_caps,
                provenance_bundle_files=_reuse._provenance_bundle_files,
                bundle_files=self._module_bundle_files,
                reused_iids=getattr(self, "_reused_iids", set()),
                reused_prev=getattr(self, "_reused_prev", None),
                node_failures=getattr(self, "_node_failures", {}),
                warn_glob_mismatch=self._warn_glob_mismatch,
            )
            if isinstance(entry, dict):
                entry["files"] = _reuse._owned_bundle_files(
                    entry.get("files") or [],
                    self._instance_tags.get(iid, ""),
                )
            return entry

        return _finalize._save_provenance(
            session_dir,
            source_fps,
            tiles_dir,
            fps,
            order,
            tiles,
            node_outputs,
            configs,
            artifacts_root=self._artifacts_root,
            provenance_path=self._provenance_path,
            provenance_node_entry=_entry,
        )

    def _warn_glob_mismatch(self, module_id: str, globs) -> None:
        """Warn when declared output globs matched nothing written."""
        callback = getattr(self, "on_message", None)
        if not callable(callback):
            return
        callback(
            f"{module_id} declares output_globs that matched no written "
            "files; reuse stays disabled for it (check product basenames)",
            "warning",
        )

    def _save_session_state(self) -> None:
        if not self._session_dir:
            return
        self._session_state.setdefault("tiles", [])
        self._session_state.setdefault("completed_nodes", [])
        self._session_state.setdefault("failed_nodes", [])
        self._session_state.setdefault("node_outputs", {})
        self._session_state.setdefault("pipeline_status", "running")
        self._session_dir.mkdir(parents=True, exist_ok=True)
        (self._session_dir / "session_state.json").write_text(
            json.dumps(self._session_state, indent=2), encoding="utf-8"
        )

    def _write_qgis_project(self, cb: PipelineCallbacks) -> None:
        project = _finalize._write_qgis_project(
            getattr(self, "_run_main_session_dir", None),
            cb,
            last_metrics=getattr(self, "last_metrics", None),
            failure_reason=_failure_reason,
        )
        if project is not None:
            self.qgis_project = project

    def _write_results(self, tile_results: list) -> None:
        return _telemetry._write_results(
            tile_results,
            self._session_dir,
            self._modules,
            getattr(self, "_node_failures", {}),
        )

    # ------------------------------------------------------------------
    # Finals-only sweep (intermediates off).
    # ------------------------------------------------------------------

    def _sweep_intermediates(self) -> None:
        tmp = getattr(self, "_run_tiles_tmp", None)
        self._run_tiles_tmp = None
        _finalize._sweep_intermediates(
            tiles_tmp=tmp,
            keep_intermediates=getattr(self, "_run_keep_intermediates", True),
            main_session_dir=getattr(self, "_run_main_session_dir", None),
            sweep_session=self._sweep_session,
        )

    def _sweep_session(self, session_dir: Path) -> int:
        return _finalize._sweep_session(
            session_dir,
            configs=getattr(self, "_run_configs", None),
        )

    def _update_session_meta(self, status: str) -> None:
        _finalize._update_session_meta(
            self._session_dir,
            status,
            getattr(self, "_node_failures", None),
        )

    def _stash_tiling_telemetry(self, session_dir: Path) -> None:
        _finalize._stash_tiling_telemetry(
            session_dir,
            getattr(self, "_tilings", None),
        )

    # ------------------------------------------------------------------
    # Full run
    # ------------------------------------------------------------------

    def _run_worker(
        self,
        nodes: list,
        edges: list,
        source_paths: dict[str, str],
        cb: PipelineCallbacks,
        session_root=None,
        configs: dict | None = None,
        max_workers: int | None = None,
        memory_budget_bytes: int | None = None,
        keep_intermediates: bool = True,
        file_overrides: dict[str, str] | None = None,
    ) -> None:
        try:
            prep = self._prepare_run(
                nodes, edges, source_paths, configs, cb, file_overrides,
                max_workers, memory_budget_bytes, keep_intermediates,
            )
            if prep is None:
                return
            if self._cancel.is_set():
                return
            if self._pool is None:
                self._pool = create_pool(self._run_max_workers)
            iids = prep.iids
            edges = prep.edges
            configs = prep.configs
            source_paths = prep.source_paths
            tiling_plan = prep.tiling_plan
            tiling_triggers = prep.tiling_triggers
            # Barrier-only runs use a stable _no_source root so reuse works
            # without a LiDAR file. Source runs use one session root per source.
            base = Path(session_root) if session_root else (
                default_output_root() / "_default_project"
            )

            tiled = self._tile_sources(
                tiling_triggers, source_paths, configs, iids, base,
                tiling_plan, cb,
            )
            if tiled is None:
                return
            session_root = tiled.session_root
            source_fps = tiled.source_fps
            tiles_dir = tiled.tiles_dir
            tiling = tiled.tiling
            tiles = tiled.tiles
            session_crs = tiled.session_crs
            if tiling_triggers:
                self._qa_sources(tiling_triggers, source_paths, cb)
            session_dir, segments, batches = self._plan_session_and_batches(
                session_root, source_fps, tiles_dir, tiling, source_paths,
                session_crs, tiling_triggers, tiles, configs, cb,
            )
            outputs: dict = {}
            tile_results: list = []
            failed = 0
            run_metrics: dict = {}
            cancelled = False
            segment_output_payloads: list[dict] = []
            batch_verdicts: list = []
            # Run-scoped failure map ({iid: reason}); the per-batch dict is
            # reset on every batch, so the report accumulator merges them.
            run_failed_nodes: dict = {}

            (iids, edges, deferred, segment_iids_run, segment_edges_run,
             providers_by_port, seg_sig) = self._plan_deferred(
                iids, edges, configs, tiling_triggers, batches, cb,
            )
            outcome = self._run_batches(
                batches, segments, configs, cb, session_root, session_dir,
                segment_iids_run, segment_edges_run, outputs, tile_results,
                failed, run_metrics, cancelled, segment_output_payloads,
                batch_verdicts, run_failed_nodes,
            )
            outputs = outcome.outputs
            tile_results = outcome.tile_results
            failed = outcome.failed
            run_metrics = outcome.run_metrics
            cancelled = outcome.cancelled
            segment_output_payloads = outcome.segment_output_payloads
            batch_verdicts = outcome.batch_verdicts
            run_failed_nodes = outcome.run_failed_nodes

            finalized = self._finalize_batches(
                outputs, tile_results, failed, run_metrics,
                run_failed_nodes, batch_verdicts, cancelled, deferred,
                segments, segment_output_payloads, iids, edges, configs,
                cb, session_root, session_dir, batches, seg_sig,
                providers_by_port, tiling_triggers,
            )
            outputs = finalized.outputs
            tile_results = finalized.tile_results
            failed = finalized.failed
            run_metrics = finalized.run_metrics
            run_failed_nodes = finalized.run_failed_nodes
            batch_verdicts = finalized.batch_verdicts
            if segments is not None:
                _finalize._write_parent_state(
                    session_dir, segments, batch_verdicts, outputs,
                    finalized.consolidated_outputs, run_failed_nodes,
                    failed, cancelled, tiles, run_metrics, tiling,
                    session_crs, cb,
                    modules=self._modules,
                    acceleration=self._acceleration,
                    write_parent_session_state=lambda *a: _finalize._write_parent_session_state(
                        *a, modules=self._modules
                    ),
                    write_aggregate_quality_report=lambda *a: _telemetry._write_aggregate_quality_report(
                        *a,
                        modules=self._modules,
                        operator=getattr(self, "_run_operator", None),
                    ),
                )
            if run_metrics:
                # The end-of-run report is run-scoped: failures summed over
                # every batch (last-write per iid) and the parent session
                # folder, never the last mini-session's (item 44).
                run_metrics["failed_nodes"] = dict(run_failed_nodes)
                run_metrics["session_dir"] = prov.normalize_path(session_dir)

            self._finish_run(
                cancelled, cb, outputs, tile_results, failed, tiles,
                run_metrics, batches, segments, tiling,
            )
        except Exception as exc:
            logger.error("Pipeline failed: %s", exc)
            reason = self._record_run_abort(exc, cb)
            if cb.on_message:
                cb.on_message(f"Pipeline error: {reason}", "error")
        finally:
            try:
                if cb.on_message and (
                    not getattr(self, "_run_keep_intermediates", True)
                    or getattr(self, "_run_tiles_tmp", None) is not None
                ):
                    cb.on_message("Cleaning temporary intermediates...", "info")
                self._sweep_intermediates()
            except Exception as exc:
                logger.warning("Intermediate sweep failed: %s", exc, exc_info=True)
            try:
                self._write_qgis_project(cb)
            except Exception as exc:
                logger.warning("QGIS project export failed: %s", exc, exc_info=True)
            self._cleanup(cb)
    def _finish_run(
        self,
        cancelled: bool,
        cb: PipelineCallbacks,
        outputs: dict,
        tile_results: list,
        failed: int,
        tiles: list,
        run_metrics: dict,
        batches: list,
        segments: list | None,
        tiling,
    ) -> None:
        return _finalize._finish_run(
            cancelled, cb, outputs, tile_results, failed, tiles, run_metrics,
            batches, segments, tiling, self._publishable_outputs,
        )

    def _tile_sources(
        self,
        tiling_triggers: list,
        source_paths: dict,
        configs: dict,
        iids: list,
        base: Path,
        tiling_plan: dict,
        cb: PipelineCallbacks,
    ) -> _SourceTiling | None:
        if not tiling_triggers:
            return self._barrier_only_sources(configs, iids, base, cb)
        return self._source_tiling(
            tiling_triggers, source_paths, base, tiling_plan, cb,
        )

    def _barrier_only_sources(
        self, configs: dict, iids: list, base: Path, cb: PipelineCallbacks,
    ) -> _SourceTiling:
        # ---- Barrier-only branch: no tiling and no LiDAR source. ----
        session_crs = self._resolve_input_crs(configs, iids)
        self._run_crs_set: set[str] | None = None
        session_root = base / "_no_source"
        source_fps: dict[str, str] = {}
        tiles_dir = None
        tiling = None
        tiles: list[dict] = []
        self._prov_blueprint = prov.session_blueprint(
            session_root, [], self._run_operator
        )
        if cb.on_message:
            cb.on_message("Importing inputs...", "info")
        return _SourceTiling(
            session_root, source_fps, tiles_dir, tiling, tiles, session_crs,
        )

    def _source_tiling(
        self,
        tiling_triggers: list,
        source_paths: dict,
        base: Path,
        tiling_plan: dict,
        cb: PipelineCallbacks,
    ) -> _SourceTiling | None:
        session_root, source_fps, intermediate_fmt = (
            self._begin_source_domain(tiling_triggers, source_paths, base, cb)
        )
        tiling_plan = _tiling._enrich_tiling_plan_crs(
            tiling_triggers, source_paths, tiling_plan
        )
        loop_result = self._run_tiling_loop(
            tiling_triggers, source_paths, source_fps, session_root,
            tiling_plan, intermediate_fmt, cb,
        )
        if loop_result is None:
            return None
        all_tiles, first_crs, tiling = loop_result
        tiles_dir, tiles, session_crs = self._finish_source_domain(
            tiling_triggers, session_root, source_fps, all_tiles, first_crs,
            cb, tiling_plan=tiling_plan,
        )
        return _SourceTiling(
            session_root, source_fps, tiles_dir, tiling, tiles, session_crs,
        )

    def _begin_source_domain(
        self,
        tiling_triggers: list,
        source_paths: dict,
        base: Path,
        cb: PipelineCallbacks,
    ) -> tuple[Path, dict, str]:
        # ---- Source branch: one tiling domain per loader. ----
        # Each source has its own tag, tile directory, and tile IDs;
        # the DAG distinguishes domains through the immediate provider.
        session_root = base / self._session_root_name(
            tiling_triggers, source_paths)

        # Progress is reported per read chunk (millions of messages on
        # a billion-point source); throttle it to integer-% changes so
        # the GUI is not flooded with layout work. The rate rides
        # along (refreshed on a trailing window) so a mid-file
        # collapse is visible live instead of via a frozen percent.
        for iid in tiling_triggers:
            if cb.on_node_status:
                cb.on_node_status(iid, "processing")
        if cb.on_message:
            cb.on_message("Tiling in progress...", "info")

        source_fps = {
            iid: self._source_fingerprint(source_paths[iid])
            for iid in tiling_triggers
            if source_paths.get(iid)
        }
        self._prov_blueprint = prov.session_blueprint(
            session_root,
            [
                {
                    "iid": iid,
                    "file": source_paths.get(iid, ""),
                    "source_fp": source_fps.get(iid, ""),
                    "tag": (
                        hashlib.sha1(
                            source_fps[iid].encode()
                        ).hexdigest()[:8]
                        if iid in source_fps
                        else ""
                    ),
                }
                for iid in tiling_triggers
            ],
            self._run_operator,
        )

        intermediate_fmt = self._choose_intermediate_format(
            {iid: source_paths.get(iid) for iid in tiling_triggers}
        )
        self._run_intermediate_ext = intermediate_fmt
        return session_root, source_fps, intermediate_fmt

    def _finish_source_domain(
        self,
        tiling_triggers: list,
        session_root: Path,
        source_fps: dict,
        all_tiles: list,
        first_crs,
        cb: PipelineCallbacks,
        tiling_plan: dict | None = None,
    ) -> tuple[Path, list, Any]:
        first_plan = (tiling_plan or {}).get(tiling_triggers[0], {})
        tiles_dir = self._run_tiles_dir_for(
            session_root,
            source_fps[tiling_triggers[0]],
            self._run_intermediate_ext,
            first_plan,
        )
        tiles = all_tiles
        session_crs = first_crs

        # Heterogeneous source CRS is a warning, not a hard failure.
        # Each domain keeps its CRS; merged products may degrade.
        crss = {
            self._tilings[i].crs
            for i in tiling_triggers if i in self._tilings
        }
        self._run_crs_set = set(crss)
        if len(crss) > 1 and cb.on_message:
            cb.on_message(
                "Sources have different CRS (" + ", ".join(sorted(crss)) +
                ") — continuing; check that products align.",
                "warning",
            )
        return tiles_dir, tiles, session_crs

    def _run_tiling_loop(
        self,
        tiling_triggers: list,
        source_paths: dict,
        source_fps: dict,
        session_root: Path,
        tiling_plan: dict,
        intermediate_fmt: str,
        cb: PipelineCallbacks,
    ) -> tuple[list, Any, Any] | None:
        return _tiling._run_tiling_loop(
            tiling_triggers, source_paths, source_fps, session_root,
            tiling_plan, intermediate_fmt, cb,
            tiles_dir_for=self._run_tiles_dir_for,
            run_memory_budget_bytes=self._run_memory_budget_bytes,
            tile_seen_cb=self._tile_seen_cb,
            acceleration=self._acceleration,
            modules=self._modules,
            provenance_blueprint=self._prov_blueprint,
            cancel_flag=self._cancel.is_set,
            tiler_cls=LiDARTiler,
            monotonic=time.monotonic,
            tilings=self._tilings,
        )

    def _run_batches(
        self,
        batches: list,
        segments: list | None,
        configs: dict,
        cb: PipelineCallbacks,
        session_root,
        session_dir: Path,
        segment_iids_run: list,
        segment_edges_run: list,
        outputs: dict,
        tile_results: list,
        failed: int,
        run_metrics: dict,
        cancelled: bool,
        segment_output_payloads: list[dict],
        batch_verdicts: list,
        run_failed_nodes: dict,
    ) -> _BatchOutcome:
        for batch_index, (batch_dir, batch_tiles) in enumerate(batches):
            if self._cancel.is_set():
                cancelled = True
                break
            self._announce_batch(
                batch_index, batch_tiles, batches, segments, cb)
            batch_out, batch_results, batch_failed, _, batch_metrics = (
                self._run_batch(
                    segment_iids_run, segment_edges_run, configs, cb,
                    session_root, session_dir,
                    batch_dir, batch_tiles, batch_index, len(batches),
                )
            )
            run_failed_nodes.update(
                getattr(self, "_node_failures", {}) or {})
            batch_verdicts.append(
                getattr(self, "_last_batch_verdict", None)
            )
            if self._session_state.get("pipeline_status") == "cancelled":
                cancelled = True
                break
            self._publish_batch(
                batch_index, batches, batch_out, segments,
                segment_output_payloads, cb,
            )
            failed, run_metrics = self._accumulate_batch(
                batch_out, batch_results, batch_failed, batch_metrics,
                outputs, tile_results, failed, run_metrics,
            )
            if len(batches) > 1:
                import gc

                gc.collect()
        return _BatchOutcome(
            outputs, tile_results, failed, run_metrics, cancelled,
            segment_output_payloads, batch_verdicts, run_failed_nodes,
        )

    def _announce_batch(
        self, batch_index: int, batch_tiles: list, batches: list,
        segments, cb,
    ) -> None:
        if segments is not None and cb.on_segment_started:
            cb.on_segment_started(
                batch_index + 1,
                len(batches),
                int(sum(t.get("point_count", 0) for t in batch_tiles)),
            )
        if len(batches) > 1 and cb.on_message:
            cb.on_message(
                f"Segment {batch_index + 1}/{len(batches)} "
                f"({int(sum(t.get('point_count', 0) for t in batch_tiles))} "
                "points)...",
                "info",
            )

    def _publish_batch(
        self, batch_index: int, batches: list, batch_out: dict, segments,
        segment_output_payloads: list[dict], cb,
    ) -> None:
        if segments is not None:
            segment_output_payloads.append(dict(batch_out))
            if cb.on_segment_outputs:
                cb.on_segment_outputs(
                    batch_index + 1, len(batches),
                    self._publishable_outputs(dict(batch_out)),
                )

    def _accumulate_batch(
        self, batch_out: dict, batch_results: list, batch_failed: int,
        batch_metrics: dict, outputs: dict, tile_results: list,
        failed: int, run_metrics: dict,
    ) -> tuple[int, dict]:
        if batch_out:
            outputs.update(batch_out)
        if batch_results:
            tile_results.extend(batch_results)
        failed += batch_failed
        if batch_metrics:
            run_metrics = batch_metrics
        return failed, run_metrics

    def _finalize_batches(
        self,
        outputs: dict,
        tile_results: list,
        failed: int,
        run_metrics: dict,
        run_failed_nodes: dict,
        batch_verdicts: list,
        cancelled: bool,
        deferred: set,
        segments: list | None,
        segment_output_payloads: list[dict],
        iids: list,
        edges: list,
        configs: dict,
        cb: PipelineCallbacks,
        session_root,
        session_dir: Path,
        batches: list,
        seg_sig: str,
        providers_by_port: dict,
        tiling_triggers: list,
    ) -> _FinalizeResult:
        return _finalize._finalize_batches(
            outputs,
            tile_results,
            failed,
            run_metrics,
            run_failed_nodes,
            batch_verdicts,
            cancelled,
            deferred,
            segments,
            segment_output_payloads,
            iids,
            edges,
            configs,
            cb,
            session_root,
            session_dir,
            batches,
            seg_sig,
            providers_by_port,
            tiling_triggers,
            run_batch=self._run_batch,
            get_node_failures=lambda: getattr(self, "_node_failures", {}),
            get_last_batch_verdict=lambda: getattr(
                self, "_last_batch_verdict", None
            ),
            resolve_merge_segments=self._resolve_merge_segments,
            build_segment_vrts=self._build_segment_vrts,
        )

    def _prepare_run(
        self,
        nodes: list,
        edges: list,
        source_paths,
        configs: dict | None,
        cb: PipelineCallbacks,
        file_overrides: dict[str, str] | None,
        max_workers: int | None,
        memory_budget_bytes: int | None,
        keep_intermediates: bool,
    ) -> _RunPrep | None:
        iids, edges, configs, source_paths = self._prepare_run_inputs(
            nodes, edges, source_paths, configs, file_overrides,
            max_workers, memory_budget_bytes, keep_intermediates,
        )

        if not self._check_consent(cb):
            return None

        if not self._check_available(cb):
            return None

        if not self._check_required_ports(iids, edges, cb, configs):
            return None

        tiling_plan = self._detect_tiling_plan(iids, edges, configs)
        tiling_triggers = list(tiling_plan)

        missing_source = [
            iid for iid in tiling_triggers if not source_paths.get(iid)
        ]
        if missing_source:
            names = ", ".join(
                sorted(self._node_display_name(iid) for iid in missing_source)
            )
            if cb.on_node_status:
                for iid in missing_source:
                    cb.on_node_status(iid, "error")
            if cb.on_message:
                cb.on_message(
                    "LiDAR source file missing for: " + names + " — set "
                    "the file in each Load node before running",
                    "error",
                )
            if cb.on_finished:
                cb.on_finished({}, [], 0, [], {"blocked_by_source": True})
            self._state = "idle"
            return None
        return _RunPrep(
            iids, edges, configs, source_paths,
            tiling_plan, tiling_triggers,
        )

    def _prepare_run_inputs(
        self,
        nodes: list,
        edges: list,
        source_paths,
        configs: dict | None,
        file_overrides: dict[str, str] | None,
        max_workers: int | None,
        memory_budget_bytes: int | None,
        keep_intermediates: bool,
    ) -> tuple[list, list, dict, dict]:
        self._tiles_seen = 0
        self._execution_summary: dict | None = None
        raw_modules = dict(nodes)
        self._modules = {
            iid: (manager.resolve_node_id(mid) or mid)
            for iid, mid in raw_modules.items()
        }
        self._run_max_workers = max_workers
        self._run_memory_budget_bytes = memory_budget_bytes
        self._run_keep_intermediates = bool(keep_intermediates)
        self._run_configs = dict(configs or {})
        self._run_tiles_tmp = None
        self._acceleration = resolve_acceleration(
            self.acceleration_mode,
            self.acceleration_backend,
            self.acceleration_device_id,
        )
        iids = list(self._modules)
        edges = list(edges)
        configs = dict(configs or {})

        # Compatibility: legacy scripts pass source_path (str) instead of
        # the dict. Kept (not dead): external callers/tests may use it.
        source_paths = self._normalize_source_paths(nodes, source_paths)

        # Per-run file overrides (file queues): one file-backed instance
        # uses a different file for THIS run only. Applied on copies so
        # the caller's mappings stay untouched; the overridden file then
        # flows through the normal gates, tiling and fingerprint seeds.
        overrides = dict(file_overrides or {})
        if overrides:
            source_paths = dict(source_paths or {})
            configs = {
                iid: dict(cfg) for iid, cfg in (configs or {}).items()
            }
            for iid, path in overrides.items():
                if iid not in iids:
                    continue
                caps = self._node_caps(iid, configs)
                if caps.get("triggers_tiling"):
                    source_paths[iid] = path
                else:
                    fkey = caps.get("input_file_key")
                    if not fkey:
                        continue
                    cfg = dict(configs.get(iid, {}))
                    cfg[fkey] = path
                    configs[iid] = cfg

        # Product inputs contribute external files as seeds. Store a
        # size+mtime fingerprint so reuse detects content changes even when
        # the selected path remains unchanged.
        configs = self._seed_input_fingerprints(iids, configs)
        return iids, edges, configs, source_paths

    def _normalize_source_paths(self, nodes: list, source_paths) -> dict:
        if isinstance(source_paths, str):
            _loader_iids = [
                iid
                for iid, mid in nodes
                if discover_node_capabilities(mid).get("triggers_tiling")
            ]
            source_paths = (
                {_loader_iids[0]: source_paths}
                if _loader_iids
                else {}
            )
        return source_paths

    def _seed_input_fingerprints(self, iids: list, configs: dict) -> dict:
        for iid in iids:
            caps = self._node_caps(iid, configs)
            fkey = caps.get("input_file_key")
            if not fkey:
                continue
            cfg = dict(configs.get(iid, {}))
            path = cfg.get(fkey) or ""
            src_fp = ""
            if path and Path(path).is_file():
                st = Path(path).stat()
                src_fp = hashlib.sha1(
                    f"{st.st_size}:{st.st_mtime}".encode()
                ).hexdigest()[:16]
            cfg[f"__src_fp__:{fkey}"] = src_fp
            configs[iid] = cfg
        return configs

    def _plan_deferred(
        self,
        iids: list,
        edges: list,
        configs: dict,
        tiling_triggers: list,
        batches: list,
        cb,
    ) -> _DeferredPlan:
        return _batches._plan_deferred(
            iids,
            edges,
            configs,
            tiling_triggers,
            batches,
            cb,
            modules=self._modules,
            node_caps=self._node_caps,
            node_display_name=self._node_display_name,
            node_fingerprints=self._node_fingerprints,
            run_source_fps=self._run_source_fps,
        )

    def _plan_session_and_batches(
        self,
        session_root,
        source_fps: dict[str, str],
        tiles_dir,
        tiling,
        source_paths: dict,
        session_crs,
        tiling_triggers: list,
        tiles: list[dict],
        configs: dict,
        cb,
    ) -> _SessionPlan:
        session_dir = self._new_session_dir(session_root)
        session_dir.mkdir(parents=True, exist_ok=True)
        self._run_main_session_dir = session_dir
        # Auto-record: tiling leg files land next to the session even
        # though tiling ran earlier (and into a temp dir when
        # intermediates are off).
        self._stash_tiling_telemetry(session_dir)

        # Run context shared with every batch mini-session.
        self._run_source_fps = source_fps
        self._run_tiles_dir = tiles_dir
        self._run_tiling = tiling
        self._run_source_paths = source_paths
        self._run_session_crs = session_crs
        self._run_tiling_triggers = tiling_triggers

        # Segmentation: run the pipeline as sequential mini-sessions over
        # batches of whole tiles (no re-tiling, no sub-files). The cap
        # comes from the loader config (0 = single pass). v1 limits
        # segmentation to a single source; multi-source runs ignore it.
        seg_cap = self._resolve_segment_cap(
            configs, tiling_triggers[0]
        ) if tiling_triggers and tiles else 0
        if seg_cap > 0 and len(tiling_triggers) > 1:
            if cb.on_message:
                cb.on_message(
                    "Segmentation only applies to a single source; "
                    "ignoring it for multi-source runs.",
                    "warning",
                )
            seg_cap = 0
        segments = self._build_batches(tiles, seg_cap) if seg_cap > 0 else None
        if segments:
            oversized = self._oversized_batches(segments, seg_cap)
            if oversized and cb.on_message:
                tiles_over, points_over = max(
                    oversized, key=lambda row: row[1])
                cb.on_message(
                    f"Segmentation cap {seg_cap:,} points not met: "
                    f"{len(oversized)} of {len(segments)} batch(es) exceed "
                    f"it (largest {tiles_over} tile(s), "
                    f"{points_over:,} points). Batches group whole tiles, "
                    "so lower Tiling > Max points per tile below the cap "
                    "to subdivide dense tiles first.",
                    "warning",
                )

        if segments is None:
            batches = [(session_dir, tiles)]
        else:
            batches = [
                (session_dir / "lotes" / f"segment_{k:04d}", batch_tiles)
                for k, batch_tiles in enumerate(segments)
            ]
            if len(segments) > 1 and cb.on_message:
                cb.on_message(
                    f"Prepared {len(segments)} segments ({len(tiles):,} tiles)",
                    "info",
                )
        return _SessionPlan(session_dir, segments, batches)

    def _emit_source_qa_warnings(
        self, iid, tiling, counts: dict, source_paths: dict,
        cb: PipelineCallbacks,
    ) -> None:
        return _sources._emit_source_qa_warnings(
            iid, tiling, counts, source_paths, cb,
            flag_warnings=self._flag_warnings,
            ingest_warnings=self._ingest_warnings,
            crs_origin_warnings=self._crs_origin_warnings,
        )

    def _qa_sources(
        self, tiling_triggers: list, source_paths: dict, cb
    ) -> None:
        self._run_flag_counts = {}
        self._run_density_counts = {}
        return _sources._qa_sources(
            tiling_triggers, source_paths, cb,
            tilings=self._tilings,
            flag_counts=self._run_flag_counts,
            density_counts=self._run_density_counts,
            emit_source_qa_warnings=self._emit_source_qa_warnings,
        )


    def _publishable_outputs(self, outputs: dict) -> dict:
        """Gallery payloads without per-tile lists (deleted intermediates).

        In finals-only mode the tile LAZ files no longer exist after the
        sweep, so publishing a "Point Cloud (N tiles)" entry would offer a
        preview that can never load. Strip the tile lists; counts still
        travel through tile_results/metrics, and exported clouds preview
        from their final file. With intermediates kept, payloads pass
        through untouched.
        """
        if getattr(self, "_run_keep_intermediates", True):
            return outputs
        cleaned = {}
        for iid, payload in outputs.items():
            if isinstance(payload, dict) and payload.get("tiles"):
                payload = {
                    key: value
                    for key, value in payload.items()
                    if key != "tiles"
                }
            cleaned[iid] = payload
        return cleaned

    def _export_filenames(
        self, order: list[str], configs: dict | None
    ) -> dict[str, str]:
        """Deterministic flat export names for finals-only sessions.

        The first export in topological order keeps the clean basename;
        later ones take _2, _3... Deterministic per graph (no runtime
        races between parallel barriers). Only consulted when the run
        drops intermediates; with intermediates kept the legacy nested
        layout applies.
        """
        names: dict[str, str] = {}
        pos = 0
        for iid in order:
            try:
                caps = effective_node_caps(
                    self._modules.get(iid, iid), (configs or {}).get(iid)
                )
            except Exception:
                continue
            if not caps.get("point_cloud_export"):
                continue
            pos += 1
            names[iid] = (
                "point_cloud_consolidated.laz"
                if pos == 1
                else f"point_cloud_consolidated_{pos}.laz"
            )
        return names

    def _instance_source_tags(
        self, order: list[str], edges: list, configs: dict | None
    ) -> dict[str, str]:
        """Tile-id tag of the source domain each node works on ("" when none)."""
        input_edges_by_node: dict[str, list] = {}
        for edge in edges:
            input_edges_by_node.setdefault(edge[1], []).append(edge)

        def _caps_of(iid: str):
            return self._modules.get(iid, iid), self._node_caps(iid, configs)

        source_fps = getattr(self, "_run_source_fps", None) or {}
        tags: dict[str, str] = {}
        for iid, loader in _resolve_tile_domains(
            order, input_edges_by_node, _caps_of
        ).items():
            fp = source_fps.get(loader or "", "")
            tags[iid] = hashlib.sha1(fp.encode()).hexdigest()[:8] if fp else ""
        return tags

    def _resolve_batch_reuse(
        self,
        order: list[str],
        edges: list,
        configs: dict | None,
        fps: dict[str, str],
        prior_root: Path,
        exclude_session: Path,
        artifacts: Path,
        cb: PipelineCallbacks,
    ) -> dict[str, dict]:
        """Match and materialize reusable prior-session products for this batch."""
        reused: dict[str, dict] = {}
        self._instance_tags = self._instance_source_tags(order, edges, configs)
        if getattr(self, "_run_keep_intermediates", True):
            candidates = [
                (prev_dir, entry)
                for prev_dir, prov in _reuse._prior_provenances(
                    prior_root, exclude_session, default_output_root
                )
                for entry in prov.get("nodes", {}).values()
            ]
        else:
            candidates = []
        if candidates and cb.on_message:
            cb.on_message("Checking cached results...", "info")
        consumed: set[int] = set()
        matched: dict[str, tuple] = {}
        for iid in order:
            module_id = self._modules.get(iid, iid)
            caps = self._node_caps(iid, configs)
            if not (
                caps.get("tile_task")
                or caps.get("barrier_task")
                or caps.get("consolidate_task")
            ):
                continue
            if caps.get("input_file_key"):
                continue
            prev_dir, entry = self._find_reusable(
                candidates, consumed, module_id, fps.get(iid, "")
            )
            if prev_dir and entry:
                files = list(entry.get("files") or [])
                # A ledger that captured a sibling instance's tiles is not
                # trustworthy: its own files may have been a stale hardlink of
                # them (see _owned_bundle_files).
                owned = _reuse._owned_bundle_files(
                    files, self._instance_tags.get(iid, "")
                )
                if owned == files:
                    matched[iid] = (prev_dir, entry)

        tile_reuse, barrier_reuse = self._effective_reuse(
            order, edges, matched, configs
        )
        self._reused_prev = dict(matched)
        for iid in order:
            if iid not in tile_reuse and iid not in barrier_reuse:
                continue
            prev_dir, entry = matched[iid]
            self._materialize_bundle(prev_dir, artifacts, entry)
            if entry.get("output") is not None:
                reused[iid] = self._rebase_payload(
                    entry.get("output"), prev_dir, artifacts
                )
            if cb.on_node_status:
                cb.on_node_status(iid, "cached")
        self._reused_iids = set(tile_reuse) | set(barrier_reuse)
        self._reused_tiles = set(tile_reuse)
        self._reused_barriers = set(barrier_reuse)
        self._reused_outputs = dict(reused)
        if self._reused_iids and cb.on_message:
            cb.on_message(
                f"Reusing cached outputs for {len(self._reused_iids)} node(s)",
                "info",
            )
        return reused

    @staticmethod
    def _infer_workflow_tags(modules) -> list[str]:
        tags: set[str] = set()
        for mod in modules or ():
            m = str(mod or "").lower()
            if ".lidar." in m:
                tags.add("LiDAR")
            elif ".raster." in m or "forestry" in m:
                tags.add("Raster")
            elif ".vector." in m:
                tags.add("Vector")
            elif ".table." in m or "open_meteo" in m:
                tags.add("Table")
            elif ".ml." in m:
                tags.add("ML")
            elif ".flow." in m:
                tags.add("Flow")
        return sorted(tags)

    def _write_batch_session_files(
        self,
        session_dir: Path,
        tiles: list[dict],
        reused: dict[str, dict],
        scope: str,
        batch_index: int,
        batch_count: int,
    ) -> None:
        """Persist initial session_state.json and session_meta.json for a batch."""
        exec_summary = getattr(self, "_execution_summary", None) or {}
        reused_nodes_list = exec_summary.get("reused_nodes") or sorted(self._reused_iids)
        execution_mode = exec_summary.get("execution_mode", "")
        computed_nodes_list = exec_summary.get("computed_nodes", [])
        tile_cache_hit = bool(exec_summary.get("tile_cache_hit", False))
        self._session_state = {
            "tiles": [dict(t) for t in tiles],
            "completed_nodes": [],
            "failed_nodes": [],
            "node_outputs": dict(reused),
            "node_modules": dict(self._modules),
            "pipeline_status": "running",
            "reused_nodes": list(reused_nodes_list),
            **({"execution_mode": execution_mode} if execution_mode else {}),
        }
        self._save_session_state()

        batch_points = int(sum(t.get("point_count", 0) for t in tiles))
        run_tiling = self._run_tiling
        run_source_fps = self._run_source_fps
        run_source_paths = self._run_source_paths
        run_tiling_triggers = self._run_tiling_triggers
        run_session_crs = self._run_session_crs
        (session_dir / "session_meta.json").write_text(
            json.dumps(
                {
                    "pipeline_status": "running",
                    "source_file": (
                        prov.normalize_path(run_tiling.source_file)
                        if run_tiling
                        else ""
                    ),
                    "sources": [
                        {
                            "iid": iid,
                            "file": prov.normalize_path(
                                run_source_paths.get(iid, "")
                            ),
                            "source_fp": run_source_fps.get(iid, ""),
                            "tag": (
                                hashlib.sha1(
                                    run_source_fps[iid].encode()
                                ).hexdigest()[:8]
                                if iid in run_source_fps
                                else ""
                            ),
                            "crs": self._tilings[iid].crs
                            if iid in self._tilings
                            else "",
                            "tile_count": sum(
                                1
                                for t in tiles
                                if t["tile_id"].startswith(
                                    hashlib.sha1(
                                        run_source_fps[iid].encode()
                                    ).hexdigest()[:8]
                                )
                            ),
                        }
                        for iid in run_tiling_triggers
                    ],
                    "crs": run_session_crs,
                    "cell_size": RASTER_CELL_SIZE,
                    "tile_size_m": run_tiling.tile_size_m if run_tiling else 0,
                    "buffer_m": run_tiling.buffer_m if run_tiling else 0,
                    "total_points": batch_points,
                    "tiles": len(tiles),
                    "nodes": list(self._modules.values()),
                    "instances": [
                        {"iid": iid, "module": module}
                        for iid, module in self._modules.items()
                    ],
                    "project_name": getattr(self, "_run_project_name", "") or "",
                    "project_path": (
                        prov.normalize_path(getattr(self, "_run_project_path", ""))
                        if getattr(self, "_run_project_path", "")
                        else ""
                    ),
                    "workflow_tags": self._infer_workflow_tags(self._modules.values()),
                    "source_meta": run_tiling.source_meta if run_tiling else {},
                    "reused_nodes": list(reused_nodes_list),
                    **(
                        {
                            "execution_mode": execution_mode,
                            "computed_nodes": list(computed_nodes_list),
                            "tile_cache_hit": tile_cache_hit,
                        }
                        if execution_mode
                        else {}
                    ),
                    "acceleration": self._acceleration.as_dict(),
                    "batch": (
                        {
                            "index": batch_index,
                            "count": batch_count,
                            "scope": scope,
                        }
                        if batch_count > 1
                        else {}
                    ),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def _build_batch_ctx(
        self,
        artifacts: Path,
        fps: dict[str, str],
        order: list[str],
        configs: dict | None,
        segment_outputs: list[dict] | None,
        providers_by_port: dict[str, dict[str, list[str]]] | None,
    ) -> dict:
        """Build the immutable task context dict passed to DAG workers."""
        run_tiling = self._run_tiling
        ctx = build_ctx(
            str(artifacts),
            self._run_session_crs,
            source_meta=run_tiling.source_meta if run_tiling else {},
            acceleration=self._acceleration.as_dict(),
        )
        configured_memory = (
            int(self._run_memory_budget_bytes)
            if self._run_memory_budget_bytes is not None
            and int(self._run_memory_budget_bytes) > 0
            else default_memory_budget_bytes()
        )
        worker_count = max(
            1, int(self._run_max_workers or default_workers())
        )
        ctx["_raster_grid_memory_budget_bytes"] = max(
            1, configured_memory // worker_count
        )
        ctx["provenance"] = getattr(self, "_prov_blueprint", None) or {}
        ctx["node_fps"] = fps
        ctx["intermediate_ext"] = getattr(self, "_run_intermediate_ext", "laz")
        if not getattr(self, "_run_keep_intermediates", True):
            ctx["export_filenames"] = self._export_filenames(order, configs)
        if segment_outputs is not None:
            ctx["segment_outputs"] = segment_outputs
            ctx["segment_providers_by_port"] = providers_by_port or {}
        return ctx

    def _run_batch(
        self,
        iids: list[str],
        edges: list,
        configs: dict | None,
        cb: PipelineCallbacks,
        prior_root: Path,
        exclude_session: Path,
        session_dir: Path,
        tiles: list[dict],
        batch_index: int,
        batch_count: int,
        seg_sig: str = "",
        segment_outputs: list[dict] | None = None,
        providers_by_port: dict[str, dict[str, list[str]]] | None = None,
    ) -> tuple:
        """Run the DAG over one tile batch as a self-contained mini-session."""
        artifacts = self._artifacts_root(session_dir)
        artifacts.mkdir(parents=True, exist_ok=True)
        self._session_dir = session_dir

        scope = self._batch_scope(tiles, batch_index)
        fps = self._node_fingerprints(
            iids,
            edges,
            configs,
            self._run_source_fps,
            scope=scope,
            seg_sig=seg_sig,
        )
        order = compile_pipeline(iids, edges)
        reused = self._resolve_batch_reuse(
            order, edges, configs, fps, prior_root, exclude_session,
            artifacts, cb,
        )
        tiles_from_cache = any(
            bool(getattr(t, "cache_hit", False))
            for t in (getattr(self, "_tilings", None) or {}).values()
        ) or bool(getattr(getattr(self, "_run_tiling", None), "cache_hit", False))
        exec_summary = _reuse.summarize_execution_mode(
            order,
            configs,
            self._reused_tiles,
            self._reused_barriers,
            node_caps=self._node_caps,
            modules=self._modules,
            tiles_from_cache=tiles_from_cache,
        )
        self._execution_summary = exec_summary
        mode = exec_summary["execution_mode"]
        logger.info(
            "[Controller] Execution mode: %s (reused=%d/%d, tile_cache_hit=%s)",
            mode,
            exec_summary["reused_count"],
            exec_summary["computable_count"],
            exec_summary["tile_cache_hit"],
        )
        if mode == "cache_only" and cb.on_message:
            cb.on_message(
                f"Execution mode: cache_only — all {exec_summary['computable_count']} "
                "computable node(s) reused from cache; no recomputation performed.",
                "info",
            )
        elif mode == "partial_cache" and cb.on_message:
            cb.on_message(
                f"Execution mode: partial_cache — reused {len(exec_summary['reused_nodes'])} "
                f"node(s), tile_cache_hit={exec_summary['tile_cache_hit']}.",
                "info",
            )
        self._write_batch_session_files(
            session_dir, tiles, reused, scope, batch_index, batch_count,
        )
        ctx = self._build_batch_ctx(
            artifacts, fps, order, configs, segment_outputs, providers_by_port,
        )
        outputs, tile_results, failed, _, run_metrics = self._execute_dag(
            iids, edges, tiles, ctx, cb, configs
        )
        failed += self._reject_ghost_products(
            outputs, iids, configs, cb, exclude=self._reused_barriers
        )
        if len(tiles) >= 500 and not self._cancel.is_set() and cb.on_message:
            cb.on_message("Saving quality report & provenance...", "info")
        self._write_quality_report(
            session_dir, iids, outputs, tile_results, failed, tiles,
            run_metrics, configs,
        )
        try:
            self._save_provenance(
                session_dir,
                self._run_source_fps,
                self._run_tiles_dir or Path(),
                fps,
                order,
                tiles,
                getattr(self, "_last_outputs", None),
                configs,
            )
        except Exception as exc:
            logger.warning("Provenance skipped for %s: %s", session_dir, exc)
        return outputs, tile_results, failed, tiles, run_metrics

    def _reject_ghost_products(
        self,
        outputs: dict,
        iids: list,
        configs: dict | None,
        cb: PipelineCallbacks,
        exclude: set | None = None,
    ) -> int:
        return _finalize._reject_ghost_products(
            outputs,
            iids,
            configs,
            cb,
            exclude=exclude,
            node_caps=self._node_caps,
            node_display_name=self._node_display_name,
        )

    _crs_origin_warnings = staticmethod(_telemetry._crs_origin_warnings)

    _ingest_warnings = staticmethod(_telemetry._ingest_warnings)

    _flag_warnings = staticmethod(_telemetry._flag_warnings)

    def _write_quality_report(
        self,
        session_dir,
        iids: list,
        outputs: dict,
        tile_results: list,
        failed: int,
        tiles: list,
        run_metrics: dict | None,
        configs: dict | None,
    ) -> str:
        verdict, status = _telemetry._write_quality_report(
            session_dir, iids, outputs, tile_results, failed, tiles,
            run_metrics, configs,
            modules=self._modules,
            node_caps=self._node_caps,
            inputs_traced_check=lambda: _telemetry._inputs_traced(
                getattr(self, "_run_source_paths", None),
                getattr(self, "_run_source_fps", None),
                getattr(self, "_run_configs", None),
            ),
            is_cancelled=self._cancel.is_set,
            crs_set=getattr(self, "_run_crs_set", None),
            source_paths=getattr(self, "_run_source_paths", None),
            source_fps=getattr(self, "_run_source_fps", None),
            flag_counts=getattr(self, "_run_flag_counts", None),
            density_counts=getattr(self, "_run_density_counts", None),
            tilings=getattr(self, "_tilings", None),
            operator=getattr(self, "_run_operator", None),
            execution_summary=getattr(self, "_execution_summary", None),
        )
        self._last_batch_verdict = (str(session_dir), verdict, status)
        return verdict

    def _detect_tiling_plan(
        self, iids: list[str], edges, configs: dict | None
    ) -> dict[str, dict]:
        """Return ``{loader_iid: tiling config}`` for every source node.

        Tiling and segmentation parameters live in the loader's own config
        (Inspector overrides); unset keys fall back to the engine defaults at
        the tiler call site. There is no separate ``Tile``/``Segment`` node.
        """
        loaders = [
            iid
            for iid in iids
            if discover_node_capabilities(self._modules.get(iid, iid)).get(
                "triggers_tiling"
            )
        ]
        plan: dict[str, dict] = {}
        for iid in loaders:
            plan[iid] = dict(configs.get(iid, {})) if configs else {}
        return plan

    def _resolve_segment_cap(self, configs: dict | None, loader_iid: str) -> int:
        return _batches._resolve_segment_cap(
            configs, loader_iid, modules=self._modules,
        )

    def _resolve_merge_segments(
        self, configs: dict | None, tiling_triggers: list
    ) -> bool:
        return _batches._resolve_merge_segments(
            configs, tiling_triggers, modules=self._modules,
        )

    _build_batches = staticmethod(_batches._build_batches)
    _oversized_batches = staticmethod(_batches._oversized_batches)
    _batch_scope = staticmethod(_batches._batch_scope)

    def _deferred_nodes(
        self, iids: list[str], edges: list, configs: dict | None = None
    ) -> set[str]:
        return _batches._deferred_nodes(
            iids, edges, configs, modules=self._modules,
        )

    def _build_segment_vrts(
        self, session_dir: Path, segments: list, segment_output_payloads: list,
        outputs: dict, configs: dict, cb,
    ) -> None:
        return _vrt._build_segment_vrts(
            session_dir, segments, segment_output_payloads, outputs, configs,
            cb, modules=self._modules, node_caps=self._node_caps,
        )

    def _resolve_input_crs(self, configs: dict, iids: list[str]) -> str:
        return _sources._resolve_input_crs(configs, iids, self._node_caps)

    def _check_consent(self, cb: PipelineCallbacks) -> bool:
        """Rejects the run if any extension node has an EULA pending.

        Runs on the worker thread: only reads state and reports via
        callbacks (a Qt dialog would crash here).
        """
        if self.eula_checker is None:
            return True
        for module_id in sorted(set(self._modules.values())):
            try:
                reason = self.eula_checker(module_id)
            except Exception as exc:  # never break a run twice
                logger.warning("eula_checker failed for %s: %s", module_id, exc)
                reason = f"Consent check failed for '{module_id}': {exc}"
            if reason:
                if cb.on_message:
                    cb.on_message(reason, "error")
                if cb.on_finished:
                    cb.on_finished({}, [], 0, [], {"blocked_by_eula": True})
                self._state = "idle"
                return False
        return True

    def _check_available(self, cb: PipelineCallbacks) -> bool:
        """Rejects the run if any node's module is no longer registered.

        A node of a disabled or removed extension must not run (it silently
        does nothing). Defense in depth: the UI gates earlier, but a missing
        module must never reach the pool.
        """
        for module_id in sorted(set(self._modules.values())):
            try:
                present = manager.contains(module_id)
            except Exception as exc:
                logger.warning(
                    "availability check failed for %s: %s", module_id, exc
                )
                present = False
            if not present:
                if cb.on_message:
                    cb.on_message(
                        f"Node '{module_id}' uses a missing or disabled "
                        "extension — enable it or remove the node",
                        "error",
                    )
                if cb.on_finished:
                    cb.on_finished(
                        {}, [], 0, [], {"blocked_by_available": True}
                    )
                self._state = "idle"
                return False
        return True

    @staticmethod
    def _connected_port_keys(edges: list) -> dict[str, set[str]]:
        connected: dict[str, set[str]] = {}
        for _src, dst, out_type, in_type in edges:
            k_in = in_type.value if hasattr(in_type, "value") else str(in_type)
            k_out = out_type.value if hasattr(out_type, "value") else str(out_type)
            bucket = connected.setdefault(dst, set())
            bucket.add(k_in)
            bucket.add(k_out)
        return connected

    def _node_missing_required_ports(
        self,
        iid: str,
        connected_keys: set[str],
        configs: dict,
    ) -> list[str]:
        module_id = self._modules.get(iid, iid)
        try:
            inputs, _outputs = resolved_ports(module_id, configs.get(iid))
        except Exception as exc:  # not importable -> skip the port gate
            logger.debug("resolved_ports(%s) skipped: %s", module_id, exc)
            return []
        if not inputs:  # non-variant static fallback
            # NOTE: an inert strategy base (INPUTS=()) also lands here
            # with no block. Strategy selection is enforced upstream by
            # the canvas wired-strategy gate, not by this port gate.
            try:
                inputs, _outputs = manager.load_ports(module_id)
            except Exception as exc:
                logger.debug("load_ports(%s) skipped: %s", module_id, exc)
                return []
        missing: list[str] = []
        for item in inputs:
            meta = port_metadata(item)
            if not meta.required:
                continue
            pt = meta.port_type
            key = pt.value if hasattr(pt, "value") else str(pt)
            if not any(
                k == key or can_connect_port(k, meta) for k in connected_keys
            ):
                missing.append(
                    f"{self._node_display_name(iid)} ← "
                    f"{get_display_name(meta.port_type)}"
                )
        return missing

    def _check_required_ports(
        self,
        iids: list[str],
        edges: list,
        cb: PipelineCallbacks,
        configs: dict | None = None,
    ) -> bool:
        """Block runs with missing required connections.

        Optional ports are ignored. This lightweight check runs before pool
        creation or tiling and reports missing typed edges through callbacks.
        Strategy nodes resolve their ports per instance (the selected variant
        defines what is required); non-variant nodes fall back to their static
        module ports.
        """
        configs = configs or {}
        connected = self._connected_port_keys(edges)
        missing: list[str] = []
        for iid in iids:
            missing.extend(
                self._node_missing_required_ports(
                    iid, connected.get(iid, set()), configs
                )
            )
        if not missing:
            return True
        if cb.on_node_status:
            for iid in iids:
                cb.on_node_status(iid, "error")
        if cb.on_message:
            cb.on_message(
                "Missing required inputs:\n  " + "\n  ".join(sorted(missing)),
                "error",
            )
        if cb.on_finished:
            cb.on_finished({}, [], 0, [], {"blocked_by_required": True})
        self._state = "idle"
        return False

    def _tile_seen_cb(self, tile_id: str) -> None:
        self._tiles_seen += 1

    # ------------------------------------------------------------------
    # DAG
    # ------------------------------------------------------------------

    @staticmethod
    def _drop_skipped_tile_tasks(tasks: list, skip_iids: set) -> list:
        """Drop tile tasks of effectively reused nodes from the DAG.

        Every role reading their outputs reuses too (proven by the reverse
        fixpoint), so the files are needed by nobody in this batch.
        Remaining dependencies on skipped ids are stripped, which is
        equivalent to instant completion. Pure helper: duck-typed tasks.
        """
        if not skip_iids:
            return tasks
        skipped = {
            task.task_id
            for task in tasks
            if task.kind == "tile" and task.iid in skip_iids
        }
        if not skipped:
            return tasks
        kept = [task for task in tasks if task.task_id not in skipped]
        for task in kept:
            task.deps -= skipped
        return kept

    def _execute_dag(
        self,
        iids: list[str],
        edges: list,
        tiles: list[dict],
        ctx: dict,
        cb: PipelineCallbacks,
        configs: dict | None = None,
    ) -> tuple:
        """Run the DAG once; returns ``(outputs, tile_results, failed, tiles, metrics)``.

        The caller (single run or batch orchestrator) owns the final
        ``on_finished`` callback: mini-sessions suppress it per batch so the
        UI receives one aggregated completion at the end.
        """
        if len(tiles) >= 1_000 and cb.on_message:
            cb.on_message(
                f"Building task graph ({len(tiles):,} tiles)...", "info"
            )
        order = compile_pipeline(iids, edges)
        reused_tiles = getattr(self, "_reused_tiles", set()) or set()
        reused_barriers = getattr(self, "_reused_barriers", set()) or set()
        if tiles:
            worst_tile_m = max(
                max(
                    float(t.get("core_x_max", 0.0) - t.get("core_x_min", 0.0)),
                    float(t.get("core_y_max", 0.0) - t.get("core_y_min", 0.0)),
                )
                for t in tiles
            )
            if worst_tile_m > 0.0:
                active_nodes = [
                    (iid, self._modules.get(iid, iid))
                    for iid in order
                    if iid not in reused_tiles
                ]
                worker_count = max(
                    1, int(self._run_max_workers or default_workers())
                )
                configured_memory = (
                    int(self._run_memory_budget_bytes)
                    if self._run_memory_budget_bytes is not None
                    and int(self._run_memory_budget_bytes) > 0
                    else default_memory_budget_bytes()
                )
                grid_findings = _preflight.check_tile_grid_budgets(
                    active_nodes,
                    configs,
                    tile_size_m=worst_tile_m,
                    workers=worker_count,
                    budget_bytes=configured_memory,
                )
                for item in grid_findings:
                    if item["windowed_supported"]:
                        note = f"[Preflight] {item['message']}"
                        logger.info(note)
                        if cb.on_message:
                            cb.on_message(note, "info")
                        continue
                    logger.error(item["message"])
                    if cb.on_message:
                        cb.on_message(item["message"], "error")
                    if cb.on_node_status:
                        cb.on_node_status(item["iid"], "error")
                    raise ValueError(item["message"])
        tasks = build_dag(
            order, edges, tiles, ctx, modules=self._modules, configs=configs
        )
        # Replace reused barriers with a no-op that republishes the cached
        # payload; files were already materialized in the current session.
        # Skip tile tasks of effectively reused nodes outright: every role
        # reading their outputs reuses too, so nothing needs them. Skipped
        # ids are stripped from the remaining dependencies (equivalent to
        # instant completion); tile_results simply omits skipped tasks.
        tasks = self._drop_skipped_tile_tasks(tasks, reused_tiles)
        refined = []
        for task in tasks:
            if task.iid in reused_barriers and task.kind == "barrier":
                payload = self._reused_outputs.get(task.iid, {})
                task.fn = _noop_barrier
                task.args = (payload,)
            refined.append(task)
        tasks = refined
        self._prepare_progress(tasks)

        if cb.on_node_status:
            for iid in order:
                caps = self._node_caps(iid, configs)
                tile_work = caps.get("tile_task") and iid not in reused_tiles
                barrier_work = (
                    caps.get("barrier_task") or caps.get("consolidate_task")
                ) and iid not in reused_barriers
                if tile_work or barrier_work:
                    cb.on_node_status(iid, "processing")
        if cb.on_message:
            if tiles:
                cb.on_message(
                    f"Processing {len(tiles)} tiles in parallel "
                    f"({ctx.get('cell_size', 1.0):.0f} m cells)...",
                    "info",
                )
            else:
                cb.on_message("Processing inputs...", "info")

        _dl_stop = threading.Event()
        _dl_thread: threading.Thread | None = None
        if cb.on_download_progress is not None and self._session_dir is not None:
            from lynceus.processing.download_progress import (
                format_download_summary,
                read_active_downloads,
            )

            _dl_sess = self._session_dir
            _dl_art = self._artifacts_root(_dl_sess)

            def _poll_downloads() -> None:
                last_txt = ""
                while not _dl_stop.wait(0.4):
                    active = read_active_downloads(_dl_art) or read_active_downloads(
                        _dl_sess
                    )
                    txt = (
                        "  |  ".join(format_download_summary(e) for e in active[:2])
                        if active
                        else ""
                    )
                    if txt != last_txt:
                        last_txt = txt
                        try:
                            cb.on_download_progress(txt)
                        except Exception:
                            pass
                if last_txt:
                    try:
                        cb.on_download_progress("")
                    except Exception:
                        pass

            _dl_thread = threading.Thread(
                target=_poll_downloads, name="lynceus-dl-poll", daemon=True
            )
            _dl_thread.start()

        try:
            outputs, tile_results, failed, exec_stats = run_dag(
                self._pool,
                tasks,
                progress_callback=self._make_dag_progress(cb),
                cancel_flag=lambda: self._cancel.is_set(),
                pause_flag=lambda: not self._pause.is_set(),
                memory_budget_bytes=self._run_memory_budget_bytes,
                on_task_start=self._make_barrier_start(cb),
                on_barrier_done=self._make_barrier_done(cb),
                on_heartbeat=self._make_dag_heartbeat(cb),
            )
        finally:
            if _dl_thread is not None:
                _dl_stop.set()
                _dl_thread.join(timeout=1.0)

        self._emit_warnings(cb, outputs, tile_results)

        run_end_iso = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
        run_metrics = {
            **exec_stats,
            "start_iso": self._run_start_iso,
            "end_iso": run_end_iso,
            "session_dir": prov.normalize_path(self._session_dir)
            if self._session_dir is not None
            else "",
        }
        exec_summary = getattr(self, "_execution_summary", None)
        if exec_summary:
            run_metrics["execution_mode"] = exec_summary["execution_mode"]
            run_metrics["reused_nodes"] = list(exec_summary["reused_nodes"])
            run_metrics["tile_cache_hit"] = bool(exec_summary["tile_cache_hit"])
        self.last_metrics = run_metrics
        _telemetry._save_run_metrics(run_metrics, self._session_dir)
        self._last_outputs = dict(outputs)

        result = (outputs, tile_results, failed, tiles, run_metrics)
        cancelled = self._cancel.is_set()
        if cancelled:
            # Cancellation is not a task failure. Restore pending nodes to idle;
            # _cleanup emits the final cancellation message.
            self._session_state["pipeline_status"] = "cancelled"
            self._session_state["failed_nodes"] = sorted(self._node_failed)
            self._session_state["failure_reasons"] = dict(
                getattr(self, "_node_failures", {}) or {})
            self._save_session_state()
            self._update_session_meta("cancelled")
            if cb.on_node_status:
                for iid in list(self._node_task_total):
                    if iid not in self._node_failed:
                        cb.on_node_status(iid, "idle")
            return result

        # Persist barrier outputs in session state, keyed by instance ID.
        for iid, out in outputs.items():
            self._session_state.setdefault("node_outputs", {})[iid] = out
            self._session_state.setdefault("completed_nodes", []).append(iid)
        self._session_state["failed_nodes"] = sorted(self._node_failed)
        self._session_state["failure_reasons"] = dict(
            getattr(self, "_node_failures", {}) or {})
        self._session_state["pipeline_status"] = (
            "completed" if failed == 0 else "failed"
        )
        self._save_session_state()
        self._update_session_meta(
            "completed" if failed == 0 else "failed"
        )
        self._write_results(tile_results)

        # Persist barrier outputs under artifacts for cached republishing.
        ctx_root = Path(ctx.get("session_dir", ""))
        out_json = ctx_root / "node_outputs.json"
        try:
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(
                json.dumps(
                    self._session_state.get("node_outputs", {}),
                    default=str,
                ),
                encoding="utf-8",
            )
        except Exception as exc:
            logger.warning("Could not persist node_outputs: %s", exc)

        # Apply node-declared QGIS styles in the worker; reused products are
        # included because their files are already materialized.
        if failed == 0:
            _finalize._apply_qml(
                outputs, cb, configs, node_caps=self._node_caps
            )

        return result

    def _prepare_progress(self, tasks: list) -> None:
        self._last_tasks = tasks
        self._node_task_total = {}
        self._stage_total = {}
        for task in tasks:
            self._node_task_total[task.iid] = (
                self._node_task_total.get(task.iid, 0) + 1
            )
            if task.kind == "tile":
                self._stage_total[task.iid] = (
                    self._stage_total.get(task.iid, 0) + 1
                )
        self._node_task_done = {}
        self._stage_done = {}
        self._node_failed = set()
        # Run-scoped failure reasons ({iid: first line}): UI notices plus the
        # on-disk record (provenance/session_meta/results). Last reason wins
        # per iid across segment batches.
        self._node_failures = {}

    def _make_barrier_start(self, cb: PipelineCallbacks):
        """Announce barrier dispatches (phase indicator, not per-tile spam)."""

        def started(task) -> None:
            if getattr(task, "kind", None) != "barrier":
                return
            if cb.on_barrier_started:
                cb.on_barrier_started(task.iid)
            if cb.on_message:
                cb.on_message(
                    f"Merging {self._module_label(task.iid)}...", "info"
                )

        return started

    @staticmethod
    def _make_barrier_done(cb: PipelineCallbacks):
        """Publish each barrier payload at completion (incremental gallery)."""

        def done(task, result: dict) -> None:
            if cb.on_barrier_outputs:
                cb.on_barrier_outputs(task.iid, result)

        return done

    def _format_stage_progress(self) -> str:
        """Compact stage completion summary for live DAG progress and heartbeats."""
        items = list(self._stage_total.items())
        if not items:
            return ""
        done_stages = 0
        active: list[str] = []
        pending_count = 0
        for node_iid, total_n in items:
            cur = self._stage_done.get(node_iid, 0)
            if total_n > 0 and cur >= total_n:
                done_stages += 1
            elif cur > 0:
                active.append(f"{self._module_label(node_iid)} {cur}/{total_n}")
            else:
                pending_count += 1
        parts: list[str] = []
        if active:
            shown = active[:2]
            if len(active) > 2:
                shown.append(f"+{len(active) - 2} active")
            parts.append("  |  ".join(shown))
        summary = f"Stages {done_stages}/{len(items)}"
        if pending_count and not active:
            summary += f" ({pending_count} pending)"
        parts.insert(0, summary)
        return "  ·  ".join(parts)

    def _make_dag_heartbeat(self, cb: PipelineCallbacks):
        """Emit periodic activity updates while a slow tile or barrier runs."""
        from lynceus.processing.download_progress import (
            format_download_summary,
            read_active_downloads,
        )

        had_dl = [False]

        def heartbeat(
            done: int, total: int, in_flight: int, active_barriers: list[str]
        ) -> None:
            active_dl = []
            if self._session_dir is not None:
                active_dl = read_active_downloads(
                    self._artifacts_root(self._session_dir)
                )
                if not active_dl:
                    active_dl = read_active_downloads(self._session_dir)
            if active_dl:
                had_dl[0] = True
                dl_text = "  |  ".join(
                    format_download_summary(entry) for entry in active_dl[:2]
                )
                if cb.on_download_progress:
                    cb.on_download_progress(dl_text)
                elif cb.on_message:
                    cb.on_message(dl_text, "info")
            else:
                if had_dl[0] and cb.on_download_progress:
                    had_dl[0] = False
                    cb.on_download_progress("")
                if cb.on_message:
                    if active_barriers:
                        label = self._module_label(active_barriers[0])
                        cb.on_message(f"Merging {label}...", "info")
                    else:
                        summary = self._format_stage_progress()
                        if summary:
                            cb.on_message(f"{summary} ({in_flight} active)", "info")
            if cb.on_progress:
                cb.on_progress(done, total)

        return heartbeat

    def _make_dag_progress(self, cb: PipelineCallbacks):
        last_emit = [0.0]

        def progress(done: int, total: int, task, ok: bool, exc=None) -> None:
            iid = task.iid
            if ok:
                if iid in getattr(self, "_reused_barriers", set()):
                    # Reused barrier: do not overwrite "cached" with "done".
                    pass
                else:
                    self._node_task_done[iid] = (
                        self._node_task_done.get(iid, 0) + 1
                    )
                    if self._node_task_done[iid] >= self._node_task_total.get(
                        iid, 0
                    ):
                        if cb.on_node_status:
                            cb.on_node_status(iid, "done")
            elif iid not in self._node_failed:
                self._node_failed.add(iid)
                if cb.on_node_status:
                    cb.on_node_status(iid, "error")
                if exc is not None:
                    # The failure reason used to die in the worker log: the
                    # UI showed red with no cause. Real failures (not
                    # dependency cascades, which carry no exception) report
                    # their reason as a persistent error notice and keep it
                    # for the on-disk record.
                    reason = _failure_reason(exc)
                    if isinstance(exc, MemoryError):
                        reason += _telemetry._oom_hint(
                            task, self._run_memory_budget_bytes
                        )
                    self._node_failures[iid] = reason
                    if cb.on_message:
                        cb.on_message(
                            f"{self._node_display_name(iid)} failed: {reason}",
                            "error",
                        )
                else:
                    self._node_failures[iid] = "blocked by failed dependency"
            stage_finished = False
            if task.kind == "tile":
                done_stage = self._stage_done.get(iid, 0) + 1
                self._stage_done[iid] = done_stage
                stage_finished = done_stage >= self._stage_total.get(iid, 0)
            now = time.monotonic()
            should_emit = (
                task.kind != "tile"
                or not ok
                or done <= 1
                or done >= total
                or stage_finished
                or (now - last_emit[0]) >= 0.15
            )
            if not should_emit:
                return
            last_emit[0] = now
            if task.kind == "tile":
                if cb.on_message:
                    cb.on_message(self._format_stage_progress(), "info")
            elif cb.on_message:
                cb.on_message(f"Merged {self._module_label(iid)}", "info")

            if cb.on_progress:
                cb.on_progress(done, total)

        return progress

    _emit_warnings = staticmethod(_finalize._emit_warnings)
