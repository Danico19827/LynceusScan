# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Fingerprint and reuse helpers for the pipeline controller."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from pathlib import Path

import lynceus
from lynceus.nodes._paths import fs_safe_scope
from lynceus.nodes._variants import effective_specs
from lynceus.processing.steps import _port_id, compile_pipeline

_STREAM_IN_TYPES = frozenset({
    "point_cloud",
    "classified_point_cloud",
    "tiles",
    "dtm_tile",
    "dsm_tile",
})


def _module_source_files(module_id: str, config, registry=None) -> list[str]:
    """Short hashes of the node source file(s) for fingerprints."""
    from lynceus.plugins.registry import _module_spec_origin, manager

    registry = registry if registry is not None else manager
    paths: list[Path] = []
    try:
        info = registry.node_info(module_id)
    except Exception:
        info = None
    if info is not None and info.file_path:
        paths.append(Path(info.file_path))
    else:
        origin = _module_spec_origin(module_id)
        if origin is not None:
            paths.append(origin)
    if isinstance(config, dict):
        strategy = config.get("strategy")
        if isinstance(strategy, str) and strategy:
            try:
                variant = registry.variant_info(module_id, strategy)
            except Exception:
                variant = None
            variant_path = (variant or {}).get("path")
            if variant_path:
                paths.append(Path(variant_path))
    digests: list[str] = []
    for path in paths:
        try:
            digest = hashlib.sha1(path.read_bytes()).hexdigest()[:12]
        except OSError:
            continue
        if digest not in digests:
            digests.append(digest)
    return sorted(digests)


def _noop_barrier(payload: dict) -> dict:
    """Return a cached barrier payload without recomputing the node."""
    return payload


def _source_fingerprint(source_path: str) -> str:
    """Return a stable source fingerprint based on size and mtime."""
    st = Path(source_path).stat()
    return hashlib.sha1(f"{st.st_size}:{st.st_mtime}".encode()).hexdigest()[:16]


def _module_bundle_globs(
    module_id: str,
    config: dict | None = None,
    *,
    intermediate_ext: str = "laz",
):
    """Return artifact-relative output globs declared by a node."""

    def _normalize(globs: tuple) -> tuple:
        if intermediate_ext != "las":
            return globs
        return tuple(g.replace("/**/*.laz", "/**/*.las") for g in globs)

    try:
        specs = effective_specs(module_id, config)
    except Exception:
        specs = {}
    globs = specs.get("output_globs")
    if isinstance(globs, (list, tuple)) and globs:
        return _normalize(tuple(globs))
    name = module_id.rsplit(".", 1)[-1]
    if name == "classify_ground":
        return _normalize(("classified/**/*.laz",))
    if name == "generate_dtm":
        return ("dtm/**/*.tif", "dtm_mosaic.tif")
    if name == "generate_dsm":
        return ("dsm/**/*.tif", "dsm_mosaic.tif")
    if name == "generate_chm":
        return ("chm_mosaic.tif",)
    return ()


def _node_fingerprints(
    iids: list[str],
    edges: list,
    configs: dict | None,
    source_fps: dict[str, str],
    scope: str = "",
    seg_sig: str = "",
    *,
    modules: dict,
    registry,
    operator: dict | None,
    source_crss: dict[str, str] | None = None,
) -> dict[str, str]:
    """Compute per-node fingerprints in topological order."""
    order = compile_pipeline(iids, edges)
    input_edges_by_node: dict[str, list] = {}
    for edge in edges:
        input_edges_by_node.setdefault(edge[1], []).append(edge)

    fps: dict[str, str] = {}
    for iid in order:
        module_id = modules.get(iid, iid)
        comp = [
            f"ver:{getattr(lynceus, '__version__', '0')}",
            module_id,
            json.dumps(configs.get(iid, {}) if configs else {}, sort_keys=True),
        ]
        for src_file in _module_source_files(
            module_id,
            (configs or {}).get(iid),
            registry,
        ):
            comp.append(f"modsrc:{src_file}")
        in_edges = sorted(
            input_edges_by_node.get(iid, []),
            key=lambda e: (str(e[0]), _port_id(e[2]), _port_id(e[3])),
        )
        for src, _dst, out_p, in_p in in_edges:
            port_sig = f"{_port_id(out_p)}->{_port_id(in_p)}"
            if src in source_fps:
                comp.append(f"src:{source_fps[src]}:{port_sig}")
                if source_crss and source_crss.get(src):
                    comp.append(f"srccrs:{source_crss[src]}")
            elif src in fps:
                comp.append(f"{src}:{fps[src]}:{port_sig}")
        if scope:
            comp.append(f"scope:{scope}")
        if seg_sig:
            comp.append(f"segs:{seg_sig}")
        operator = operator or {}
        op_sig = f"{operator.get('name', '')}|{operator.get('org', '')}"
        if op_sig.strip("|"):
            comp.append(f"operator:{op_sig}")
        raw = "\n".join(comp)
        fps[iid] = hashlib.sha1(raw.encode()).hexdigest()[:16]
    return fps


def _scan_prov_dir(
    entry: Path,
    results: list,
    *,
    provenance_path=None,
) -> None:
    """Append ``(dir, provenance)`` for completed, or clean nodes of failed/cancelled runs."""
    meta_file = entry / "session_meta.json"
    status: str | None = None
    if meta_file.exists():
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            status = meta.get("pipeline_status")
        except (OSError, ValueError, TypeError):
            status = None
        if status not in (None, "completed", "failed", "cancelled"):
            return
    prov_file = (
        provenance_path(entry)
        if callable(provenance_path)
        else entry / "provenance.json"
    )
    if not prov_file.exists():
        return
    try:
        data = json.loads(prov_file.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return
    if not (isinstance(data, dict) and isinstance(data.get("nodes"), dict)):
        return
    if status in ("failed", "cancelled"):
        failed_ids: set[str] = set()
        state_file = entry / "session_state.json"
        if state_file.exists():
            try:
                state = json.loads(state_file.read_text(encoding="utf-8"))
                failed_ids = {str(i) for i in (state.get("failed_nodes") or [])}
            except (OSError, ValueError, TypeError):
                failed_ids = set()
        clean_nodes = {
            iid: node
            for iid, node in data["nodes"].items()
            if isinstance(node, dict)
            and str(iid) not in failed_ids
            and not node.get("error")
            and not node.get("incomplete")
        }
        if not clean_nodes:
            return
        data = {**data, "nodes": clean_nodes}
    results.append((entry, data))


def _prior_provenances(
    session_root,
    exclude_session: Path,
    default_root,
    *,
    scan=_scan_prov_dir,
):
    """Return previous-session provenance records, newest first."""
    base = Path(session_root) if session_root else default_root()
    results: list = []
    if not base.exists():
        return results
    for entry in base.iterdir():
        if not entry.is_dir() or entry == exclude_session:
            continue
        if not entry.name[:1].isdigit():
            continue
        scan(entry, results)
        lotes = entry / "lotes"
        if lotes.is_dir():
            for seg in sorted(lotes.iterdir()):
                if seg.is_dir():
                    scan(seg, results)
        final = entry / "final"
        if final.is_dir():
            scan(final, results)
    results.sort(key=lambda kv: kv[0].name, reverse=True)
    return results


def _find_reusable(
    candidates: list,
    consumed: set[int],
    module_id: str,
    fp: str,
):
    """Find a previous node with the same module and fingerprint."""
    for key, (prev_dir, entry) in enumerate(candidates):
        if key in consumed:
            continue
        if isinstance(entry, dict) and entry.get("module") == module_id:
            if entry.get("error") or entry.get("incomplete"):
                continue
            if entry.get("fp") == fp:
                consumed.add(key)
                return prev_dir, entry
    return None, None


def _bundle_complete(prev_dir, entry: dict) -> bool:
    """True when every recorded bundle file still exists upstream."""
    files = entry.get("files", []) if isinstance(entry, dict) else []
    if not files:
        return True
    prev_arts = Path(prev_dir) / "artifacts"
    return all((prev_arts / str(rel)).is_file() for rel in files)


def _rebase_payload(payload: dict, prev_dir, artifacts: Path) -> dict:
    """Rewrite republished session paths (relative or legacy absolute) to ``artifacts``."""
    prev_arts_path = Path(prev_dir) / "artifacts"
    prev_root = str(prev_arts_path)
    prev_posix = prev_arts_path.as_posix()
    new_root = str(artifacts)

    def _rebase(value):
        if isinstance(value, str):
            val_posix = value.replace("\\", "/")
            if val_posix == "artifacts":
                return new_root
            if val_posix.startswith("artifacts/"):
                sub = val_posix[len("artifacts/") :]
                return str(artifacts / Path(sub))
            if (
                value == prev_root
                or value.startswith(prev_root + "/")
                or value.startswith(prev_root + "\\")
            ):
                return new_root + value[len(prev_root) :]
            if value == prev_posix or value.startswith(prev_posix + "/"):
                sub = value[len(prev_posix) + 1 :] if len(value) > len(prev_posix) else ""
                return str(artifacts / Path(sub)) if sub else new_root
            return value
        if isinstance(value, list):
            return [_rebase(item) for item in value]
        if isinstance(value, tuple):
            return tuple(_rebase(item) for item in value)
        if isinstance(value, dict):
            return {key: _rebase(item) for key, item in value.items()}
        return value

    if not isinstance(payload, dict):
        return payload
    return {key: _rebase(value) for key, value in payload.items()}


def _split_hybrid_role_files(
    caps: dict, files: list[str]
) -> tuple[list, list]:
    finals = set((caps.get("output_files") or {}).values())
    if caps.get("session_file"):
        finals.add(caps["session_file"])
    barrier = [
        rel
        for rel in files
        if len(Path(rel).parts) <= 1
        or (len(Path(rel).parts) == 2 and Path(rel).parts[1] in finals)
    ]
    tile = [rel for rel in files if rel not in barrier]
    return barrier, tile


def _entry_role_files(caps: dict, files: list) -> tuple[list, list]:
    """Split recorded bundle files into barrier-need vs tile-need."""
    files = [str(rel) for rel in files or []]
    has_tile = bool((caps or {}).get("tile_task"))
    has_final = bool(
        (caps or {}).get("barrier_task")
        or (caps or {}).get("consolidate_task")
        or (caps or {}).get("input_file_key")
    )
    if has_final and not has_tile:
        return files, []
    if has_tile and not has_final:
        return [], files
    if has_tile and has_final:
        return _split_hybrid_role_files(caps, files)
    return [], []


def _effective_reuse(
    order: list,
    edges: list,
    matched: dict,
    configs: dict | None,
    *,
    node_caps,
    entry_role_files=_entry_role_files,
    stream_in_types=_STREAM_IN_TYPES,
) -> tuple[set, set]:
    """Decide effective reuse per role, consumers-first (reverse topo)."""
    configs = configs or {}
    has_tile: dict[str, bool] = {}
    has_barrier: dict[str, bool] = {}
    barrier_need: dict[str, list] = {}
    tile_need: dict[str, list] = {}
    prev_of: dict[str, Path] = {}
    for iid, (prev_dir, entry) in matched.items():
        try:
            caps = node_caps(iid, configs)
        except Exception:
            caps = {}
        needs = entry_role_files(
            caps,
            entry.get("files", []) if isinstance(entry, dict) else [],
        )
        has_barrier[iid] = bool(
            caps.get("barrier_task") or caps.get("consolidate_task")
        )
        has_tile[iid] = bool(caps.get("tile_task"))
        barrier_need[iid], tile_need[iid] = needs
        prev_of[iid] = prev_dir

    def _present(iid: str, rels: list) -> bool:
        arts = Path(prev_of[iid]) / "artifacts"
        return all((arts / rel).is_file() for rel in rels)

    def _barrier_present(iid: str) -> bool:
        if not _present(iid, barrier_need[iid]):
            return False
        _prev_dir, entry = matched[iid]
        output = entry.get("output") if isinstance(entry, dict) else None
        if not isinstance(output, dict):
            return True
        prev_base = Path(_prev_dir)
        prev_arts = prev_base / "artifacts"
        prev_arts_posix = prev_arts.as_posix()
        for value in output.values():
            if not isinstance(value, str) or not value:
                continue
            val_posix = value.replace("\\", "/")
            if val_posix.startswith("artifacts/") and len(val_posix) > len("artifacts/"):
                if not (prev_base / val_posix).is_file():
                    return False
                continue
            try:
                rel = Path(value).relative_to(prev_arts)
            except ValueError:
                try:
                    rel = Path(val_posix).relative_to(prev_arts_posix)
                except ValueError:
                    continue
            if rel != Path() and not (prev_arts / rel).is_file():
                return False
        return True

    barrier_reuse = {
        iid for iid in matched if has_barrier[iid] and _barrier_present(iid)
    }

    downstream: dict[str, list] = {}
    for src, dst, _out, in_t in edges:
        try:
            in_id = _port_id(in_t)
        except Exception:
            in_id = str(in_t)
        downstream.setdefault(src, []).append((dst, in_id))

    tile_reuse: set[str] = set()
    for iid in reversed(order):
        if iid not in matched or not has_tile[iid]:
            continue
        if _present(iid, tile_need[iid]):
            tile_reuse.add(iid)
            continue
        readers_ok = True
        if has_barrier[iid] and iid not in barrier_reuse:
            readers_ok = False
        if readers_ok:
            for dst, in_id in downstream.get(iid, []):
                if dst not in matched:
                    readers_ok = False
                    break
                if has_tile.get(dst) and dst not in tile_reuse:
                    readers_ok = False
                    break
                if (
                    has_barrier.get(dst)
                    and dst not in barrier_reuse
                    and in_id in stream_in_types
                ):
                    readers_ok = False
                    break
        if readers_ok:
            tile_reuse.add(iid)
    return tile_reuse, barrier_reuse


def _link_or_copy_file(src: Path, dst: Path) -> bool:
    if not src.is_file():
        return False
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            dst.unlink()
        os.link(str(src), str(dst))
        return True
    except OSError:
        try:
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(str(src), str(dst))
                return True
        except OSError:
            pass
    return False


_TILE_ID_TAG = re.compile(r"^([0-9a-f]{8})_[cC]\d{4}_[rR]\d{4}")


def _owned_bundle_files(rel_paths, tag: str) -> list[str]:
    """Keep only the files one instance's tile domain produced.

    Bundle globs are module-wide, so two live instances of the same module that
    share a stream directory (disjoint tile domains keep the legacy unscoped
    layout) record each other's tiles in their bundles. Tile ids carry the
    source tag, so an instance's files are still identifiable; named products
    (mosaics, merges, exports and their sidecars) pass through untouched.
    """
    rels = list(rel_paths or [])
    if not tag:
        return rels
    kept = []
    for rel in rels:
        match = _TILE_ID_TAG.match(Path(rel).name.split(".")[0])
        if not match or match.group(1) == tag:
            kept.append(rel)
    return kept


def _materialize_bundle(
    prev_dir: Path, artifacts: Path, entry: dict
) -> list[str]:
    """Materialize a node's products (and any companion sidecars) from a previous session."""
    rel_paths = entry.get("files", [])
    if not rel_paths:
        return []
    prev_arts = prev_dir / "artifacts"
    done = []
    for rel in rel_paths:
        src = prev_arts / rel
        dst = artifacts / rel
        if _link_or_copy_file(src, dst):
            done.append(rel)
            for s_src, s_dst in (
                (src.with_suffix(".meta.json"), dst.with_suffix(".meta.json")),
                (Path(f"{src}.meta.json"), Path(f"{dst}.meta.json")),
                (src.with_suffix(".qml"), dst.with_suffix(".qml")),
                (src.with_suffix(".bands.json"), dst.with_suffix(".bands.json")),
            ):
                if s_src != src and s_src.is_file():
                    _link_or_copy_file(s_src, s_dst)
    return done


def _module_bundle_files(
    artifacts: Path,
    module_id: str,
    config: dict | None = None,
    iid: str | None = None,
    exclude_iids: set[str] | frozenset[str] = frozenset(),
    *,
    bundle_globs=None,
    intermediate_ext: str = "laz",
) -> list[str]:
    """List artifact files emitted by a node for the provenance manifest."""
    if bundle_globs is None:
        globs = list(
            _module_bundle_globs(
                module_id, config, intermediate_ext=intermediate_ext
            )
        )
    else:
        globs = list(bundle_globs(module_id, config))
    safe_iid = fs_safe_scope(iid) if iid else ""
    if safe_iid:
        extra = []
        for glob in globs:
            if "/" in glob:
                head, tail = glob.split("/", 1)
                extra.append(f"{head}/{safe_iid}/{tail}")
            else:
                extra.append(f"{safe_iid}/{glob}")
        globs.extend(extra)
    rels = []
    for glob in globs:
        for p in artifacts.glob(glob):
            if p.is_file():
                rels.append(str(p.relative_to(artifacts)).replace("\\", "/"))
    foreign = {fs_safe_scope(x) for x in (exclude_iids or ()) if x} - (
        {safe_iid} if safe_iid else set()
    )
    if foreign:
        kept = []
        for rel in rels:
            parts = Path(rel).parts
            if parts[0] in foreign:
                continue
            if len(parts) > 2 and parts[1] in foreign:
                continue
            kept.append(rel)
        rels = kept
    return sorted(set(rels))


def _provenance_bundle_files(
    artifacts: Path,
    module_id: str,
    config: dict | None,
    iid: str,
    exclude_iids: set[str] | frozenset[str] = frozenset(),
    *,
    bundle_files=None,
    reused_iids: set[str] | frozenset[str],
    reused_prev: dict | None,
) -> list[str]:
    """Artifact files recorded for a node in provenance.json."""
    if bundle_files is None:
        files = _module_bundle_files(
            artifacts, module_id, config, iid, exclude_iids
        )
    else:
        files = bundle_files(artifacts, module_id, config, iid, exclude_iids)
    if not files and iid in reused_iids:
        prev = (reused_prev or {}).get(iid)
        if prev:
            _prev_dir, prev_entry = prev
            files = [
                str(rel).replace("\\", "/")
                for rel in (prev_entry.get("files", []) or [])
            ]
    return files


def summarize_execution_mode(
    order: list[str],
    configs: dict | None,
    reused_tiles: set[str] | frozenset[str],
    reused_barriers: set[str] | frozenset[str],
    *,
    node_caps,
    modules: dict[str, str] | None = None,
    tiles_from_cache: bool = False,
) -> dict:
    """Classify a batch run as ``cache_only``, ``partial_cache``, or ``full_recompute``."""
    computable: list[str] = []
    reused_set: set[str] = set()
    fully_reused_set: set[str] = set()
    cfgs = configs or {}
    mod_map = modules or {}

    for iid in order:
        try:
            caps = node_caps(iid, cfgs) or {}
        except Exception:
            caps = {}
        has_tile = bool(caps.get("tile_task"))
        has_barrier = bool(caps.get("barrier_task") or caps.get("consolidate_task"))
        if not (has_tile or has_barrier):
            continue
        computable.append(iid)
        is_fully_reused = (not has_tile or iid in reused_tiles) and (
            not has_barrier or iid in reused_barriers
        )
        is_any_reused = (has_tile and iid in reused_tiles) or (
            has_barrier and iid in reused_barriers
        )
        if is_any_reused:
            reused_set.add(iid)
        if is_fully_reused:
            fully_reused_set.add(iid)

    reused_nodes = sorted(reused_set)
    computed_nodes = sorted(iid for iid in computable if iid not in fully_reused_set)
    if computable and len(fully_reused_set) == len(computable):
        mode = "cache_only"
    elif reused_nodes or bool(tiles_from_cache):
        mode = "partial_cache"
    else:
        mode = "full_recompute"

    return {
        "execution_mode": mode,
        "reused_nodes": reused_nodes,
        "reused_node_modules": {
            iid: str(mod_map.get(iid, iid)) for iid in reused_nodes
        },
        "computed_nodes": computed_nodes,
        "computable_count": len(computable),
        "reused_count": len(fully_reused_set),
        "tile_cache_hit": bool(tiles_from_cache),
    }
