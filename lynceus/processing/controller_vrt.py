# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Independent-segment VRT helpers for the pipeline controller."""

from __future__ import annotations

import json
from pathlib import Path


def _segment_raster_groups(segment_output_payloads, seg_dirs, barrier_iids):
    """Group per-segment barrier rasters by segment-relative path."""
    groups: dict[str, list] = {}
    for payloads, seg_dir in zip(segment_output_payloads, seg_dirs, strict=False):
        if not isinstance(payloads, dict):
            continue
        for iid, payload in sorted(payloads.items()):
            if iid not in barrier_iids or not isinstance(payload, dict):
                continue
            seen: set[str] = set()
            for value in payload.values():
                if not isinstance(value, str) or not value:
                    continue
                if Path(value).suffix.lower() not in (".tif", ".tiff"):
                    continue
                if value in seen or not Path(value).is_file():
                    continue
                seen.add(value)
                try:
                    rel = Path(value).relative_to(seg_dir).as_posix()
                except ValueError:
                    continue
                groups.setdefault(rel, []).append((iid, value))
    return {
        rel: members
        for rel, members in sorted(groups.items())
        if len(members) > 1
    }


def _barrier_iids(modules: dict, node_caps, configs: dict) -> set[str]:
    barrier_iids = set()
    for iid in modules:
        try:
            caps = node_caps(iid, configs)
        except Exception:
            continue
        if caps.get("barrier_task") or caps.get("consolidate_task"):
            barrier_iids.add(iid)
    return barrier_iids


def _build_one_segment_vrt(
    session_dir: Path,
    final_dir: Path,
    rel: str,
    members: list,
    outputs: dict,
    counters: dict[str, int],
    cb,
    build_vrt_mosaic,
    qml_style,
) -> None:
    producers = sorted({iid for iid, _ in members})
    producer = producers[0]
    out = final_dir / Path(rel).parent / (Path(rel).stem + ".vrt")
    try:
        res = build_vrt_mosaic([p for _, p in members], out)
    except Exception as exc:
        res = {"skipped": str(exc)}
    if "skipped" in res:
        if cb.on_message:
            cb.on_message(
                f"Independent segments: no VRT for {rel} "
                f"({res['skipped']}); segment products stay separate.",
                "warning",
            )
        return
    try:
        out.with_suffix(".meta.json").write_text(
            json.dumps(
                {
                    "vrt_sources": [
                        Path(p).relative_to(session_dir).as_posix()
                        for _, p in members
                    ],
                    "generator": "lynceus independent-segments VRT",
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    except (OSError, ValueError):
        pass
    src_qmls = [
        str(Path(p).with_suffix(".qml"))
        for _, p in members
        if Path(p).with_suffix(".qml").is_file()
    ]
    qml_style.generate_vrt_qml(str(out), src_qmls)
    slot = counters.get(producer, 0)
    counters[producer] = slot + 1
    key = "vrt_mosaic" if slot == 0 else f"vrt_mosaic_{slot + 1}"
    payload = outputs.get(producer)
    if not isinstance(payload, dict):
        payload = {}
        outputs[producer] = payload
    payload[key] = str(out)
    if cb.on_message:
        cb.on_message(
            f"Independent segments: virtual mosaic {out.name} "
            f"over {len(members)} segment product(s).",
            "info",
        )


def _build_segment_vrts(
    session_dir: Path,
    segments: list,
    segment_output_payloads: list,
    outputs: dict,
    configs: dict,
    cb,
    *,
    modules: dict,
    node_caps,
) -> None:
    """Write one mosaic VRT per per-segment barrier raster."""
    from lynceus.processing import qml_style
    from lynceus.processing.raster import build_vrt_mosaic

    seg_dirs = [
        session_dir / "lotes" / f"segment_{k:04d}"
        for k in range(len(segments))
    ]
    barrier_iids = _barrier_iids(modules, node_caps, configs)
    groups = _segment_raster_groups(
        segment_output_payloads, seg_dirs, barrier_iids
    )
    if not groups:
        return
    final_dir = session_dir / "final"
    counters: dict[str, int] = {}
    for rel, members in groups.items():
        _build_one_segment_vrt(
            session_dir,
            final_dir,
            rel,
            members,
            outputs,
            counters,
            cb,
            build_vrt_mosaic,
            qml_style,
        )
