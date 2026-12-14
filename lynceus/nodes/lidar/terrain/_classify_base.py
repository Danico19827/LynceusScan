# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Shared ground-classification tile runner (no NODE_ID: ignored by discovery).

Every Classify Ground strategy variant (PMF/CSF/SMRF) funnels its tile
through ``run_ground_classification`` with its own ground-mask function.
The two-pass streaming I/O (single decode, compact retention, incremental
write, empty-tile propagation) lives here once; methods differ only in
how the mask is computed.
"""

from __future__ import annotations

from pathlib import Path


def _should_use_one_pass(src: str, header, ctx: dict) -> bool:
    """True when retaining chunk records avoids a second full LAZ decode safely."""
    if ctx.get("_force_two_pass"):
        return False
    if not str(src).lower().endswith(".laz"):
        return False
    n_pts = int(getattr(header, "point_count", 0) or 0)
    rec_bytes = int(getattr(getattr(header, "point_format", None), "size", 0) or 0)
    if n_pts <= 0 or rec_bytes <= 0:
        return False
    est_raw = n_pts * rec_bytes
    if est_raw > 200 * 1024 * 1024:
        return False
    worker_budget = ctx.get("_raster_grid_memory_budget_bytes")
    if worker_budget is not None:
        try:
            budget_i = int(worker_budget)
        except (TypeError, ValueError):
            budget_i = 0
        if budget_i > 0 and est_raw > max(128 * 1024 * 1024, budget_i // 4):
            return False
    est_xyz = n_pts * 24
    try:
        import os
        import psutil

        avail = int(psutil.virtual_memory().available)
        est_workers = max(1, min(os.cpu_count() or 4, 6))
    except Exception:
        return False
    return avail >= (est_raw + est_xyz) * est_workers + 1_500_000_000


def run_ground_classification(
    tile: dict, ctx: dict, mask_fn, node_id: str = ""
) -> dict:
    """Classify one tile with ``mask_fn(x, y, z) -> bool ground array``."""
    import laspy
    import numpy as np

    from lynceus.nodes._point_source import point_src, write_clean_laz
    from lynceus.processing import provenance
    from lynceus.processing.tiler import _laz_backend

    out_path = _classified_path(tile, ctx)
    out = Path(out_path)
    if out.exists():
        return {"tile_id": tile["tile_id"], "node": node_id, "output": out_path}

    prov_doc = provenance.build_provenance(ctx, out.name)
    out.parent.mkdir(parents=True, exist_ok=True)

    src = point_src(tile, ctx)
    backend = _laz_backend()
    output_class = int(ctx.get("output_class", 2))

    # Pass 1: single decode retaining compact x/y/z (~24 B/pt), plus raw
    # point records when the adaptive 1-pass guard confirms plenty of headroom.
    # Otherwise original classes stream from a second pass so RAM stays bounded.
    xs: list = []
    ys: list = []
    zs: list = []
    oks: list = []
    raw_chunks: list = []
    with laspy.open(src, laz_backend=backend) as reader:
        header = reader.header
        if "classification" not in header.point_format.dimension_names:
            raise RuntimeError(
                f"{tile['tile_id']}: source has no classification dimension"
            )
        has_withheld = "withheld" in header.point_format.dimension_names
        use_one_pass = _should_use_one_pass(src, header, ctx)
        for chunk in reader.chunk_iterator(2_000_000):
            xs.append(np.asarray(chunk.x))
            ys.append(np.asarray(chunk.y))
            zs.append(np.asarray(chunk.z))
            if has_withheld:
                oks.append(~np.asarray(chunk.withheld, dtype=bool))
            if use_one_pass:
                raw_chunks.append(np.asanyarray(chunk.array))
        scales = header.scales.copy()
        offsets = header.offsets.copy()
        point_format = header.point_format
        version = header.version

    total = sum(a.size for a in xs)
    if total == 0:
        raw_chunks.clear()
        empty = laspy.ScaleAwarePointRecord.zeros(
            0, point_format=point_format, scales=scales, offsets=offsets
        ).array
        write_clean_laz(out_path, empty, header, scales, offsets, metadata=prov_doc)
        return {
            "tile_id": tile["tile_id"],
            "node": node_id,
            "output": out_path,
            "warnings": [
                f"{tile['tile_id']}: no points in source tile; empty classified tile written"
            ],
        }

    # float64 (native scaled coords): minimum.at-style reductions run on
    # the fast path; mixing dtypes activates NumPy's slow path.
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    z = np.concatenate(zs)
    del xs, ys, zs

    if oks:
        ok = np.concatenate(oks)
        del oks
        ground = np.zeros(total, dtype=bool)
        if ok.any():
            ground[ok] = mask_fn(x[ok], y[ok], z[ok])
        else:
            # Everything withheld: nothing to classify; the cloud travels
            # through unchanged (never labeled as ground).
            import shutil

            raw_chunks.clear()
            shutil.copy2(src, out_path)
            provenance.write_sidecar(out_path, prov_doc, {"copied_from": str(src)})
            del x, y, z
            return {
                "tile_id": tile["tile_id"],
                "node": node_id,
                "output": out_path,
                "warnings": [
                    f"{tile['tile_id']}: all points withheld; "
                    "nothing classified"
                ],
            }
    else:
        ground = mask_fn(x, y, z)
    del x, y, z

    new_header = laspy.LasHeader(version=version, point_format=point_format)
    new_header.offsets = offsets
    new_header.scales = scales
    provenance.copy_product_vlrs(new_header, header)
    provenance.copy_header_identity(new_header, header)
    provenance.fill_las_header(new_header, prov_doc)

    # Write labeled points: reuse buffered chunks in 1-pass mode, or stream
    # deterministically from disk in 2-pass mode for huge tiles / low RAM.
    offset = 0
    if use_one_pass:
        with laspy.open(
            str(out), mode="w", header=new_header, laz_backend=backend
        ) as writer:
            for idx, raw_arr in enumerate(raw_chunks):
                raw_chunks[idx] = None
                n = len(raw_arr)
                gm = ground[offset : offset + n]
                assert n == gm.size, "chunking diverged between classify passes"
                offset += n
                record = laspy.ScaleAwarePointRecord(
                    raw_arr,
                    point_format,
                    scales=scales,
                    offsets=offsets,
                )
                record.classification[gm] = output_class
                writer.write_points(record)
        assert offset == ground.size, "classify passes covered different points"
    else:
        with laspy.open(src, laz_backend=backend) as reader:
            with laspy.open(
                str(out), mode="w", header=new_header, laz_backend=backend
            ) as writer:
                for chunk in reader.chunk_iterator(2_000_000):
                    n = len(chunk.array)
                    gm = ground[offset : offset + n]
                    assert n == gm.size, "chunking diverged between classify passes"
                    offset += n
                    record = laspy.ScaleAwarePointRecord(
                        np.asanyarray(chunk.array),
                        point_format,
                        scales=scales,
                        offsets=offsets,
                    )
                    record.classification[gm] = output_class
                    writer.write_points(record)
        assert offset == ground.size, "classify passes covered different points"

    return {"tile_id": tile["tile_id"], "node": node_id, "output": out_path}


def _classified_path(tile: dict, ctx: dict) -> str:
    """Return the output path for a classified tile.

    Uses the run's intermediate extension (``ctx["intermediate_ext"]``,
    default ``laz``)."""
    from lynceus.nodes._paths import scoped_dir

    ext = ctx.get("intermediate_ext", "laz")
    return str(scoped_dir(ctx, "classified") / f"{tile['tile_id']}.{ext}")
