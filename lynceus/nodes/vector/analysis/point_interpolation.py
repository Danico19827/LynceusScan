# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Node -- Point Interpolation (IDW, Linear TIN, RBF + cross-validation metrics)."""

from __future__ import annotations

import csv
import math
from pathlib import Path

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "lynceus.nodes.vector.analysis.point_interpolation"
NODE_NAME = "Point Interpolation"
NODE_CATEGORY = "Geospatial/Vector"
NODE_SUBCATEGORY = "Analysis"

NODE_DESCRIPTION = (
    "<b>Point Interpolation</b> -- Continuous Surface from Sample Points<br><br>"
    "Interpolates a numeric attribute (soil nutrients, pH, yield, elevation, "
    "rainfall, or biomass) from scattered sample points into a georeferenced "
    "GeoTIFF raster using <code>IDW</code>, <code>Linear TIN</code>, or "
    "<code>Radial Basis Function (RBF)</code>, and reports leave-one-out or "
    "k-fold cross-validation accuracy (<code>RMSE</code>, <code>MAE</code>, "
    "<code>Bias</code>, <code>R²</code>) in a CSV table.<br><br>"
    "<b>How it works:</b> Extracts valid sample coordinates (averaging exact "
    "duplicate locations), evaluates the chosen spatial interpolator across the "
    "grid in memory-safe chunks, optionally clips to an <b>AOI Boundary</b> "
    "polygon, and writes both the GeoTIFF and cross-validation metrics CSV.<br><br>"
    "<b>Tips:</b> Wire a parcel boundary into <b>AOI Boundary</b> to restrict "
    "predictions cleanly inside the field, and inspect <b>CV Metrics</b> to "
    "compare IDW vs. RBF accuracy."
)

INPUTS = (
    PortDef(PortType.VECTOR, name="Sample Points"),
    PortDef(PortType.VECTOR, name="AOI Boundary", required=False),
)
OUTPUTS = (
    PortType.RASTER,
    PortDef(PortType.TABLE, name="CV Metrics"),
)

_METHODS = ("idw", "linear", "rbf")
_RBF_KERNELS = ("thin_plate_spline", "multiquadric", "linear", "cubic", "gaussian")
_CV_MODES = ("loo", "kfold", "none")
_MAX_GRID_CELLS = 100_000_000
_EVAL_CHUNK = 65_536
_LOO_HEAVY_CAP = 500

PROCESSING_SPECS = {
    "barrier_task": "barrier_point_interpolation",
    "input_ports": ("vector", "vector"),
    "output_ports": ("raster", "table"),
    "output_files": {
        "raster": "interpolated_surface.tif",
        "table": "interpolation_cv.csv",
    },
    "output_port": "raster",
    "output_globs": ("interpolated_surface.tif", "interpolation_cv.csv"),
    "memory_factor": 2.5,
    "config_schema": {
        "value_field": {
            "type": "str",
            "default": "",
            "label": "Numeric value column",
            "description": "Exact name of the numeric attribute column to interpolate (e.g. nitrogen, ph, elevation).",
            "impact": "Required; features with missing or non-numeric values in this column are skipped.",
            "group": "Interpolation",
        },
        "method": {
            "type": "str",
            "default": "idw",
            "label": "Interpolation method",
            "options": [
                ("Inverse Distance Weighting (IDW)", "idw"),
                ("Linear TIN (Delaunay triangulation)", "linear"),
                ("Radial Basis Function (RBF)", "rbf"),
            ],
            "option_hints": {
                "idw": "Fast local distance-weighted average that never overshoots sample min/max values.",
                "linear": "Piecewise linear interpolation over Delaunay triangles inside the sample convex hull.",
                "rbf": "Smooth continuous surface via scipy RBFInterpolator; handles smooth environmental gradients well.",
            },
            "description": "Spatial interpolation algorithm used to predict grid cell values.",
            "impact": "Controls surface smoothness, extrapolation behavior, and cross-validation accuracy.",
            "group": "Interpolation",
        },
        "resolution": {
            "type": "float",
            "default": 5.0,
            "minimum": 1e-6,
            "maximum": 100_000.0,
            "label": "Output pixel size (CRS units)",
            "description": "Raster cell resolution in the input layer's coordinate units.",
            "impact": "Smaller pixels give finer detail but increase grid size and computation time quadratically.",
            "group": "Grid",
        },
        "power": {
            "type": "float",
            "default": 2.0,
            "minimum": 0.5,
            "maximum": 10.0,
            "label": "IDW distance power",
            "description": "Exponent controlling how rapidly sample weight decays with distance.",
            "impact": "Higher power gives sharper local peaks near sample points; lower power produces smoother surfaces.",
            "group": "IDW",
            "visible_when": {"method": "idw"},
        },
        "neighbors": {
            "type": "int",
            "default": 12,
            "minimum": 1,
            "maximum": 200,
            "label": "Nearest neighbors (k)",
            "description": "Maximum number of closest sample points averaged for each grid cell.",
            "impact": "More neighbors smooth out local noise; fewer neighbors preserve sharp local changes.",
            "group": "IDW",
            "visible_when": {"method": "idw"},
        },
        "rbf_kernel": {
            "type": "str",
            "default": "thin_plate_spline",
            "label": "RBF kernel",
            "options": [
                ("Thin Plate Spline", "thin_plate_spline"),
                ("Multiquadric", "multiquadric"),
                ("Linear", "linear"),
                ("Cubic", "cubic"),
                ("Gaussian", "gaussian"),
            ],
            "option_hints": {
                "thin_plate_spline": "Smooth minimum-curvature surface (recommended default for soil/terrain).",
                "multiquadric": "Smooth hyperbolic surface with automatic shape scaling.",
                "linear": "Piecewise radial linear basis with minimal oscillation.",
                "cubic": "Smooth cubic spline surface.",
                "gaussian": "Localized bell-shaped kernel with automatic scale estimation.",
            },
            "description": "Radial basis function kernel passed to scipy.interpolate.RBFInterpolator.",
            "impact": "Shapes how strongly distant points influence local predictions.",
            "group": "RBF",
            "visible_when": {"method": "rbf"},
        },
        "rbf_smoothing": {
            "type": "float",
            "default": 0.0,
            "minimum": 0.0,
            "maximum": 1_000_000.0,
            "label": "RBF smoothing factor",
            "description": "Non-negative regularization parameter (0 = exact fit through every sample point).",
            "impact": "Increase slightly (e.g. 0.1–1.0) to damp noisy field measurements.",
            "group": "RBF",
            "advanced": True,
            "visible_when": {"method": "rbf"},
        },
        "cv_mode": {
            "type": "str",
            "default": "loo",
            "label": "Cross-validation mode",
            "options": [
                ("Leave-One-Out (LOO)", "loo"),
                ("K-Fold cross-validation", "kfold"),
                ("None (skip validation)", "none"),
            ],
            "option_hints": {
                "loo": "Holds out each sample point once to measure out-of-sample RMSE and MAE.",
                "kfold": "Splits samples into K deterministic folds for fast validation on larger datasets.",
                "none": "Skips cross-validation to save time on very large point sets.",
            },
            "description": "Validation strategy used to estimate interpolation error.",
            "impact": "Populates RMSE, MAE, Bias, and R² in the CV Metrics CSV table and sidecar metadata.",
            "group": "Validation",
        },
        "cv_folds": {
            "type": "int",
            "default": 5,
            "minimum": 2,
            "maximum": 20,
            "label": "Number of CV folds (K)",
            "description": "Number of folds used for K-Fold cross-validation.",
            "impact": "5 or 10 folds give reliable error estimates with low compute overhead.",
            "group": "Validation",
            "visible_when": {"cv_mode": "kfold"},
        },
        "nodata_value": {
            "type": "float",
            "default": -9999.0,
            "minimum": -1_000_000_000.0,
            "maximum": 1_000_000_000.0,
            "label": "GeoTIFF No-data value",
            "description": "Value written outside the AOI polygon or outside the Delaunay convex hull.",
            "impact": "Keep -9999.0 for QGIS transparency and standard raster compatibility.",
            "group": "Advanced",
            "advanced": True,
        },
    },
}


def _deduplicate_points(xy, z):
    """Average coincident (x, y) coordinates so interpolators stay well-conditioned."""
    import numpy as np

    uniq_xy, inv = np.unique(xy, axis=0, return_inverse=True)
    if len(uniq_xy) == len(xy):
        return xy, z, 0
    sums = np.bincount(inv, weights=z)
    counts = np.bincount(inv)
    return uniq_xy, (sums / counts).astype(np.float64), int(len(xy) - len(uniq_xy))


def _auto_rbf_epsilon(xy) -> float:
    import numpy as np
    from scipy.spatial import cKDTree

    if len(xy) < 2:
        return 1.0
    tree = cKDTree(xy)
    dists, _ = tree.query(xy, k=2)
    nn = dists[:, 1]
    med = float(np.median(nn[nn > 0.0])) if bool((nn > 0.0).any()) else 1.0
    return 1.0 / max(med, 1e-6)


def _fit_and_predict(
    train_xy,
    train_z,
    query_xy,
    *,
    method: str,
    power: float,
    neighbors: int,
    rbf_kernel: str,
    rbf_smoothing: float,
):
    """Evaluate the requested interpolator on ``query_xy`` returning float64 array."""
    import numpy as np
    from scipy.interpolate import LinearNDInterpolator, RBFInterpolator
    from scipy.spatial import QhullError, cKDTree

    n_train = len(train_xy)
    if n_train == 0:
        return np.full(len(query_xy), np.nan, dtype=np.float64)

    if method == "idw":
        k = min(max(1, neighbors), n_train)
        tree = cKDTree(train_xy)
        out = np.empty(len(query_xy), dtype=np.float64)
        for start in range(0, len(query_xy), _EVAL_CHUNK):
            end = min(len(query_xy), start + _EVAL_CHUNK)
            dists, idxs = tree.query(query_xy[start:end], k=k)
            if k == 1:
                out[start:end] = train_z[idxs]
                continue
            exact = dists[:, 0] == 0.0
            with np.errstate(divide="ignore", invalid="ignore"):
                weights = 1.0 / np.power(np.where(dists == 0.0, 1.0, dists), power)
                vals = np.sum(weights * train_z[idxs], axis=1) / np.sum(weights, axis=1)
            if bool(exact.any()):
                vals[exact] = train_z[idxs[exact, 0]]
            out[start:end] = vals
        return out

    if method == "linear":
        if n_train < 3:
            raise RuntimeError(
                "Point Interpolation (linear): at least 3 non-collinear sample points are required."
            )
        try:
            interp = LinearNDInterpolator(train_xy, train_z, fill_value=np.nan)
        except QhullError as exc:
            raise RuntimeError(
                f"Point Interpolation (linear): Delaunay triangulation failed ({exc})."
            ) from exc
        out = np.empty(len(query_xy), dtype=np.float64)
        for start in range(0, len(query_xy), _EVAL_CHUNK):
            end = min(len(query_xy), start + _EVAL_CHUNK)
            out[start:end] = interp(query_xy[start:end])
        return out

    if method == "rbf":
        if n_train < 3:
            raise RuntimeError(
                "Point Interpolation (rbf): at least 3 sample points are required."
            )
        kwargs: dict = {
            "kernel": rbf_kernel,
            "smoothing": float(rbf_smoothing),
        }
        if rbf_kernel in ("multiquadric", "gaussian"):
            kwargs["epsilon"] = _auto_rbf_epsilon(train_xy)
        try:
            interp = RBFInterpolator(train_xy, train_z, **kwargs)
        except Exception as exc:
            raise RuntimeError(
                f"Point Interpolation (rbf): failed to fit RBFInterpolator ({exc})."
            ) from exc
        out = np.empty(len(query_xy), dtype=np.float64)
        for start in range(0, len(query_xy), _EVAL_CHUNK):
            end = min(len(query_xy), start + _EVAL_CHUNK)
            out[start:end] = interp(query_xy[start:end])
        return out

    raise RuntimeError(f"Point Interpolation: unsupported method {method!r}")


def _run_cross_validation(
    xy,
    z,
    *,
    method: str,
    power: float,
    neighbors: int,
    rbf_kernel: str,
    rbf_smoothing: float,
    cv_mode: str,
    cv_folds: int,
    warnings: list[str],
) -> dict:
    import numpy as np
    from scipy.spatial import cKDTree

    n = len(xy)
    empty_res = {
        "cv_mode_used": cv_mode,
        "n_evaluated": 0,
        "rmse": None,
        "mae": None,
        "bias": None,
        "r2": None,
    }
    if cv_mode == "none" or n < 2:
        return empty_res

    effective_mode = cv_mode
    if effective_mode == "loo" and method in ("rbf", "linear") and n > _LOO_HEAVY_CAP:
        effective_mode = "kfold"
        cv_folds = 10
        warnings.append(
            f"Point Interpolation: switched LOO to 10-fold CV for {n} points with {method.upper()}."
        )

    preds = np.full(n, np.nan, dtype=np.float64)

    if effective_mode == "loo":
        if method == "idw":
            k = min(max(1, neighbors) + 1, n)
            tree = cKDTree(xy)
            dists, idxs = tree.query(xy, k=k)
            if k >= 2:
                d_nb = dists[:, 1:]
                i_nb = idxs[:, 1:]
                with np.errstate(divide="ignore", invalid="ignore"):
                    w = 1.0 / np.power(np.where(d_nb == 0.0, 1e-12, d_nb), power)
                    preds = np.sum(w * z[i_nb], axis=1) / np.sum(w, axis=1)
        else:
            if n < 4:
                return empty_res
            for i in range(n):
                mask = np.ones(n, dtype=bool)
                mask[i] = False
                try:
                    preds[i] = _fit_and_predict(
                        xy[mask],
                        z[mask],
                        xy[i : i + 1],
                        method=method,
                        power=power,
                        neighbors=neighbors,
                        rbf_kernel=rbf_kernel,
                        rbf_smoothing=rbf_smoothing,
                    )[0]
                except RuntimeError:
                    preds[i] = np.nan
    else:
        k_folds = min(max(2, cv_folds), n)
        rng = np.random.default_rng(42)
        perm = rng.permutation(n)
        folds = np.array_split(perm, k_folds)
        for fold in folds:
            if len(fold) == 0:
                continue
            train_mask = np.ones(n, dtype=bool)
            train_mask[fold] = False
            if int(train_mask.sum()) < (3 if method in ("linear", "rbf") else 1):
                continue
            try:
                preds[fold] = _fit_and_predict(
                    xy[train_mask],
                    z[train_mask],
                    xy[fold],
                    method=method,
                    power=power,
                    neighbors=neighbors,
                    rbf_kernel=rbf_kernel,
                    rbf_smoothing=rbf_smoothing,
                )
            except RuntimeError:
                preds[fold] = np.nan

    valid = np.isfinite(preds) & np.isfinite(z)
    n_eval = int(valid.sum())
    if n_eval == 0:
        return {**empty_res, "cv_mode_used": effective_mode}

    err = preds[valid] - z[valid]
    rmse = float(math.sqrt(float(np.mean(err ** 2))))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    ss_res = float(np.sum(err ** 2))
    z_val = z[valid]
    ss_tot = float(np.sum((z_val - float(np.mean(z_val))) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0.0 else None

    return {
        "cv_mode_used": effective_mode,
        "n_evaluated": n_eval,
        "rmse": rmse,
        "mae": mae,
        "bias": bias,
        "r2": r2,
    }


def barrier_point_interpolation(ctx: dict) -> dict:
    """Interpolate sample points into a GeoTIFF raster and compute CV metrics CSV."""
    from affine import Affine
    import numpy as np
    import pyogrio
    import pyproj
    from rasterio.features import geometry_mask

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance
    from lynceus.processing.raster_io import write_geotiff

    pts_raw = str(ctx.get("in0_path") or ctx.get("vector_path") or "").strip()
    if not pts_raw:
        raise RuntimeError(
            "Point Interpolation requires a point vector layer wired to Sample Points"
        )
    pts_path = Path(pts_raw)
    if not pts_path.is_file():
        raise RuntimeError(
            f"Point Interpolation: Sample Points file not found: {pts_path}"
        )

    aoi_raw = str(ctx.get("in1_path") or "").strip()
    aoi_path = Path(aoi_raw) if aoi_raw else None
    if aoi_path is not None and not aoi_path.is_file():
        raise RuntimeError(
            f"Point Interpolation: AOI Boundary file not found: {aoi_path}"
        )

    value_field = str(ctx.get("value_field", "") or "").strip()
    if not value_field:
        raise RuntimeError(
            "Point Interpolation: specify a numeric attribute in 'Numeric value column'"
        )
    method = str(ctx.get("method", "idw") or "idw").strip().lower()
    if method not in _METHODS:
        raise RuntimeError(
            f"Point Interpolation: unsupported method {method!r}; "
            f"expected one of {', '.join(_METHODS)}"
        )
    resolution = float(ctx.get("resolution", 5.0))
    if not math.isfinite(resolution) or resolution <= 0.0:
        raise RuntimeError(
            f"Point Interpolation: resolution must be positive (got {resolution!r})"
        )
    power = float(ctx.get("power", 2.0))
    neighbors = max(1, int(ctx.get("neighbors", 12) or 12))
    rbf_kernel = str(ctx.get("rbf_kernel", "thin_plate_spline") or "thin_plate_spline").strip().lower()
    if rbf_kernel not in _RBF_KERNELS:
        raise RuntimeError(
            f"Point Interpolation: unsupported rbf_kernel {rbf_kernel!r}"
        )
    rbf_smoothing = max(0.0, float(ctx.get("rbf_smoothing", 0.0) or 0.0))
    cv_mode = str(ctx.get("cv_mode", "loo") or "loo").strip().lower()
    if cv_mode not in _CV_MODES:
        raise RuntimeError(f"Point Interpolation: unsupported cv_mode {cv_mode!r}")
    cv_folds = max(2, int(ctx.get("cv_folds", 5) or 5))
    nodata = float(ctx.get("nodata_value", -9999.0))

    pts_gdf = pyogrio.read_dataframe(str(pts_path))
    if pts_gdf.empty:
        raise RuntimeError("Point Interpolation: Sample Points contains 0 features")

    geom_col = pts_gdf.geometry.name
    if value_field not in pts_gdf.columns or value_field == geom_col:
        avail = [c for c in pts_gdf.columns if c != geom_col]
        raise RuntimeError(
            f"Point Interpolation: value column {value_field!r} not found. "
            f"Available columns: {', '.join(avail) or '(none)'}"
        )

    warnings: list[str] = []
    coords: list[tuple[float, float]] = []
    values: list[float] = []
    skipped = 0
    non_point = 0
    for geom, raw_val in zip(
        pts_gdf.geometry.tolist(), pts_gdf[value_field].tolist(), strict=True
    ):
        if geom is None or geom.is_empty:
            skipped += 1
            continue
        try:
            z_val = float(raw_val)
        except (TypeError, ValueError):
            skipped += 1
            continue
        if not math.isfinite(z_val):
            skipped += 1
            continue
        if geom.geom_type == "Point":
            x, y = float(geom.x), float(geom.y)
        else:
            non_point += 1
            c = geom.centroid
            x, y = float(c.x), float(c.y)
        if not (math.isfinite(x) and math.isfinite(y)):
            skipped += 1
            continue
        coords.append((x, y))
        values.append(z_val)

    if skipped:
        warnings.append(
            f"Point Interpolation: skipped {skipped} feature(s) with empty geometry or non-numeric {value_field!r}."
        )
    if non_point:
        warnings.append(
            f"Point Interpolation: used geometry centroids for {non_point} non-Point feature(s)."
        )
    if not coords:
        raise RuntimeError(
            f"Point Interpolation: no valid numeric samples found in column {value_field!r}"
        )

    xy = np.asarray(coords, dtype=np.float64)
    z = np.asarray(values, dtype=np.float64)
    xy, z, n_dups = _deduplicate_points(xy, z)
    if n_dups:
        warnings.append(
            f"Point Interpolation: averaged {n_dups} duplicate coordinate sample(s)."
        )

    aoi_gdf = None
    if aoi_path is not None:
        aoi_gdf = pyogrio.read_dataframe(str(aoi_path))
        if aoi_gdf.empty:
            raise RuntimeError("Point Interpolation: AOI Boundary contains 0 features")
        if pts_gdf.crs is not None and aoi_gdf.crs is not None:
            p_crs = pyproj.CRS.from_user_input(pts_gdf.crs)
            a_crs = pyproj.CRS.from_user_input(aoi_gdf.crs)
            if p_crs != a_crs:
                aoi_gdf = aoi_gdf.to_crs(p_crs)
        elif pts_gdf.crs is not None and aoi_gdf.crs is None:
            warnings.append(
                "Point Interpolation: AOI Boundary has no CRS; assuming Sample Points CRS."
            )
        minx, miny, maxx, maxy = (float(v) for v in aoi_gdf.total_bounds)
    else:
        minx = float(xy[:, 0].min()) - resolution * 0.5
        maxx = float(xy[:, 0].max()) + resolution * 0.5
        miny = float(xy[:, 1].min()) - resolution * 0.5
        maxy = float(xy[:, 1].max()) + resolution * 0.5

    width = max(1, int(math.ceil((maxx - minx) / resolution)))
    height = max(1, int(math.ceil((maxy - miny) / resolution)))
    if width * height > _MAX_GRID_CELLS:
        raise RuntimeError(
            f"Point Interpolation: target grid {width}x{height} ({width * height:,} cells) "
            f"exceeds limit ({_MAX_GRID_CELLS:,}); increase Output pixel size."
        )

    transform = Affine.translation(minx, maxy) * Affine.scale(resolution, -resolution)
    xs = minx + (np.arange(width, dtype=np.float64) + 0.5) * resolution
    ys = maxy - (np.arange(height, dtype=np.float64) + 0.5) * resolution
    gx, gy = np.meshgrid(xs, ys)
    query_xy = np.column_stack((gx.ravel(), gy.ravel()))

    pred_flat = _fit_and_predict(
        xy,
        z,
        query_xy,
        method=method,
        power=power,
        neighbors=neighbors,
        rbf_kernel=rbf_kernel,
        rbf_smoothing=rbf_smoothing,
    )
    grid = pred_flat.reshape((height, width))
    valid_cells = np.isfinite(grid)

    if aoi_gdf is not None:
        aoi_geoms = [
            g for g in aoi_gdf.geometry.tolist() if g is not None and not g.is_empty
        ]
        if aoi_geoms:
            inside = geometry_mask(
                aoi_geoms,
                out_shape=(height, width),
                transform=transform,
                invert=True,
                all_touched=False,
            )
            valid_cells &= inside

    out_arr = np.where(valid_cells, grid, nodata).astype(np.float32)

    cv_stats = _run_cross_validation(
        xy,
        z,
        method=method,
        power=power,
        neighbors=neighbors,
        rbf_kernel=rbf_kernel,
        rbf_smoothing=rbf_smoothing,
        cv_mode=cv_mode,
        cv_folds=cv_folds,
        warnings=warnings,
    )

    out_crs = str(pts_gdf.crs) if pts_gdf.crs is not None else None
    tif_path = Path(scoped_file(ctx, "interpolated_surface.tif"))
    csv_path = Path(scoped_file(ctx, "interpolation_cv.csv"))

    prov_tif = provenance.build_provenance(ctx, "interpolated_surface.tif")
    write_geotiff(
        tif_path,
        out_arr,
        transform,
        crs=out_crs,
        nodata=nodata,
        metadata=prov_tif,
    )

    def _fmt(val: float | None) -> str:
        return "" if val is None or not math.isfinite(val) else f"{val:.6f}"

    tmp_csv = csv_path.with_name("interpolation_cv.tmp.csv")
    try:
        with tmp_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow([
                "method",
                "cv_mode",
                "value_field",
                "n_points",
                "n_evaluated",
                "rmse",
                "mae",
                "bias",
                "r2",
                "resolution",
            ])
            writer.writerow([
                method,
                cv_stats["cv_mode_used"],
                value_field,
                len(xy),
                cv_stats["n_evaluated"],
                _fmt(cv_stats["rmse"]),
                _fmt(cv_stats["mae"]),
                _fmt(cv_stats["bias"]),
                _fmt(cv_stats["r2"]),
                f"{resolution:g}",
            ])
        tmp_csv.replace(csv_path)
    finally:
        if tmp_csv.exists():
            tmp_csv.unlink(missing_ok=True)

    meta_extra = {
        "source_points": str(pts_path),
        "source_aoi": str(aoi_path) if aoi_path else None,
        "value_field": value_field,
        "method": method,
        "resolution": resolution,
        "n_points": len(xy),
        "cv_mode": cv_stats["cv_mode_used"],
        "cv_n_evaluated": cv_stats["n_evaluated"],
        "cv_rmse": cv_stats["rmse"],
        "cv_mae": cv_stats["mae"],
        "cv_bias": cv_stats["bias"],
        "cv_r2": cv_stats["r2"],
        "width": width,
        "height": height,
        "crs": out_crs,
    }
    provenance.write_sidecar(tif_path, prov_tif, meta_extra)
    prov_csv = provenance.build_provenance(ctx, "interpolation_cv.csv")
    provenance.write_sidecar(csv_path, prov_csv, meta_extra)

    payload: dict = {
        "file": str(tif_path),
        "csv": str(csv_path),
        "kind": f"Interpolated Surface ({method.upper()})",
        "node": NODE_ID,
        "width": width,
        "height": height,
        "n_points": len(xy),
        "rmse": cv_stats["rmse"],
        "mae": cv_stats["mae"],
        "r2": cv_stats["r2"],
    }
    if warnings:
        payload["warnings"] = warnings
    return payload
