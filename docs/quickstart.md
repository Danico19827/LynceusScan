# LynceusScan — 5-Minute Quickstart

Get from installation to your first LiDAR terrain products, satellite spectral index, QGIS project, and headless CLI run in five minutes.

---

## 1. Install & Launch

### Option A — Windows Installer (no terminal)
1. Download the latest `LynceusScan-Setup-*.exe` from [GitHub Releases](https://github.com/Danico19827/LynceusScan/releases).
2. Run the per-user installer (no administrator rights required).
3. Launch **LynceusScan** from the Start Menu and accept the Terms & Conditions on first run.

### Option B — From Source (Python 3.13)
```powershell
git clone https://github.com/Danico19827/LynceusScan.git
cd LynceusScan
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python main.py
```

---

## 2. Your First LiDAR Workflow (DTM, DSM, CHM & Contours)

You can either start from **File → New From Template...** (choose *Terrain* or *Complete LiDAR*) or wire the graph yourself:

1. **Add nodes** from the left **Node Library** onto the canvas:
   - `Geospatial/LiDAR → Source → Load LAS/LAZ`
   - `Geospatial/LiDAR → Terrain → Classify Ground`
   - `Geospatial/LiDAR → Terrain → Generate DTM`
   - `Geospatial/LiDAR → Terrain → Generate DSM`
   - `Geospatial/LiDAR → Terrain → Generate CHM`
   - `Geospatial/Raster → Terrain → Contour Lines`
2. **Configure `Load LAS/LAZ`**: click **Browse** on the node (or in the Inspector) and select any `.las` or `.laz` file (for example a USGS 3DEP tile).
3. **Select a ground filter strategy** on `Classify Ground` (for example **CSF** for mixed forest/terrain or **ATIN** for steep relief).
4. **Wire the ports**:
   - `Load LAS/LAZ` (*Point Cloud*) → `Classify Ground` (*Point Cloud*)
   - `Classify Ground` (*Point Cloud*) → `Generate DTM` (*Point Cloud*) and `Generate DSM` (*Point Cloud*)
   - `Generate DTM` (*Raster*) → `Generate CHM` (*DTM*) and `Contour Lines` (*Raster*)
   - `Generate DSM` (*Raster*) → `Generate CHM` (*DSM*)
5. **Run the pipeline**: press **F5** (or click **Run**).
6. **Inspect products**: click any output card in the **Outputs** gallery to open it in the built-in 2D layered viewer (with cross-section profiles) or 3D point-cloud viewer.

---

## 3. Satellite Imagery Workflow (STAC → Cloud Mask → NDVI)

LynceusScan streams cloud-native satellite COGs directly from public STAC catalogs without downloading full scenes:

1. Add `Geospatial/Imagery → Source → Fetch Satellite Imagery`.
2. Set the collection (**Sentinel-2 L2A**, **Landsat C2 L2**, or **HLS 30 m**), date range, max cloud cover, and Area of Interest (bounding box or connected `Input Vector` polygon).
3. Connect `Fetch Satellite Imagery` (*Imagery*) → `Cloud & Shadow Mask` (*Imagery*) → `Spectral Index` (*Imagery*).
4. In `Spectral Index`, choose a preset such as **NDVI**, **NDRE**, **NDMI**, or **NBR** (or enter a custom band formula).
5. Press **F5** to stream, mask, and compute the georeferenced index GeoTIFF + `.qml` color ramp.

---

## 4. Open the Session Directly in QGIS

Every completed run writes a self-contained session folder under `output/<source>/<timestamp>/` containing:

- `artifacts/` — final GeoTIFFs (tiled 256×256 with internal pyramids), GeoPackages, CSVs, exported `.laz` clouds, and `.qml` style sidecars.
- `lynceus.qgz` — a ready-to-open **QGIS project** with relative paths (`./artifacts/...`).
- `qgis_project_manifest.json` & `quality_report.json` — full provenance, CRS, extent, and QA summary.

**Double-click `lynceus.qgz`** (or open it from the **Runs** panel) in QGIS 3.40+ / 4.2+:
- All rasters load with their LynceusScan color ramps (`dtm`, `dsm`, `chm`, `ndvi`, true-color RGB).
- `Contour Lines` loads with categorized minor/index line widths and elevation labels enabled automatically (`labelsEnabled="1"`).
- Exported `.las`/`.laz` clouds load natively via QGIS's `pdal` point-cloud provider.
- Moving or zipping the session folder keeps every layer link intact.

---

## 5. Run Headless from the CLI (Batch / CI / Servers)

Save any canvas as `workflow.lynx` (**File → Save**) and run it without a display server:

```powershell
# List all discovered built-in and extension nodes
.venv\Scripts\python -m lynceus.cli nodes list

# Validate a project graph without running it
.venv\Scripts\python -m lynceus.cli validate workflow.lynx

# Execute headless (pass --accept-terms or set LYNCEUS_ACCEPT_TERMS=1 in CI)
.venv\Scripts\python -m lynceus.cli run workflow.lynx --accept-terms
```

Override the input file per batch job:

```powershell
.venv\Scripts\python -m lynceus.cli run workflow.lynx --source path\to\flight_02.laz --accept-terms
```

---

## Next Steps

- **Benchmark your machine**: run `tools/perf/public_benchmark.py --synthetic --md-out bench.md` (or pass `--input your_tile.laz`) to measure RAM, throughput, and DTM/CHM RMSE.
- **Extend LynceusScan**: read [EXTENSIONS.md](../EXTENSIONS.md) to write a custom Python node or install language & forestry packs from [LynceusScan-Extensions](https://github.com/Danico19827/LynceusScan-Extensions).
