# LynceusScan — Public Beta (`0.1.0b7`)

> **Versión en español:** [README.es.md](README.es.md) · **5-Minute Quickstart:** [docs/quickstart.md](docs/quickstart.md) · **Extension Authoring:** [EXTENSIONS.md](EXTENSIONS.md) ([es](EXTENSIONES.es.md))

**LynceusScan** is a local, **out-of-core visual ETL** desktop application and headless CLI for large-scale geospatial workflows — **LiDAR**, **Raster**, **Satellite Imagery (STAC)**, **Vector**, and **Table** pipelines — with live 2D/3D viewers, content-addressed caching, auditable provenance sidecars, and automatic **QGIS (`.qgz`)** project generation.

- **Core License:** `GPL-3.0-or-later` ([LICENSE](LICENSE)) · Optional commercial/dual-licensing & extension terms ([NOTICE](NOTICE), [EXTENSIONS.md](EXTENSIONS.md))
- **Built-in Language & Themes:** Core ships in **English** (`en`) with **23 built-in interface themes** (`default` + 22 bundled theme packs) and supports downloadable **language packs** (`.lxpkg`).
- **Website & Docs:** https://danico19827.github.io/LynceusScan-Web/ · **Docs:** https://danico19827.github.io/LynceusScan-Web/docs/
- **Extensions Catalog:** https://github.com/Danico19827/LynceusScan-Extensions
- **Issues & Contact:** https://github.com/Danico19827/LynceusScan/issues · `lynceusscan@gmail.com`

> **Public Beta Notice (`0.1.0b7`):** LynceusScan runs real multi-gigabyte LiDAR, raster, satellite, vector, and tabular workflows end to end, but node schemas, session layouts, and `.lynx` project schemas may still evolve before `1.0`. Always verify outputs against ground control points (ASPRS/USGS standards) before operational or commercial use.

---

## Table of Contents

1. [Installation](#installation)
   - [Option A: Windows Installer (Per-User `.exe`)](#option-a-windows-installer-per-user-exe)
   - [Option B: Run From Source (Python 3.13)](#option-b-run-from-source-python-313)
   - [User Data & Output Locations](#user-data--output-locations)
2. [Guided Quickstart (Your First Workflow)](#guided-quickstart-your-first-workflow)
   - [Step 1: Launch & Start from a Template or Blank Canvas](#step-1-launch--start-from-a-template-or-blank-canvas)
   - [Step 2: Add Nodes & Wire Typed Ports](#step-2-add-nodes--wire-typed-ports)
   - [Step 3: Edit Efficiently (Groups, Mute, Replace, Insert on Wire)](#step-3-edit-efficiently-groups-mute-replace-insert-on-wire)
   - [Step 4: Run, Cache & Inspect Outputs (2D/3D/Table Viewers & QGIS)](#step-4-run-cache--inspect-outputs-2d3dtable-viewers--qgis)
3. [Built-in Node Catalog (112 Nodes by Domain)](#built-in-node-catalog-112-nodes-by-domain)
   - [Key Pipeline Concepts](#key-pipeline-concepts)
   - [Geospatial/LiDAR (34 Nodes)](#geospatiallidar-34-nodes)
   - [Geospatial/Raster (29 Nodes)](#geospatialraster-29-nodes)
   - [Geospatial/Imagery (7 Nodes)](#geospatialimagery-7-nodes)
   - [Geospatial/Vector (22 Nodes)](#geospatialvector-22-nodes)
   - [Geospatial/ML (5 Nodes)](#geospatialml-5-nodes)
   - [Table (11 Nodes)](#table-11-nodes)
   - [Flow (4 Nodes)](#flow-4-nodes)
4. [Extensions & Language Packs](#extensions--language-packs)
5. [CLI (Headless Automation) Reference](#cli-headless-automation-reference)
6. [Architecture & Repository Map (For AI Agents & Contributors)](#architecture--repository-map-for-ai-agents--contributors)
   - [Verification & Benchmark Commands](#verification--benchmark-commands)
7. [License, Contributions & Privacy](#license-contributions--privacy)

---

## Installation

### Option A: Windows Installer (Per-User `.exe`)

1. Download `LynceusScan-Setup-0.1.0b7.exe` from [GitHub Releases](https://github.com/Danico19827/LynceusScan/releases).
2. Run the Inno Setup installer (`packaging/LynceusScan.iss`). It installs **per-user** into `%LOCALAPPDATA%\Programs\LynceusScan` (no administrator privileges required) and associates `.lynx` project files.
   - *Note:* Beta executables are unsigned, so Windows SmartScreen may ask for confirmation on first launch.
3. Launch **LynceusScan** from the Start Menu and accept the first-launch Terms & Conditions.
4. **Silent / Automated Installation:**
   ```powershell
   .\LynceusScan-Setup-0.1.0b7.exe /VERYSILENT /SUPPRESSMSGBOXES /NORESTART
   ```
   Uninstalling preserves your user data by default (unless you explicitly choose to wipe user data in the interactive uninstaller).

### Option B: Run From Source (Python 3.13)

Requirements: **Python 3.13** on Windows 10/11 (or Linux with a compatible Qt/OpenGL environment).

```powershell
git clone https://github.com/Danico19827/LynceusScan.git
cd LynceusScan
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python main.py
```

To open a `.lynx` project directly (bypassing the Start Launcher):

```powershell
.venv\Scripts\python main.py path\to\project.lynx
```

<details>
<summary>Pinned direct dependencies in <code>requirements.txt</code></summary>

| Package | Version | Purpose |
|---|---|---|
| `PySide6[Essentials,Addons]` | `6.11.2` | Desktop UI (`lynceus/ui/`) |
| `numpy` | `2.5.2` | Numeric arrays & tiled grid processing |
| `laspy[lazrs]` | `2.7.0` | LAS / LAZ point-cloud streaming I/O |
| `PyOpenGL` | `3.1.10` | Hardware-accelerated 3D point cloud & mesh viewers |
| `rasterio` | `1.5.1` | GeoTIFF / VRT windowed raster I/O & GDAL/PROJ bindings |
| `scipy` | `1.18.1` | Spatial trees & filtering (SOR/ROR, interpolation) |
| `shapely` | `2.1.2` | Vector geometry & topology operations |
| `geopandas` | `1.1.4` | Spatial vector frames & attributes |
| `psutil` | `7.2.2` | RAM-adaptive AIMD worker scheduling |
| `Pillow` | `12.3.0` | Icon & image rasterization |
| `pandas` | `3.0.5` | Tabular transforms & CSV/Excel workflows |
| `pyogrio` | `0.13.0` | Chunked GeoPackage / vector I/O |
| `affine` | `3.0.0` | Raster affine geotransform math |
| `contourpy` | `1.3.3` | Windowed contour extraction |
| `openpyxl` | `3.1.5` | Excel (`.xlsx`) table I/O |
| `ezdxf` | `1.4.5` | AutoCAD DXF vector import/export |

</details>

### User Data & Output Locations

- **User data (`%APPDATA%\LynceusScan\` on Windows, `$XDG_DATA_HOME/LynceusScan` on Linux):**
  - `extensions/` — installed `.py` nodes, pack folders, language packs, and themes
  - `templates/` — user-saved project templates (`.lynx`)
  - `terms.json`, `eulas.json`, `disabled.json` — Terms acceptance, per-pack EULAs, and disabled extension IDs
- **Session outputs:**
  - Installed app: `%LOCALAPPDATA%\LynceusScan\output\`
  - Source checkout: `<repo>\output\` (customizable in **Tools → Preferences → General → Output folder** or `--output` in the CLI)

---

## Guided Quickstart (Your First Workflow)

### Step 1: Launch & Start from a Template or Blank Canvas

1. On startup, accept the Terms & Conditions dialog.
2. The **Start Launcher** lets you open a **Blank Canvas**, **Open an existing `.lynx` project**, pick from **Recent Projects**, jump straight into **Quick Tools** (2×2 cards, including the standalone Point Cloud Inspector), or start from one of **9 bundled localized project templates** (stored in `templates/`, repaired and auto-laid out in `0.1.0b7`):
   - *Deep LiDAR File Analysis* · *Canopy Change Between Two CHMs* · *Large Dataset Segmented & Consolidated* · *LiDAR Flight Diagnostic* · *Forest Inventory (LiDAR + Extensions)* · *LiDAR Cloud Cleaning* · *High-Resolution Terrain Models (LiDAR)* · *3D Terrain Mesh & Hydrological Flood Simulation* · *Vegetation Indices (Multispectral)*
   - Opening a template starts an **untitled copy** so the template file is never overwritten.
   - You can also open templates later via **File → New From Template...** or save your own graph via **File → Save as Template...**.

### Step 2: Add Nodes & Wire Typed Ports

Let's build a 6-node LiDAR terrain & canopy pipeline from scratch:

1. **Add nodes** either by dragging them from the left **Node Library** (searchable tree) or by hovering over the canvas and pressing **`Tab`** or **`Shift+A`** to open **Quick Insert**:
   - `Load LAS/LAZ` (`Geospatial/LiDAR → Source`)
   - `Classify Ground` (`Geospatial/LiDAR → Terrain`)
   - `Generate DTM` (`Geospatial/LiDAR → Terrain`)
   - `Generate DSM` (`Geospatial/LiDAR → Terrain`)
   - `Generate CHM` (`Geospatial/LiDAR → Terrain`)
   - `Contour Lines` (`Geospatial/Raster → Terrain`)
2. **Pick your input & strategy:**
   - On `Load LAS/LAZ`, click **Browse** (or use the **Inspector** panel on the right) and choose any `.las` or `.laz` file.
   - On `Classify Ground`, select a strategy from the dropdown (for example **`csf`** for mixed forest/terrain or **`atin`** for steep relief).
3. **Connect typed ports:**
   - Drag from an output socket on the right edge of a node to a compatible input socket on the left edge of the next node:
     - `Load LAS/LAZ` (*Point Cloud*) → `Classify Ground` (*Point Cloud*)
     - `Classify Ground` (*Point Cloud*) → `Generate DTM` (*Point Cloud*) **and** `Generate DSM` (*Point Cloud*)
     - `Generate DTM` (*Raster*) → `Generate CHM` (*DTM*) **and** `Contour Lines` (*Raster*)
     - `Generate DSM` (*Raster*) → `Generate CHM` (*DSM*)
   - **Solid sockets** mark required inputs (`required=True`); **hollow sockets** mark optional inputs (`required=False`, e.g., `Generate DTM` accepts optional breaklines/water masks). Only compatible port types (`Point Cloud`, `Raster`, `Imagery`, `Vector`, `Table`, or generic `Data`) can connect.

### Step 3: Edit Efficiently (Groups, Mute, Replace, Insert on Wire)

- **Groups & Nested Undo (`Ctrl+Z`):** Select multiple nodes and press **`Ctrl+Shift+G`** (**Group selected**) to collapse them into a reusable `Group` node (**`Ctrl+Shift+U`** ungroups). Double-click a `Group` to step inside using the breadcrumb bar (`Esc` steps back one level). **`Ctrl+Z` / `Ctrl+Y` (`Ctrl+Shift+Z`)** undo and redo cleanly *inside* the active group while keeping your selection and viewport intact.
- **Mute (Bypass) a Node:** Right-click any node → **Mute node** (or **Unmute node**) to skip it at runtime without deleting it; 1-in/1-out pass-throughs are bridged automatically.
- **Replace a Node:** Right-click a node → **Replace node...** (or drag an output-compatible node from the library or canvas directly onto an existing node) to swap implementations while preserving compatible connections.
- **Insert a Node on a Wire:** Right-click a wire → **Insert node...** (or drag a compatible node from the library directly onto a wire) to splice it inline. Double-click a wire to add bend waypoints.
- **Viewport & Layout:** Press **`F`** to fit all nodes, **`Ctrl+0`** to reset view, **`Ctrl+1`** for 100% zoom, **`Ctrl+G`** to toggle grid snapping, or click **Auto-Layout** on the canvas toolbar (symmetrical `auto_layout` with drag-aware wire routing). A global wheel guard keeps unfocused Inspector controls from scrolling accidentally. Saving (`Ctrl+S`) preserves both the graph and your current zoom/viewport center (`view`).

### Step 4: Run, Cache & Inspect Outputs (2D/3D/Table Viewers & QGIS)

1. Press **`F5`** or click **Run** on the floating canvas toolbar.
   - For large point clouds, the **Pre-flight Advisor** inspects the file header and offers one-click tuning for workers, RAM budget, resolution, batching, or **tile caching** (`keep_intermediates`).
   - Subsequent runs automatically **reuse unchanged upstream nodes** via content-addressed fingerprints.
2. Watch progress in the canvas and inspect outputs in the bottom-right **Outputs** gallery:
   - **2D Viewers:** `Raster2DViewer`, `Map2DViewer` (layered overlays + basemap presets), `Vector2DViewer`, and `ImageViewer` — supporting interactive class legends, cross-section elevation profiles, and pan/zoom.
   - **3D Viewers & Interactive QA/QC:** `PointCloud3DViewer` (OpenGL LAS/LAZ viewer with GPU shader ASPRS class filtering, color modes, 3D cross-sections, and an interactive **Classify/Crop** editor featuring lasso/rect/circle/box rules, independent Classify/Crop tabs, manual preview/reset, and async LAS/LAZ export) and `Mesh3DViewer` (3D terrain & flood mesh `.glb` viewer). Launch the standalone QA/QC Point Cloud Inspector anytime via **Tools → Explore & Edit**, the quick toolbar, or the Start Launcher **Quick Tools** cards.
   - **Tabular & Metadata Viewers:** `TableCsvViewer` (paginated CSV tables) and `JsonTreeViewer` (provenance & `quality_report.json`).
   - *(Tip: Use **File → Open Preview...** (`Ctrl+Shift+O`) anytime to preview external `.las`/`.laz`, `.tif`, `.gpkg`/`.geojson`, `.csv`, or `.json` files without running a pipeline.)*
3. **Open in QGIS:** Click **Open in QGIS** in the Outputs/Runs dock (or double-click `lynceus.qgz` inside the session folder). Every completed session writes:
   - `artifacts/` — 256×256 internally tiled GeoTIFFs with pyramids, GeoPackages, CSVs, `.glb` meshes, exported `.laz`/`.las`, and `.qml` style sidecars
   - `lynceus.qgz` — self-contained portable QGIS project using relative `./artifacts/...` paths, layer groups, continuous/paletted/categorized styles with `<labeling>`, and native `pdal` point-cloud layers
   - `quality_report.json`, `qgis_project_manifest.json`, and `provenance.json`

---

## Built-in Node Catalog (112 Nodes by Domain)

All **112 built-in nodes** run Qt-free inside `lynceus/nodes/` so the exact same pipeline graph executes identically in the GUI and headless CLI.

### Key Pipeline Concepts

- **Tiling & Segmentation (`Load LAS/LAZ`):** `Load LAS/LAZ` splits large point clouds into spatial blocks (`tile_size_m`, default `100 m`) with overlap (`buffer_m`, default `10 m`), optional automatic UTM reprojection (`reproject_mode = auto_utm`), adaptive subdivision (`max_points_per_tile`), sparse-tile merging (`merge_sparse_below`), and sequential memory-safe batching (`max_points_per_part` + `merge_segments`).
- **Strategy Nodes:** Nodes with multiple algorithms expose a single unified socket interface and an in-node **Strategy** selector:
  - `Classify Ground` (`lynceus.nodes.lidar.terrain.classify_ground`): **`pmf`** (Progressive Morphological Filter), **`csf`** (Cloth Simulation Filter), **`smrf`** (Simple Morphological Filter), **`mcc`** (Multiscale Curvature Classification), **`atin`** (Adaptive TIN).
  - `Terrain Derivatives` (`lynceus.nodes.raster.ops.terrain_derivatives`): **`slope`**, **`aspect`**, **`hillshade`**, **`multidirectional_hillshade`**, **`tri`**, **`tpi`**, **`roughness`**, **`curvature`**.
- **Optional Ports (`required=False`) & Generic Type Variables:** Optional sockets appear hollow on the canvas (for example `Grid Vegetation`'s optional `DTM` input, `Fetch Satellite Imagery`'s optional AOI `Vector`, or `Raster Calculator`'s optional extra raster inputs). `Consolidate` uses a generic `type_var="T"` socket to automatically adapt to `Raster`, `Imagery`, `Vector`, or `Table`.

<details>
<summary><h3>Geospatial/LiDAR (34 Nodes)</h3></summary>

| Subcategory | Node Name | Module ID | Notes |
|---|---|---|---|
| **Source** | `File Info` | `lynceus.nodes.lidar.source.file_info` | Header, CRS, point-count & QA inspection |
| **Source** | `Load LAS/LAZ` | `lynceus.nodes.lidar.source.load_las_laz` | Tiled streaming, auto-UTM, segmentation |
| **Source** | `Raster to Point Cloud` | `lynceus.nodes.lidar.source.raster_to_point_cloud` | Generate georeferenced LAZ from DEM/DSM + optional RGB |
| **Cleaning** | `Classify Noise` | `lynceus.nodes.lidar.clean.class_noise` | SOR / ROR outlier classification |
| **Cleaning** | `Clip by Polygon` | `lynceus.nodes.lidar.clean.clip_polygon` | Clip cloud by polygon file or `Vector` port |
| **Cleaning** | `Colorize Point Cloud` | `lynceus.nodes.lidar.clean.colorize_cloud` | Sample RGB bands from raster/imagery |
| **Cleaning** | `Decimate` | `lynceus.nodes.lidar.clean.decimate` | Point thinning |
| **Cleaning** | `Denormalize Heights` | `lynceus.nodes.lidar.clean.denormalize_heights` | Restore absolute Z from DTM |
| **Cleaning** | `Elevation Range` | `lynceus.nodes.lidar.clean.elevation_range` | Filter points by Z bounds |
| **Cleaning** | `Filter by Classification` | `lynceus.nodes.lidar.clean.filter_classification` | Keep/drop ASPRS classes |
| **Cleaning** | `Filter by QA Flags` | `lynceus.nodes.lidar.clean.filter_qa_flags` | Filter synthetic/keypoint/withheld/overlap flags |
| **Cleaning** | `Filter by Return` | `lynceus.nodes.lidar.clean.return_filter` | First, last, single, or multi-returns |
| **Cleaning** | `Intensity Range` | `lynceus.nodes.lidar.clean.intensity_range` | Filter points by intensity bounds |
| **Cleaning** | `Merge Point Clouds` | `lynceus.nodes.lidar.clean.merge_point_clouds` | Combine multiple LAZ/LAS clouds or tiled streams |
| **Cleaning** | `Normalize Heights` | `lynceus.nodes.lidar.clean.normalize_heights` | Subtract ground / DTM to height above ground |
| **Cleaning** | `Reclassify Points` | `lynceus.nodes.lidar.clean.reclassify` | Remap or unclassify LAS classes |
| **Cleaning** | `Sample Raster to Point Cloud` | `lynceus.nodes.lidar.clean.sample_raster_to_cloud` | Sample arbitrary rasters into ExtraBytes |
| **Cleaning** | `Scan Angle` | `lynceus.nodes.lidar.clean.scan_angle` | Filter points by scan angle |
| **Cleaning** | `Transform Point Cloud` | `lynceus.nodes.lidar.clean.transform_point_cloud` | CRS reprojection, datum/Z shift & scale |
| **Cleaning** | `Voxel Grid Downsampling` | `lynceus.nodes.lidar.clean.voxel_downsample` | 3D voxel thinning |
| **Terrain** | `Classify Above-Ground (ASPRS)` | `lynceus.nodes.lidar.terrain.classify_above_ground` | Classify vegetation/buildings above ground |
| **Terrain** | `Classify Ground` | `lynceus.nodes.lidar.terrain.classify_ground` | Strategies: `atin`, `csf`, `mcc`, `pmf`, `smrf` |
| **Terrain** | `Generate CHM` | `lynceus.nodes.lidar.terrain.generate_chm` | Canopy Height Model (DSM - DTM or normalized) |
| **Terrain** | `Generate DSM` | `lynceus.nodes.lidar.terrain.generate_dsm` | Digital Surface Model |
| **Terrain** | `Generate DTM` | `lynceus.nodes.lidar.terrain.generate_dtm` | Digital Terrain Model (optional breaklines/water) |
| **Terrain** | `Vertical Datum & GCP Check` | `lynceus.nodes.lidar.terrain.vertical_datum` | Vertical accuracy check & bias correction vs GCPs |
| **Analysis** | `Canopy Penetration` | `lynceus.nodes.lidar.analysis.canopy_penetration` | Laser penetration & ground-return ratio |
| **Analysis** | `Flightline Coverage` | `lynceus.nodes.lidar.analysis.flightline_coverage` | Point-source-ID overlap & swath coverage |
| **Analysis** | `Grid Metrics` | `lynceus.nodes.lidar.analysis.grid_metrics` | Standard per-cell Z & intensity statistics |
| **Analysis** | `Grid Vegetation` | `lynceus.nodes.lidar.analysis.grid_vegetation` | Forestry vertical metrics (optional `DTM` input) |
| **Analysis** | `Intensity Orthophoto` | `lynceus.nodes.lidar.analysis.intensity_ortho` | Gridded LiDAR intensity raster |
| **Analysis** | `Point Density Raster` | `lynceus.nodes.lidar.analysis.point_density` | Points/m² raster |
| **Analysis** | `Scan Area & Perimeter` | `lynceus.nodes.lidar.analysis.scan_boundary` | Alpha-shape / hull survey footprint |
| **Export** | `Export Point Cloud` | `lynceus.nodes.lidar.output.export_point_cloud` | Consolidated `.laz` / `.las` output |

</details>

<details>
<summary><h3>Geospatial/Raster (29 Nodes)</h3></summary>

| Subcategory | Node Name | Module ID | Notes |
|---|---|---|---|
| **Input** | `Input Raster` | `lynceus.nodes.raster.input_raster` | Load GeoTIFF / VRT / IMG / JP2 with QML preset |
| **Source** | `Fetch OGC WCS` | `lynceus.nodes.raster.ops.fetch_ogc_wcs` | Stream coverages from OGC WCS services |
| **Terrain** | `Contour Lines` | `lynceus.nodes.raster.ops.contour_lines` | Windowed contours + linemerge + index labels |
| **Terrain** | `Cross-Section Profile` | `lynceus.nodes.raster.ops.cross_section` | Elevation/value profile along line |
| **Terrain** | `Flood & Flow Simulation 3D` | `lynceus.nodes.raster.ops.flood_simulation` | 3D flood inundation & `.glb` visualization |
| **Terrain** | `Hydrology & Terrain Wetness` | `lynceus.nodes.raster.ops.hydrology` | Flow direction, accumulation, TWI |
| **Terrain** | `Multi-Scale TPI & Landforms` | `lynceus.nodes.raster.ops.multiscale_tpi` | Landform classification across radii |
| **Terrain** | `Stream Network` | `lynceus.nodes.raster.ops.stream_network` | Extract drainage channels & stream order |
| **Terrain** | `Terrain Derivatives` | `lynceus.nodes.raster.ops.terrain_derivatives` | 8 strategies: `slope`, `aspect`, `hillshade`, `multidirectional_hillshade`, `tri`, `tpi`, `roughness`, `curvature` |
| **Terrain** | `Terrain Mesh 3D` | `lynceus.nodes.raster.ops.terrain_mesh` | Export textured 3D `.glb` mesh |
| **Terrain** | `Zonal Cut/Fill Volume` | `lynceus.nodes.raster.ops.zonal_volume` | Earthwork cut/fill volumes per polygon |
| **Transform** | `Band Stack & Split` | `lynceus.nodes.raster.ops.band_stack_split` | Stack multiple rasters or extract single band |
| **Transform** | `Clip / Mask Raster` | `lynceus.nodes.raster.ops.clip_raster` | Clip by polygon or bounding box |
| **Transform** | `Focal & Morphological Filter` | `lynceus.nodes.raster.ops.focal_filter` | Mean/median/Gaussian & morphological kernels |
| **Transform** | `Gap-Fill / Inpaint Raster` | `lynceus.nodes.raster.ops.gap_fill_raster` | Interpolate NoData voids |
| **Transform** | `Merge Rasters` | `lynceus.nodes.raster.ops.merge_rasters` | Seamless mosaic of overlapping rasters |
| **Transform** | `Polygonize Raster` | `lynceus.nodes.raster.ops.polygonize_raster` | Raster classes to vector polygons |
| **Transform** | `Reclassify Raster` | `lynceus.nodes.raster.ops.reclassify_raster` | Value ranges/classes remapping |
| **Transform** | `Reproject / Resample Raster` | `lynceus.nodes.raster.ops.reproject_raster` | CRS warp & resolution resampling |
| **Analysis** | `CHM Difference` | `lynceus.nodes.raster.ops.chm_difference` | Multi-temporal canopy change (`CHM B - CHM A`) |
| **Analysis** | `Fire Weather Index (FWI)` | `lynceus.nodes.raster.ops.fire_weather_index` | CFFWIS (Van Wagner 1987) across spatial/table formats |
| **Analysis** | `Land Cover Transition Matrix` | `lynceus.nodes.raster.ops.transition_matrix` | Class-to-class change table |
| **Analysis** | `Management Zones` | `lynceus.nodes.raster.ops.management_zones` | K-means / quantile zoning polygons |
| **Analysis** | `Raster Calculator` | `lynceus.nodes.raster.ops.raster_calculator` | Safe numpy math expressions over up to 4 rasters |
| **Analysis** | `Raster Difference` | `lynceus.nodes.raster.ops.raster_difference` | Numeric raster diff + volumetric change |
| **Analysis** | `Sample Raster at Points` | `lynceus.nodes.raster.ops.sample_raster_points` | Extract raster band values at point features |
| **Analysis** | `Zonal Histogram` | `lynceus.nodes.raster.ops.zonal_histogram` | Class/bin counts per zone polygon |
| **Analysis** | `Zonal Statistics` | `lynceus.nodes.raster.ops.zonal_statistics` | Per-polygon min/max/mean/std/sum |
| **Export** | `Export Raster` | `lynceus.nodes.raster.ops.export_raster` | Export GeoTIFF with compression/tiling/QML |

</details>

<details>
<summary><h3>Geospatial/Imagery (7 Nodes)</h3></summary>

| Subcategory | Node Name | Module ID | Notes |
|---|---|---|---|
| **Source** | `Fetch Basemap Orthomosaic` | `lynceus.nodes.imagery.fetch_basemap_ortho` | High-res georeferenced RGB GeoTIFF from XYZ tiles |
| **Source** | `Fetch Satellite Imagery` | `lynceus.nodes.imagery.fetch_satellite` | Cloud-native STAC COG streaming (Sentinel-2 L2A, Landsat C2 L2, HLS 30 m) |
| **Source** | `Input Imagery` | `lynceus.nodes.imagery.input_imagery` | Load local multiband optical/multispectral imagery |
| **Preprocess** | `Cloud & Shadow Mask` | `lynceus.nodes.imagery.cloud_mask` | Mask clouds, cirrus, and cloud shadows using QA/SCL bands |
| **Indices** | `Band Composite (RGB)` | `lynceus.nodes.imagery.band_composite` | RGB false-color & thematic satellite visualizations |
| **Indices** | `Spectral Index` | `lynceus.nodes.raster.ops.vegetation_index` | NDVI, NDRE, GNDVI, NDMI, NDWI, NBR, NDBI, SAVI, VARI, GLI, or custom formula |
| **Analysis** | `Satellite Time Series` | `lynceus.nodes.imagery.time_series` | Multi-date STAC composite & temporal statistics |

</details>

<details>
<summary><h3>Geospatial/Vector (22 Nodes)</h3></summary>

| Subcategory | Node Name | Module ID | Notes |
|---|---|---|---|
| **Input** | `CSV Points to Vector` | `lynceus.nodes.vector.csv_to_vector` | Build point vector layer from XY/WKT columns |
| **Input** | `Draw Polygons` | `lynceus.nodes.vector.draw_polygons` | Interactive satellite-map polygon digitizer |
| **Input** | `Input DXF (CAD)` | `lynceus.nodes.vector.input_dxf` | Import AutoCAD `.dxf` drawings via `ezdxf` |
| **Input** | `Input Vector` | `lynceus.nodes.vector.input_vector` | Load `.gpkg`, `.shp`, `.geojson`, etc. |
| **Source** | `Fetch OGC Features (WFS / API)` | `lynceus.nodes.vector.fetch_ogc_features` | Query OGC WFS / OGC API Features endpoints |
| **Source** | `Fetch OSM` | `lynceus.nodes.vector.fetch_osm` | Download OpenStreetMap vectors for an AOI |
| **Geometry** | `Edit Vector` | `lynceus.nodes.vector.edit_vector` | Interactive satellite-map editor for existing vector layers |
| **Geometry** | `Geometry Type Converter` | `lynceus.nodes.vector.geometry_converter` | Convert points/lines/polygons (centroids, boundaries) |
| **Geometry** | `Multipart <-> Singlepart` | `lynceus.nodes.vector.multipart_singlepart` | Explode or collect multi-geometries |
| **Geometry** | `Simplify / Smooth / Densify` | `lynceus.nodes.vector.simplify_smooth` | Douglas-Peucker, Chaikin smoothing, densification |
| **Transform** | `Buffer Vector` | `lynceus.nodes.vector.transform.buffer_vector` | Fixed or attribute-driven buffers |
| **Transform** | `Clip Vector` | `lynceus.nodes.vector.transform.clip_vector` | Clip geometries to mask layer |
| **Transform** | `Dissolve Vector` | `lynceus.nodes.vector.transform.dissolve_vector` | Dissolve features with attribute aggregation |
| **Transform** | `Overlay Vector` | `lynceus.nodes.vector.transform.overlay_vector` | Intersection, union, difference, symmetric diff |
| **Transform** | `Rasterize Vector` | `lynceus.nodes.vector.transform.rasterize_vector` | Burn vector attributes into GeoTIFF grid |
| **Transform** | `Reproject Vector` | `lynceus.nodes.vector.transform.reproject_vector` | Transform vector CRS |
| **Analysis** | `Point Interpolation` | `lynceus.nodes.vector.analysis.point_interpolation` | IDW / linear / nearest interpolation from points |
| **Analysis** | `Spatial Join` | `lynceus.nodes.vector.analysis.spatial_join` | Join attributes by spatial predicate / nearest |
| **QA & Topology** | `Topology Checker (Overlaps & Gaps)` | `lynceus.nodes.vector.topology_checker` | Detect self-overlaps, gaps & slivers |
| **QA & Topology** | `Validate & Repair Geometry` | `lynceus.nodes.vector.validate_repair` | Check & fix invalid geometries (`make_valid`) |
| **Export** | `Export Agricultural Prescription` | `lynceus.nodes.vector.export_prescription` | Export zone prescription maps |
| **Export** | `Export Vector` | `lynceus.nodes.vector.export_vector` | Export `.gpkg`, `.geojson`, or `.dxf` |

</details>

<details>
<summary><h3>Geospatial/ML (5 Nodes)</h3></summary>

| Subcategory | Node Name | Module ID | Notes |
|---|---|---|---|
| **Analysis** | `Apply Point Classifier` | `lynceus.nodes.ml.apply_point_classifier` | Label points of one learned LAS class |
| **Analysis** | `Cluster Objects (DBSCAN)` | `lynceus.nodes.ml.cluster_objects` | DBSCAN object clustering → polygons + metrics table |
| **Analysis** | `Detect Patterns` | `lynceus.nodes.ml.detect_patterns` | Classify point cloud & vectorize matching objects |
| **Analysis** | `Train Pattern Model` | `lynceus.nodes.ml.train_pattern_model` | Few-shot learning from positive/negative polygons |
| **Analysis** | `Train Point Classifier` | `lynceus.nodes.ml.train_point_classifier` | Learn one LAS class from a classified cloud |

</details>

<details>
<summary><h3>Table (11 Nodes)</h3></summary>

| Subcategory | Node Name | Module ID | Notes |
|---|---|---|---|
| **Input** | `Input GeoPackage` | `lynceus.nodes.table.input_gpkg` | Read attribute/spatial layer from `.gpkg` |
| **Input** | `Input Table` | `lynceus.nodes.table.input_table` | Load `.csv`, `.tsv`, `.txt`, or `.xlsx` |
| **Transform** | `Concatenate Tables` | `lynceus.nodes.table.concatenate_tables` | Row-wise append with dynamic input sockets |
| **Transform** | `Deduplicate / Sort / Top-N` | `lynceus.nodes.table.deduplicate_sort` | Remove duplicates, sort, slice top/bottom N |
| **Transform** | `Field Calculator & Geometry Attributes` | `lynceus.nodes.table.field_calculator` | Compute columns, area, length, coordinates |
| **Transform** | `Filter Table` | `lynceus.nodes.table.filter_table` | Filter rows by column expressions |
| **Transform** | `Group By / Aggregate Table` | `lynceus.nodes.table.group_by` | Group & summarize numeric/text columns |
| **Transform** | `Join Tables` | `lynceus.nodes.table.join_tables` | Left/inner/outer attribute joins |
| **Transform** | `Schema Mapper` | `lynceus.nodes.table.schema_mapper` | Rename, reorder, cast, and drop columns |
| **Transform** | `Text & Regex Cleaner` | `lynceus.nodes.table.text_cleaner` | Trim, case normalize, regex replace/extract |
| **Export** | `Export Table` | `lynceus.nodes.table.export_table` | Export `.csv` or `.xlsx` |

</details>

<details>
<summary><h3>Flow (4 Nodes)</h3></summary>

| Subcategory | Node Name | Module ID | Notes |
|---|---|---|---|
| *(top-level)* | `Consolidate` | `lynceus.nodes.flow.consolidate` | Polymorphic (`type_var="T"`) merger across segmented runs |
| *(top-level)* | `Group` | `lynceus.nodes.flow.group` | Reusable nested subgraph container |
| **Export** | `Report Generator` | `lynceus.nodes.flow.report_generator` | Generate structured HTML/Markdown/JSON run reports |
| **QA** | `Schema & QA Validator Gate` | `lynceus.nodes.flow.qa_validator_gate` | Assert column/CRS/value thresholds before downstream steps |

</details>

---

## Extensions & Language Packs

LynceusScan supports three kinds of extensions packaged as **`.lxpkg`** (zip archives with a v2 `manifest.json`), `.lxext`, pack folders, or standalone `.py` node files:

1. **Node Packs (`kind: "node"`):** Add domain nodes, custom `PortType` definitions (`PORT_TYPE_DEFS`), and optional `.i18n.json` sidecars.
2. **Locale Packs (`kind: "locale"`):** Enable additional UI languages (14 language packs updated to `0.1.1` with 4,638 keys in the extensions repo: `ar`, `bn`, `de`, `es`, `fr`, `hi`, `id`, `it`, `ja`, `ko`, `pl`, `pt-BR`, `ru`, `zh`).
3. **Theme Packs (`kind: "theme"`):** Custom color palettes (22 theme packs ship bundled alongside `default`: `catppuccin`, `catppuccin-latte`, `dark`, `dracula`, `ember`, `everforest`, `github-light`, `gruvbox`, `gruvbox-light`, `light`, `mono`, `nord`, `ocean`, `one-dark`, `phosphor`, `rose-pine`, `rose-pine-dawn`, `sepia`, `solarized-dark`, `solarized-light`, `tokyo-night`, `tokyo-night-light`).

### Installing & Managing Packs

- **Download packs:** Browse the signed online extensions catalog client (with **Ed25519** signature verification), or open **Tools → Preferences → General → Language** and click **"Download additional language packs here"** (or use **Help → Get Extensions**), which opens https://github.com/Danico19827/LynceusScan-Extensions.
- **Install `.lxpkg` / `.py` packs:** Open **File → Extensions...**, click **Import extension...** (or **Import pack folder...**), or drag and drop `.lxpkg` / `.py` files directly onto the Extensions dialog or canvas.
- **Switch language or theme:** Go to **Tools → Preferences → General**, choose your installed **Language** and **Theme**, and click **Ok** (updates immediately).
- **Build your own extension:** See [EXTENSIONS.md](EXTENSIONS.md) ([en español](EXTENSIONES.es.md)) and use `.venv\Scripts\python -m lynceus.tools.extension_tool` (`scaffold`, `validate`, `pack`).

---

## CLI (Headless Automation) Reference

The CLI runs the exact same Qt-free `PipelineController`, fingerprinting, reuse, and QGIS `.qgz` generation engine as the GUI (`lynceus/cli.py`).

### Subcommands

```powershell
# 1. List all registered built-in and extension nodes (with strategies)
.venv\Scripts\python -m lynceus.cli nodes list [--json]

# 2. Validate a .lynx project graph without running it (always prints JSON)
.venv\Scripts\python -m lynceus.cli validate path\to\project.lynx

# 3. Execute a .lynx project headless
.venv\Scripts\python -m lynceus.cli run path\to\project.lynx [options]
```

### `run` Options

| Flag | Description |
|---|---|
| `project` | Path to `.lynx` project file (positional, required). |
| `--source VALUE` | Override a file-backed input (`PATH` when there is a single file input, or repeatable `iid=PATH` for multi-input graphs). |
| `--output DIR` | Custom session output root (overrides app default / Preferences). |
| `--workers N` | Positive integer worker pool size (default: engine AIMD choice). |
| `--memory-gb GB` | Positive float memory budget in GiB (default: engine choice). |
| `--keep-intermediates` | Keep per-tile intermediate files and the tile cache. |
| `--operator-name NAME` | Operator name recorded in provenance sidecars (changes node fingerprints). |
| `--operator-org ORG` | Operator organization recorded in provenance sidecars. |
| `--json` | Print a machine-readable JSON run report (`status`, `session_dir`, `qgis_project`, `tiles_processed`, `failed_tasks`, `products`, `warnings`, `errors`) to `stdout` (progress goes to `stderr`). |
| `--quiet` | Suppress info/progress/success logs; print only warnings and errors to `stderr`. |
| `--accept-terms` | Record acceptance of the Terms & Conditions for headless/CI runs (alternative: set `LYNCEUS_ACCEPT_TERMS=1`). |

### Exit Codes

| Code | Meaning |
|---|---|
| `0` | Ran cleanly (`failed_tasks == 0`). |
| `1` | Usage, project-loading, or graph validation error. |
| `2` | Blocked before execution (Terms/EULAs not accepted, disabled extension, unselected strategy, or missing required input/source file). |
| `3` | Run failed (`failed_tasks > 0`), errored on startup, or was cancelled (`KeyboardInterrupt`). |

---

## Architecture & Repository Map (For AI Agents & Contributors)

LynceusScan strictly separates its **Qt-free domain/engine** from the **PySide6 UI**:

```text
LynceusScan/
├── main.py                      # GUI entry point (QSS, T&C gate, StartDialog, MainWindow)
├── requirements.txt             # Pinned direct dependencies (Python 3.13, Win 10/11)
├── lynceus/
│   ├── __init__.py              # __version__ ("0.1.0b7")
│   ├── cli.py                   # Headless CLI (run, validate, nodes list)
│   ├── mcp_server.py            # Local JSON-RPC MCP server & live bridge (list_nodes, get_node_schema, read_product, ...)
│   ├── links.py                 # Single source of truth for public URLs
│   ├── project.py               # .lynx JSON project serialization & validation
│   ├── templates.py             # Bundled & user project template discovery/metadata
│   ├── resources.py             # Frozen/source resource_path() resolver (never CWD-relative)
│   ├── nodes/                   # Qt-free node domain (discovered via AST + pkgutil)
│   │   ├── ports.py             # PortType, PortSpec (parent/traits), PortDef (required/group/accepts/type_var/dynamic)
│   │   ├── lidar/               # Source, clean, terrain (+ classify_ground strategies), analysis, output
│   │   ├── raster/              # input_raster & ops/ (+ terrain_derivatives strategies, vegetation_index)
│   │   ├── imagery/             # STAC fetch, input_imagery, cloud_mask, time_series
│   │   ├── vector/              # Input, source, geometry, transform, analysis, QA & topology, export
│   │   ├── ml/                  # Point classifiers, few-shot pattern models, DBSCAN clustering
│   │   ├── table/               # Input, transform, export
│   │   └── flow/                # Consolidate, Group, Report Generator, Schema & QA Validator Gate
│   ├── processing/              # Qt-free execution engine
│   │   ├── controller.py        # PipelineController, DAG planning, segmentation batches, preflight
│   │   ├── executor.py          # Process pool, AIMD concurrency scaling, memory budgets
│   │   ├── tiler.py             # LiDAR spatial tiling, L3 routing, auto-UTM reprojection
│   │   ├── provenance.py        # Content-addressed node fingerprinting & cache reuse
│   │   ├── qgis_project.py      # Portable .qgz generator + .qml style embedding
│   │   └── products.py          # OutputProduct catalog shared by UI, CLI & QGIS exporter
│   ├── plugins/                 # AST extension registry, .lxpkg importer, ConsentStore, locales, themes
│   ├── tools/                   # extension_tool.py (scaffold / validate / pack) & check_push_target.py
│   ├── ai/                      # AI Assistant bridge, multimodal/vision product reader, providers
│   └── ui/                      # PySide6 canvas, inspector, outputs dock, preferences, 2D/3D/table viewers
├── packaging/                   # PyInstaller spec (LynceusScan.spec), Inno Setup script (LynceusScan.iss)
├── templates/                   # 9 bundled localized .lynx project templates
├── tools/perf/                  # Reproducible benchmark (public_benchmark.py)
├── licenses/                    # LGPL-3.0-only text + THIRD-PARTY.md
└── tests/                       # stdlib unittest suite
```

### Verification & Benchmark Commands

```powershell
# Static dead-code & unused-noqa check (configured in ruff.toml)
.venv\Scripts\python -m ruff check lynceus main.py extensions tests

# Full unit & smoke test suite
.venv\Scripts\python -m unittest discover -s tests -v

# Reproducible synthetic or USGS 3DEP benchmark (RAM, runtime, DTM/CHM RMSE)
.venv\Scripts\python tools/perf/public_benchmark.py --synthetic --md-out bench.md --json-out bench.json
.venv\Scripts\python tools/perf/public_benchmark.py --input path\to\usgs_3dep_tile.laz --strategy csf --resolution 1.0 --md-out bench.md

# Extension authoring CLI
.venv\Scripts\python -m lynceus.tools.extension_tool --help
```

---

## License, Contributions & Privacy

- **License:** `GPL-3.0-or-later` ([LICENSE](LICENSE)). Outputs produced with LynceusScan belong to you and are not restricted by the GPL when redistributed.
- **Attribution & Commercial Terms:** See [NOTICE](NOTICE) and [licenses/THIRD-PARTY.md](licenses/THIRD-PARTY.md) (including PySide6 `LGPL-3.0-only`). For commercial licensing or dual-licensing enquiries, contact `lynceusscan@gmail.com`.
- **Contributions & Citation:** Third-party contributions are governed by [CLA.md](CLA.md). If you use LynceusScan in research, please cite it using [CITATION.cff](CITATION.cff).
- **Privacy ([PRIVACY.md](PRIVACY.md)):** Processing runs **100% locally** with **zero telemetry, analytics, or crash reporting**. Network connections happen only when you explicitly invoke an online node (e.g., STAC `Fetch Satellite Imagery`, `Fetch OSM`, `Fetch OGC Features`, `Fetch OGC WCS`, or Open-Meteo), open external extension/documentation links, or configure your own API key in the optional AI Assistant.
