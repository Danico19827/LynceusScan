# LynceusScan Extension Authoring Guide (Beta `0.1.0b7`)

> **Target release:** LynceusScan `0.1.0b7` (Beta 7)  
> **Extensions repository:** <https://github.com/Danico19827/LynceusScan-Extensions>

This guide is the complete, authoritative specification for creating, validating, packaging, and distributing LynceusScan extensions. It is written for **human extension authors** and **AI coding agents** generating extensions from scratch.

> [!NOTE]
> **GPL-3.0-or-later inheritance:** LynceusScan core is licensed under `GPL-3.0-or-later` and loads extensions in-process. There is no DRM, `.lic`, or entitlement backend — only an optional per-pack/per-node `eula` (`NODE_EULA`) consent gate stored locally in `eulas.json`.

---

## 1. Architecture Overview & Discovery Contract

LynceusScan supports three extension **kinds**:

| Kind | Purpose | Payload |
| :--- | :--- | :--- |
| **`node`** | Processing nodes, file-input nodes, or custom port types | One or more `.py` modules (+ optional `<stem>.i18n.json` sidecars) |
| **`locale`** | UI translation catalog enabling a language in Preferences | `manifest.json` + `<lang>.json` |
| **`theme`** | 12-role `#rrggbb` color palette restyling the entire Qt UI | `manifest.json` + `theme.json` |

### 1.1 Where Extensions Live (Source vs Frozen Installer)

`PluginManager` (`lynceus/plugins/registry.py`) resolves `DEFAULT_EXTENSIONS_DIR` differently depending on how the app is launched:

- **Source checkout (`python main.py`):** `<repo>/extensions/`
- **Frozen Windows installer (`sys.frozen == True`):** `%APPDATA%\LynceusScan\extensions\` (via `data_root() / "extensions"` in `lynceus/plugins/store.py`; on Linux, `$XDG_DATA_HOME/LynceusScan/extensions` or `~/.local/share/LynceusScan/extensions`).

On first run of a frozen build, `seed_bundled_extensions()` (`lynceus/plugins/importer.py`) copies bundled packs (such as shipped themes) from the read-only install directory into `%APPDATA%\LynceusScan\extensions\` without ever overwriting existing user files.

Inside the extensions directory, installed artifacts are organized by kind:

```text
extensions/
├── nodes/
│   └── <pack_id>/
│       ├── my_node.py
│       └── my_node.i18n.json        # optional per-node translations
├── locales/
│   └── <lang_id>/
│       ├── manifest.json
│       └── <lang>.json
├── themes/
│   └── <theme_id>/
│       ├── manifest.json
│       └── theme.json
└── cache/                           # auto-created for legacy .lxpkg node packs
    └── <pack_id>/<version>/
```

### 1.2 Zero-Execution AST Discovery & Lazy Imports

When LynceusScan starts (or refreshes the node library), `PluginManager.discover()` **never executes** extension `.py` files:

1. Built-in nodes under `lynceus/nodes/` are scanned via `pkgutil.walk_packages`.
2. `extensions/` is scanned recursively by `_register_dir()`:
   - A directory containing `manifest.json` is treated as a **pack** and owns its directory (its inner `.py` files are registered only via `payload.nodes`, not scanned separately).
   - Directories without `manifest.json` are traversed recursively for standalone `.py` node files (files without `NODE_ID` are skipped as helpers) and `.lxpkg` / `.lxext` archives.
   - Directories starting with `.` and `cache/` are skipped during recursive walk.
3. Metadata (`NODE_*`, `INPUTS`, `OUTPUTS`, `PORT_TYPE_DEFS`, `VARIANT_*`) and `PROCESSING_SPECS` UI fields (`_ast_specs`) are parsed with Python's `ast` module (`ast_meta()`).
4. **Lazy execution:** Your `.py` module is imported via `importlib.util.spec_from_file_location` only when the user drops the node onto the canvas, loads a `.lynx` project containing it, or runs a pipeline.

> [!IMPORTANT]
> Because discovery uses `ast` without executing code, `NODE_*`, `INPUTS`, `OUTPUTS`, and `PORT_TYPE_DEFS` **must be plain module-level literals** (strings, tuples, lists, dicts, `PortType.<MEMBER>`, and `PortDef(...)` calls). Never build them dynamically with helper functions, loops, comprehensions, f-strings, or imported variables.

### 1.3 Multiprocessing (`spawn`) & Headless Execution

- Every `tile_task` and `barrier_task` runs in **`spawn` worker processes** (on Windows and in the headless CLI `python -m lynceus.cli`).
- The engine dispatches extension tasks through the top-level wrapper `run_file_node_task(module_id, fn_name, args, variant_key=None)` in `lynceus/plugins/registry.py`, which re-imports the extension module by path inside the child process.
- Therefore:
  - **Never import `PySide6` / Qt** in a node module.
  - All task functions (`tile_task`, `barrier_task`, `consolidate_task`) must be **top-level functions** in the node file.
  - All `ctx` values and returned dicts must be **picklable**.

### 1.4 `.lxpkg` Archive Layouts

`.lxpkg` (primary; `.lxext` accepted as legacy) is a standard ZIP archive with two supported layouts:

1. **Pack archive (has `manifest.json` at ZIP root):**
   - Contains `manifest.json` plus all payload files (`nodes/*.py`, `<lang>.json`, or `theme.json`).
   - On import: `theme` and `locale` packs extract directly to `extensions/themes/<id>/` and `extensions/locales/<id>/`. `node` packs with `manifest.json` are copied as `.lxpkg` and materialized to `extensions/cache/<id>/<version>/` during discovery.
2. **Standalone node bundle (no `manifest.json`):**
   - Contains one or more standalone `.py` node files at ZIP root plus optional `<node_stem>.i18n.json` sidecars.
   - Each `.py` must declare `NODE_ID` (`<pack>.<name>`) and `NODE_AUTHOR`.
   - On import, files are validated via AST and extracted to `extensions/nodes/<NODE_FOLDER or NODE_ID prefix>/`.

Security rules enforced by `_safe_zip_entries()` and `_materialize_zip()`: ZIP entries with absolute paths, Windows drive letters (`C:`), parent traversal (`..`), or symlinks are rejected.

---

## 2. Pack Format (`manifest.json` Schema v2)

All packs (`node`, `locale`, `theme`) share the same v2 envelope validated by `ExtensionManifest.from_dict()` (`lynceus/plugins/manifest.py`).

### 2.1 Field Reference

| Field | Type | Required | Rules & Behavior |
| :--- | :--- | :--- | :--- |
| `schema_version` | `int` | **Yes** | Must be `2`. |
| `id` | `str` | **Yes** | Pack identifier matching `^[A-Za-z0-9_-]+$`. |
| `version` | `str` | **Yes** | Version matching `^\d+\.\d+(\.\d+)?$` (e.g. `"0.1.0"`, `"1.0.0"`). |
| `author` | `str` | **Yes** | Non-empty attribution string. |
| `payload` | `dict` | **Yes** | Kind-specific object (`nodes`, `catalog`, or `palette`). |
| `kind` | `str` | Recommended | `"node"` (default if omitted), `"locale"`, or `"theme"`. |
| `display_name` | `str` | Optional | Human-readable pack title (defaults to `id`). |
| `description` | `str` | Optional | Short pack summary. |
| `min_app_version` | `str` | Optional | Minimum LynceusScan version string (e.g. `"0.1.0b7"`). |
| `license` | `str` | Optional | SPDX id matching `^[A-Za-z0-9][A-Za-z0-9.\-]*$`. Omitted defaults to `"GPL-3.0-or-later"`. |
| `eula` | `str` | Optional | Consent text shown once before first use. Acceptance is persisted by SHA-256 hash in `%APPDATA%\LynceusScan\eulas.json`; until accepted in **File → Extensions...**, adding/running the pack is blocked. |
| `disclaimer` | `str` | Optional | Short attribution/warning stamped into product provenance sidecars (individual nodes can override with `NODE_DISCLAIMER`). |
| `contributors` | `list` | Optional | List of strings or `{"name", "email", "role", "years"}` objects (`"credits"` accepted as alias). |
| `copyright` | `str` | Optional | Copyright notice (e.g. `"2026 Jane Doe"`). |
| `tags` | `list[str]` | Optional | Non-empty keyword strings. |
| `compatibility` | `list[str]` | Optional | Non-empty app version strings tested against the pack. |
| `homepage` | `str` | Optional | Must start with `http://` or `https://`. |
| `repository` | `str` | Optional | Must start with `http://` or `https://`. |
| `issues` | `str` | Optional | Must start with `http://` or `https://`. |
| `documentation` | `str` | Optional | Must start with `http://` or `https://`. |
| `donate` | `str` | Optional | Must start with `http://` or `https://`. |
| `changelog` | `str` | Optional | URL or changelog filename. |

### 2.2 Complete Copy-Pasteable Examples

#### Node Pack (`kind: "node"`)

In `payload.nodes`, every entry requires `"id"` and `"file"`. Each node `"id"` **must** start with `"<pack_id>."` followed by a slug matching `^[A-Za-z_][A-Za-z0-9_.-]*$`, and `"file"` must stay inside the pack folder.

```json
{
  "schema_version": 2,
  "id": "acme_lidar",
  "version": "1.0.0",
  "kind": "node",
  "display_name": "Acme Raster Tools",
  "description": "Custom raster and table utilities for LynceusScan.",
  "author": "Jane Doe",
  "license": "GPL-3.0-or-later",
  "min_app_version": "0.1.0b7",
  "homepage": "https://example.com/acme-lidar",
  "repository": "https://github.com/example/acme-lidar",
  "issues": "https://github.com/example/acme-lidar/issues",
  "tags": ["raster", "statistics"],
  "eula": "Provided as-is without warranty of any kind. Validate outputs before operational use.",
  "disclaimer": "Unverified research output; verify with field measurements.",
  "payload": {
    "nodes": [
      {
        "id": "acme_lidar.raster_summary",
        "file": "nodes/raster_summary.py"
      }
    ]
  }
}
```

#### Locale Pack (`kind: "locale"`)

`payload.catalog` must be a valid filename matching `^[A-Za-z_][A-Za-z0-9_.-]*$` relative to the pack folder.

```json
{
  "schema_version": 2,
  "id": "pt-PT",
  "version": "0.1.0",
  "kind": "locale",
  "display_name": "Português (Portugal)",
  "description": "European Portuguese language pack for LynceusScan.",
  "author": "Jane Doe",
  "license": "GPL-3.0-or-later",
  "payload": {
    "catalog": "pt-PT.json"
  }
}
```

#### Theme Pack (`kind: "theme"`)

`payload.palette` must be a valid filename matching `^[A-Za-z_][A-Za-z0-9_.-]*$` relative to the pack folder.

```json
{
  "schema_version": 2,
  "id": "nord",
  "version": "1.0.0",
  "kind": "theme",
  "display_name": "Nord",
  "description": "Arctic color palette for LynceusScan.",
  "author": "Jane Doe",
  "license": "GPL-3.0-or-later",
  "payload": {
    "palette": "theme.json"
  }
}
```

---

## 3. Writing a Node Extension

### 3.1 Module-Level Metadata Constants

Place these at the top level of your `.py` file using plain AST literals:

| Constant | Type | Required | Notes |
| :--- | :--- | :--- | :--- |
| `NODE_ID` | `str` | **Yes** | Global unique ID `"<pack>.<node>"` (e.g. `"forestry.treetops"`). Never rename after release — saved `.lynx` projects store `NODE_ID`. |
| `NODE_NAME` | `str` | **Yes** | Human display name in the Node Library and on the canvas. |
| `NODE_CATEGORY` | `str` | **Yes** | Library category path. Supports `"/"`-separated nesting or tuples (e.g. `"Geospatial/Forestry"`, `"Image"`). Built-in roots are `"Flow"`, `"Table"`, `"Geospatial"`; custom roots sort alphabetically after them. |
| `NODE_SUBCATEGORY` | `str` | Optional | Nested subfolder(s) under `NODE_CATEGORY` (e.g. `"Analysis"`, `"Input"`, `"Transform"`). |
| `NODE_AUTHOR` | `str` | **Yes** (standalone) | Required when importing standalone `.py` files or bundles (and checked by `extension_tool validate`). Avoid placeholder words like `"test"` or `"Your Name"`. |
| `NODE_FOLDER` | `str` | Optional | Subfolder under `extensions/nodes/` for standalone imports. **Must match the `NODE_ID` prefix before the first `.`**. |
| `NODE_DESCRIPTION` | `str` | Optional | Rich-text guide shown in the Inspector (`<b>`, `<code>`, `<i>`, `<br>` supported). |
| `INPUTS` | `tuple` | Recommended | Tuple of input port declarations (`()` for source-only nodes). |
| `OUTPUTS` | `tuple` | **Yes** | Tuple of output port declarations (`()` for sink-only nodes; `extension_tool validate` requires `OUTPUTS` to be declared). |
| `PROCESSING_SPECS` | `dict` | **Yes** | Execution, file, memory, style, and parameter schema contract. |
| `NODE_LICENSE` | `str` | Optional | SPDX license string (default `"GPL-3.0-or-later"`). |
| `NODE_EULA` | `str` | Optional | Per-node consent text shown once before first use (standalone `.py` equivalent of manifest `eula`). |
| `NODE_DISCLAIMER` | `str` | Optional | Notice stamped into output provenance sidecars (overrides manifest `disclaimer`). |
| `NODE_COPYRIGHT` | `str` | Optional | Copyright notice string. |
| `NODE_CONTRIBUTORS` | `list` | Optional | List of contributor names or `{"name", "email", "role", "years"}` dicts. |
| `NODE_TAGS` | `list[str]` | Optional | Search tags. |
| `NODE_HOMEPAGE` / `NODE_REPOSITORY` / `NODE_ISSUES` / `NODE_DOCUMENTATION` / `NODE_DONATE` / `NODE_CHANGELOG` | `str` | Optional | Attribution/support links (`http(s)://` URLs; `NODE_CHANGELOG` may be a filename). |
| `NODE_TRANSLATIONS` | `dict` | Optional | Inline `{lang: {src: dst}}` fallback translations (see §3.5). |

> [!TIP]
> **Canonical `SUBGROUP_ORDER`:** When choosing `NODE_SUBCATEGORY`, standard names (`"Source"`, `"Input"`, `"Cleaning"`, `"Preprocess"`, `"Transform"`, `"QA & Topology"`, `"Geometry"`, `"QA"`, `"Terrain"`, `"Indices"`, `"Operations"`, `"Analysis"`, `"Concatenate"`, `"Export"`, `"LiDAR"`, `"Imagery"`, `"Raster"`, `"Vector"`, `"Forestry"`, `"Weather"`) appear in canonical workflow order; any other subcategory name works and sorts alphabetically afterward.

### 3.2 Port System (`PortType`, `PortDef`, `PORT_TYPE_DEFS`)

#### Built-in `PortType` Hierarchy (`lynceus/nodes/ports.py`)

Beta 7 uses a unified 6-type hierarchical port system (`PortType` enum):

| Enum Member | Canonical String ID | Color | Parent | Traits | Viewer Kind | Meaning |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `PortType.DATA` | `"data"` | `#8a93a6` | `None` | `()` | `None` | Domain-agnostic supertype |
| `PortType.POINT_CLOUD` | `"point_cloud"` | `#e8a33d` | `"data"` | `()` | `None` | 3D point cloud (LAS/LAZ) |
| `PortType.RASTER` | `"raster"` | `#4caf6d` | `"data"` | `()` | `"raster"` | Single- or multi-band georeferenced grid |
| `PortType.IMAGERY` | `"imagery"` | `#3cb4c8` | `"raster"` | `()` | `"raster"` | Optical/satellite multiband raster + `.bands.json` |
| `PortType.VECTOR` | `"vector"` | `#4a90d9` | `"data"` | `("table",)` | `None` | Vector geometry + attribute layer |
| `PortType.TABLE` | `"table"` | `#b98c6b` | `"data"` | `()` | `None` | Tabular dataset (CSV / GeoPackage table) |

#### Compatibility Matrix

`can_connect(output_port, input_port)` computes reachability over `parent`, `traits`, and `compatible`:

| Output \ Input | `data` | `point_cloud` | `raster` | `imagery` | `vector` | `table` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`POINT_CLOUD`** | Yes | Yes | — | — | — | — |
| **`RASTER`** | Yes | — | Yes | — | — | — |
| **`IMAGERY`** | Yes | — | Yes | Yes | — | — |
| **`VECTOR`** | Yes | — | — | — | Yes | Yes |
| **`TABLE`** | Yes | — | — | — | — | Yes |
| **`DATA`** | Yes | — | — | — | — | — |

(Plus `ANY_PORT_ID = "__any__"` used internally for group boundaries.)

#### `PortDef` Declarations in `INPUTS` / `OUTPUTS`

Entries in `INPUTS` and `OUTPUTS` are normalized by `port_metadata()` and may take any of these AST-literal forms:

- `PortType.RASTER` — required unnamed port
- `"my.custom_port"` — required custom port string
- `(PortType.RASTER, "CHM")` — required port with explicit translated label `"CHM"`
- `PortDef(port_type, name=None, required=True, group=None, accepts=None, type_var=None, dynamic=False)`:

| Parameter | Type | Default | Behavior |
| :--- | :--- | :--- | :--- |
| `port_type` | `PortType \| str` | *(required)* | Primary socket type & visual color/identity. |
| `name` | `str \| None` | `None` | Custom label displayed next to the socket (translated via `t()`). |
| `required` | `bool` | `True` | `False` draws a hollow plug (`Optional`) and never blocks pipeline runs when disconnected. |
| `group` | `str \| None` | `None` | Mutual-exclusion group on inputs: only one input port sharing the same `group` string can have a cable connected at a time. |
| `accepts` | `tuple[PortType \| str, ...] \| None` | `None` | Polymorphic union socket: restricts or widens accepted upstream types beyond `port_type` (renders as a diamond socket when >1 type). Example: `PortDef(PortType.DATA, name="AOI / Source", required=False, accepts=(PortType.VECTOR, PortType.RASTER, PortType.POINT_CLOUD))`. |
| `type_var` | `str \| None` | `None` | Generic type binding (e.g. `"T"`): binds input and output ports sharing the same `type_var` so outputs automatically specialize to the wired upstream subtype via `lowest_common_supertype`. |
| `dynamic` | `bool` | `False` | Allows an optional trailing input slot to clone automatically as more wires are connected (capped at `MAX_DYNAMIC_PORTS = 8`). |

#### Custom Port Types via `PORT_TYPE_DEFS`

Declare custom port types at module level in `PORT_TYPE_DEFS` (a `list` or `tuple` of literal `dict`s). `ast_meta()` parses them at discovery without importing your module.

```python
PORT_TYPE_DEFS = [
    {
        "id": "acme.image",
        "display_name": "Image",
        "color": "#7dd3a8",
        "compatible": ("acme.image",),
        "viewer_kind": "image",
    },
]
```

Exact keys recognized by `ast_meta()` and `_seed_ports_from_meta()` (`lynceus/plugins/registry.py`):

| Key | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `"id"` | `str` | **Yes** | Unique string ID (prefix with your pack id, e.g. `"demo.image"`). |
| `"display_name"` | `str` | **Yes** | Human-readable type label. |
| `"color"` | `str` | **Yes** | Hex color `"#rrggbb"` (7 characters). |
| `"compatible"` | `tuple[str, ...]` or `list[str]` | **Yes*** | Input port IDs that outputs of this type can connect to (include itself, e.g. `("acme.image",)`). |
| `"parent"` | `str` | Optional* | Supertype port ID for inheritance (e.g. `"raster"`). |
| `"traits"` | `tuple[str, ...]` or `list[str]` | Optional* | Additional capability port IDs (e.g. `("table",)`). |
| `"viewer_kind"` | `str` | Optional | Built-in preview viewer to use: `"raster"`, `"image"`, `"vector"`, `"table_csv"`, `"point_cloud"`, `"mesh_3d"`, or `"json"`. |

*\*Note:* `ast_meta()` accepts any entry having at least one of `"compatible"`, `"parent"`, or `"traits"`, **but `extension_tool validate` explicitly checks for `"compatible"`** in every `PORT_TYPE_DEFS` dict. Always include `"compatible"` (e.g. `("my.type",)`). Also declare each custom port ID **once** across your pack (in its primary producer module) to avoid duplicate-port warnings or conflicting-definition errors.

### 3.3 Processing Tasks (`tile_task` vs `barrier_task`) & Session Isolation

A node can implement:
- **`tile_task` only**: transforms a point cloud per tile (e.g. cleaning/filtering nodes) or produces per-tile files.
- **`barrier_task` only**: operates once on whole inputs (e.g. raster/vector/table processing, file-input nodes, API queries).
- **Both `tile_task` and `barrier_task`**: processes tiles in parallel (`tile_task`), then merges/summarizes all tile partials once every tile completes (`barrier_task`).

#### Exact Function Signatures

```python
def tile_my_node(tile: dict, ctx: dict) -> dict:
    ...

def barrier_my_node(ctx: dict) -> dict:
    ...
```

> [!CAUTION]
> `barrier_task` takes **one argument `(ctx: dict)`** — never `(upstream_results, ctx)`. Upstream files are resolved via `ctx` path keys (`ctx["<port>_path"]`, `ctx["in0_path"]`, etc.).

#### `tile` Dictionary Keys (passed to `tile_task`)

| Key | Type | Meaning |
| :--- | :--- | :--- |
| `"tile_id"` | `str` | Unique tile identifier (e.g. `"0_0"`). |
| `"file"` | `str` | Absolute path to the raw LAS/LAZ tile from the tiler. |
| `"point_count"` | `int` | Total points in the tile file (including buffer). |
| `"x_min"`, `"y_min"`, `"x_max"`, `"y_max"` | `float` | Full tile bounds (including buffer). |
| `"core_x_min"`, `"core_y_min"`, `"core_x_max"`, `"core_y_max"` | `float` | Core (non-overlapping) tile bounds. Use `lynceus.processing.raster.core_mask(x, y, tile)` to exclude buffer duplicates. |
| `"buffer_m"` | `float` | Tile buffer width in meters. |
| `"grid_ox"`, `"grid_oy"` | `float` | Global tiling-grid anchor coordinates for raster snapping. |
| `"col"`, `"row"`, `"sub_level"`, `"sub_row"`, `"sub_col"`, `"span"` | `int` | Tile grid indices. |

#### `ctx` Dictionary Keys (passed to `tile_task` and `barrier_task`)

| Key | Type | Meaning |
| :--- | :--- | :--- |
| `"session_dir"` | `str` | Run's `artifacts/` directory. **Write all outputs inside this directory.** |
| `"crs"` | `str` | Session CRS string (may be `"Unknown"` — normalize with `clean_crs(ctx.get("crs"))` from `lynceus.nodes._point_source`). |
| `"node_iid"` | `str` | Canvas instance ID of this node. |
| `"module_id"` | `str` | This node's `NODE_ID`. |
| `"tile_scope"` | `str` | Branch isolation scope (`""` when unbranched, or instance scope when parallel same-module branches exist). |
| `"intermediate_ext"` | `str` | Intermediate point-cloud extension (`"laz"` or `"las"`). |
| `"point_source_dir"` | `str` | (Optional) Immediate upstream provider's `point_cloud_dir`. Prefer `point_src(tile, ctx)` to resolve the tile LAZ/LAS to read. |
| `"file_path"` | `str` | Picked file path (present on file-input nodes declaring `"input_file_key": "file_path"`). |
| `"<port_id>_path"` | `str` | Upstream product path keyed by port ID (e.g. `ctx["raster_path"]`, `ctx["vector_path"]`, `ctx["table_path"]`, `ctx["demo.image_path"]`). |
| `"in<pos>_path"` / `"in<pos>_type"` | `str` | Positional input path and concrete upstream port type (`"in0_path"`, `"in0_type"`, `"in1_path"`, ...). Essential for multi-input or polymorphic nodes. |
| `"<config_key>"` | `Any` | Resolved parameter value (`config_schema` default overridden by Inspector). |
| `"<flag>"` | `Any` | Resolved upstream contract flags (`"classified"`, etc.). |
| `"_raster_grid_memory_budget_bytes"` | `int` | Per-worker RAM budget for large windowed raster operations. |
| `"provenance"` | `dict` | Run provenance blueprint for `lynceus.processing.provenance.build_provenance(ctx, filename)`. |
| `"acceleration"` | `dict` | `{"device": ..., "backend": ..., "available": ...}`. |
| `"meta"` | `dict` | Tiler source metadata dict. |

#### Return Dict Conventions

- **From `tile_task`:**
  ```python
  return {
      "tile_id": tile["tile_id"],
      "node": NODE_ID,
      "output": str(out_path),
      # Optional:
      # "warnings": ["Non-fatal per-tile warning"],
      # "skipped": True,
  }
  ```
- **From `barrier_task`:**
  ```python
  return {
      "file": str(out_path),            # Primary product shown in Outputs gallery
      "kind": "Summary",                # Short English product label
      "node": NODE_ID,
      # Optional extras:
      # "file_2": str(extra_path),      # Any string path with a viewable extension (.tif, .gpkg, .csv, .png, .json, ...) is surfaced automatically
      # "display_name": "My Product",   # Custom label in gallery
      # "warnings": ["Notice text"],    # Shown in UI logs/warnings
      # "count": len(rows),             # Metadata (not treated as file path)
  }
  ```

#### Critical Session Isolation Rules (`clean_out_path`, `scoped_file`, `node_iid`)

Multiple instances of the same node on the canvas can run in parallel branches (`_branch_scope_map`). Always use the proper path helper for your node pattern:

1. **`tile_task` writing transformed `POINT_CLOUD` tiles:**
   - Declare `"point_cloud_dir": "<folder>"` and `"output_globs": ("<folder>/**/*.laz",)` (or `"<folder>/**/*"`).
   - Read input with `point_src(tile, ctx)` and compute output with **`clean_out_path(tile, ctx, "<folder>")`** (`lynceus.nodes._point_source`), which handles both `tile_scope` isolation and `ctx["intermediate_ext"]`.
2. **`tile_task` writing per-tile rasters or partial `.npz` files:**
   - Write under `scoped_dir(ctx, "<subdir>")` or `tile_raster_path(tile, ctx, "<subdir>")` from `lynceus.nodes._paths`.
3. **Processing `barrier_task` (has upstream inputs, declares `output_files`):**
   - Write every final file using **`scoped_file(ctx, "<filename>")`** (`lynceus.nodes._paths`), e.g.:
     ```python
     from lynceus.nodes._paths import scoped_file
     out_path = Path(scoped_file(ctx, "summary.csv"))
     ```
   - Declare `"output_files": {"<out_port>": "summary.csv"}` and `"output_globs": ("summary.csv", "*/summary.csv")` (or `("summary.*", "*/summary.*")` so both unbranched and branch-scoped runs match reuse).
4. **File-input `barrier_task` (declares `input_file_key` + `session_file`, NO `output_files`):**
   - **NEVER call `scoped_file()`!** `extension_tool validate` explicitly fails with an **error** if a node declares `session_file` without `output_files` and calls `scoped_file()`, because the engine resolves `session_file` under `session_dir/<fs_safe_scope(src_iid)>/<session_file>`, while `scoped_file()` writes to the session root when unbranched!
   - Either delegate to `barrier_input_file(ctx, target)` (`lynceus.nodes._product_input`), or write directly to:
     ```python
     from lynceus.nodes._paths import node_dir_name
     out_path = Path(ctx["session_dir"]) / node_dir_name(ctx) / "image.png"
     out_path.parent.mkdir(parents=True, exist_ok=True)
     ```

### 3.4 `PROCESSING_SPECS` Complete Reference

Only keys actually read by `lynceus/processing/steps.py`, `lynceus/plugins/registry.py`, and `lynceus/ui/inspector.py` are listed below:

#### Execution, Ports, Files & Reuse

| Key | Type | Description |
| :--- | :--- | :--- |
| `"tile_task"` | `str` | Name of top-level `(tile, ctx) -> dict` function. |
| `"barrier_task"` | `str` | Name of top-level `(ctx) -> dict` function. |
| `"visual_task"` | `str` | Optional visual task function name. |
| `"consolidator"` | `bool` | Set `True` only for deferred final-session consolidation nodes. |
| `"consolidate_task"` | `str` | Name of consolidation `(ctx) -> dict` function. |
| `"triggers_tiling"` | `bool` | Set `True` for raw LAS/LAZ tiling sources. |
| `"input_ports"` / `"input_port"` | `tuple[str, ...]` / `str` | Declared input port ID string(s). |
| `"output_ports"` / `"output_port"` | `tuple[str, ...]` / `str` | Declared output port ID string(s). |
| `"output_files"` | `dict[str, str]` | `{out_port_id: basename}` (or `"*"` fallback) for outputs written via `scoped_file(ctx, basename)`. |
| `"session_file"` | `str` | Canonical basename written under `session_dir/<node_dir_name(ctx)>/<session_file>` by file-input barriers. |
| `"output_globs"` | `tuple[str, ...]` | Glob patterns relative to `session_dir` used to verify written outputs and copy artifacts on cache reuse. Avoid declaring globs that never match any written file (triggers telemetry warnings). |
| `"input_globs"` | `tuple[str, ...]` | Optional glob patterns for barrier RAM admission estimation of tile fragments. |
| `"point_cloud_dir"` | `str` | Subfolder under `session_dir` for transformed `POINT_CLOUD` tile outputs. |
| `"point_cloud_export"` | `bool` | Injects `_point_cloud_sources` into barrier `ctx` for multi-tile point-cloud export. |

#### File-Input UI Convention

| Key | Type | Description |
| :--- | :--- | :--- |
| `"input_file_key"` | `str` | Set to `"file_path"` to render a **Browse…** button and file label on the canvas node (parsed by AST). |
| `"file_filters"` | `str` | Qt file-dialog filter string (e.g. `"CSV tables (*.csv *.tsv)"`). |
| `"kind_group"` | `str` | Used by `barrier_input_file`: `"raster"`, `"multispectral"`, `"table_gpkg"`, `"table"`, or `"none"`/`"custom"`. |
| `"kind_label"` | `str` | Display kind label (e.g. `"Image"`). |

#### Contract Flags & Memory Scheduling

| Key | Type | Description |
| :--- | :--- | :--- |
| `"provides"` | `dict[str, Any]` | Contract flags supplied to downstream nodes (e.g. `{"classified": True}`). |
| `"requires"` | `dict[str, Any]` | Advisory flags expected from upstream (logs a warning and degrades gracefully if unsatisfied; never blocks). |
| `"passes_flags"` | `tuple[str, ...]` | Upstream flags forwarded through this node (e.g. `("classified",)`). |
| `"memory_factor"` | `float` | Barrier RAM multiplier over on-disk input bytes (`0.0` = engine default). |
| `"tile_weight_factor"` | `float` | Per-point RAM multiplier for `tile_task` (`0.0` = `1.0` default). |
| `"grid_bytes_per_cell"` | `float` | Grid RAM bytes per cell for area-scaling tile tasks. |
| `"grid_resolution_keys"` | `tuple[str, ...]` | Config keys checked for grid resolution (default `("resolution", "cell_size")`). |
| `"merge_copies"` | `float` | Direct-mode cell copies for merge barriers. |
| `"merge_cell_bytes"` | `int` | Bytes per cell for merge model (`0` = `4`, float32). |

#### QGIS Styling (`"qml"`)

Maps output file basename -> style spec (`lynceus/processing/qml_style.py`):
- **Core raster ramp:** `{"dtm_mosaic.tif": "dtm"}` or `{"out.tif": {"ramp": "chm", "reversed": False}}`
- **Custom raster stops:** `{"out.tif": {"name": "My Ramp", "stops": [...], "discrete": False, "min": 0.0, "max": 10.0}}`
- **Graduated vector classes:** `{"treetops.gpkg": {"field": "height_m", "name": "Tree Height", "classes": [(0.0, 5.0, "#ffffb2", "0 - 5 m"), ...]}}`
- **Self-styled:** `{"out.tif": {"self_styled": True}}` (node generates its own `.qml` sidecar).

#### Parameter Schema (`"config_schema"`)

Each key in `"config_schema"` becomes a widget in the **Inspector** (`lynceus/ui/inspector.py`):

```python
"config_schema": {
    "method": {
        "type": "str",
        "default": "mean",
        "label": "Summary statistic",
        "options": [
            ("Mean value", "mean"),
            ("Median value", "median"),
        ],
        "option_hints": {
            "mean": "Arithmetic mean across valid pixels.",
            "median": "Robust to extreme outliers.",
        },
        "description": "Statistic computed across valid raster cells.",
        "impact": "Median avoids skew from isolated canopy spikes.",
        "group": "Statistics",
    },
    "nodata_value": {
        "type": "float",
        "default": -9999.0,
        "minimum": -99999.0,
        "maximum": 99999.0,
        "step": 1.0,
        "label": "Fallback NoData value",
        "description": "Value used when the input raster lacks a NoData tag.",
        "group": "Advanced",
        "advanced": True,
        "visible_when": {"use_custom_nodata": True},
    },
}
```

Supported `config_schema` keys:
- `"type"`: `"str"`, `"int"`, `"float"`, `"bool"` (note: `"list"` is also used in schemas and renders as a line edit unless `"options"` is provided).
- `"default"`: default value matching `"type"`.
- `"label"`: human-readable label (falls back to `key.replace("_", " ")`).
- `"description"`: tooltip and fallback help text.
- `"impact"`: helper text rendered beneath the widget.
- `"group"`: collapsible/visual group header in Inspector.
- `"advanced"`: `bool` — places the field under **Advanced options**.
- `"minimum"` / `"min"`, `"maximum"` / `"max"`, `"step"`: numeric bounds and spinbox increment (`float` displays 3 decimals).
- `"options"` (or `"enum"`): list of values or `(label, data)` 2-tuples (renders a `QComboBox`).
- `"option_hints"`: `dict[str, str]` mapping option data value to live hint text below the dropdown.
- `"visible_when"`: `dict[str, Any]` matching another parameter's value (scalar, `bool`, or list/tuple/set of allowed values) to toggle field visibility dynamically.

### 3.5 Internationalization (`.i18n.json` Sidecars)

For every node file `<stem>.py`, you may place a `<stem>.i18n.json` file right next to it (or inline `NODE_TRANSLATIONS` in the `.py` module; the sidecar overrides `NODE_TRANSLATIONS`):

```json
{
  "es": {
    "Raster Summary": "Resumen de ráster",
    "Compute basic statistics (min, max, mean, std) for a GeoTIFF raster.": "Calcula estadísticas básicas (mín., máx., media, desv. est.) para un ráster GeoTIFF.",
    "Statistics": "Estadísticas",
    "Ignore NoData pixels": "Ignorar píxeles NoData"
  }
}
```

- Keys are **exact English source strings** from `NODE_NAME`, `NODE_CATEGORY`, `NODE_SUBCATEGORY`, `NODE_DESCRIPTION`, `PortDef(..., name=...)`, and `config_schema` (`label`, `description`, `impact`, `group`, `options` labels, `option_hints`).
- **Important (`lynceus/plugins/locale.py`):** Node sidecars only supplement languages already enabled by an installed **locale pack** (`kind: "locale"`). A node sidecar alone never adds a language to the Preferences dropdown.

### 3.6 Complete End-to-End Worked Example

Below is a complete, minimal, idiomatic `node` pack (`acme_tools`) that passes `extension_tool validate` with **zero errors and zero warnings**.

Folder layout:

```text
acme_tools/
├── manifest.json
└── nodes/
    ├── raster_summary.py
    └── raster_summary.i18n.json
```

#### `acme_tools/manifest.json`

```json
{
  "schema_version": 2,
  "id": "acme_tools",
  "version": "1.0.0",
  "kind": "node",
  "display_name": "Acme Raster Tools",
  "description": "Compute basic summary statistics from any GeoTIFF raster.",
  "author": "Jane Doe",
  "license": "GPL-3.0-or-later",
  "min_app_version": "0.1.0b7",
  "payload": {
    "nodes": [
      {
        "id": "acme_tools.raster_summary",
        "file": "nodes/raster_summary.py"
      }
    ]
  }
}
```

#### `acme_tools/nodes/raster_summary.py`

```python
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Jane Doe
"""Node -- Raster Summary (basic valid-pixel statistics to CSV)."""

from __future__ import annotations

from pathlib import Path

from lynceus.nodes.ports import PortDef, PortType

NODE_ID = "acme_tools.raster_summary"
NODE_NAME = "Raster Summary"
NODE_CATEGORY = "Geospatial/Raster"
NODE_SUBCATEGORY = "Analysis"
NODE_AUTHOR = "Jane Doe"
NODE_FOLDER = "acme_tools"
NODE_LICENSE = "GPL-3.0-or-later"
NODE_DESCRIPTION = (
    "<b>Raster Summary</b> -- Valid-Pixel Statistics Table<br><br>"
    "Reads band 1 of any connected raster (DTM, DSM, CHM, or imagery) and "
    "writes a CSV table with valid pixel count, min, max, mean, and std."
)

INPUTS = (PortDef(PortType.RASTER, name="Raster"),)
OUTPUTS = (PortType.TABLE,)

PROCESSING_SPECS = {
    "barrier_task": "barrier_raster_summary",
    "input_ports": ("raster",),
    "output_ports": ("table",),
    "output_files": {"table": "raster_summary.csv"},
    "output_globs": ("raster_summary.csv", "*/raster_summary.csv"),
    "config_schema": {
        "band": {
            "type": "int",
            "default": 1,
            "minimum": 1,
            "maximum": 64,
            "label": "Band index (1-based)",
            "description": "1-based raster band number to summarize.",
            "group": "Input",
        },
        "ignore_nodata": {
            "type": "bool",
            "default": True,
            "label": "Ignore NoData pixels",
            "description": "Exclude NoData and non-finite pixels from statistics.",
            "group": "Statistics",
        },
    },
}


def barrier_raster_summary(ctx: dict) -> dict:
    """Compute band summary statistics and write raster_summary.csv."""
    import csv
    import numpy as np
    import rasterio
    from rasterio.windows import Window

    from lynceus.nodes._paths import scoped_file
    from lynceus.processing import provenance

    src_raw = ctx.get("raster_path") or ctx.get("in0_path") or ""
    src_path = Path(src_raw)
    if not src_raw or not src_path.is_file():
        raise RuntimeError("Raster Summary requires a connected Raster input.")

    band_idx = int(ctx.get("band", 1))
    ignore_nodata = bool(ctx.get("ignore_nodata", True))

    count = 0
    total_sum = 0.0
    total_sq = 0.0
    min_val = float("inf")
    max_val = float("-inf")

    with rasterio.open(src_path) as ds:
        if band_idx < 1 or band_idx > ds.count:
            raise RuntimeError(
                f"Raster Summary: band {band_idx} out of range (1..{ds.count})."
            )
        nodata = ds.nodata
        strip = 1024
        for r0 in range(0, ds.height, strip):
            bh = min(strip, ds.height - r0)
            arr = ds.read(band_idx, window=Window(0, r0, ds.width, bh)).astype(
                np.float64
            )
            if ignore_nodata:
                valid = np.isfinite(arr)
                if nodata is not None and np.isfinite(float(nodata)):
                    valid &= arr != float(nodata)
                vals = arr[valid]
            else:
                vals = arr.ravel()
            if vals.size == 0:
                continue
            count += int(vals.size)
            total_sum += float(vals.sum())
            total_sq += float(np.square(vals).sum())
            min_val = min(min_val, float(vals.min()))
            max_val = max(max_val, float(vals.max()))

    mean_val = (total_sum / count) if count > 0 else float("nan")
    var_val = max(0.0, (total_sq / count) - mean_val * mean_val) if count > 0 else float("nan")
    std_val = float(np.sqrt(var_val)) if count > 0 else float("nan")

    out_csv = Path(scoped_file(ctx, "raster_summary.csv"))
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["metric", "value"])
        writer.writerow(["band", band_idx])
        writer.writerow(["valid_pixels", count])
        writer.writerow(["min", f"{min_val:.6f}" if count else ""])
        writer.writerow(["max", f"{max_val:.6f}" if count else ""])
        writer.writerow(["mean", f"{mean_val:.6f}" if count else ""])
        writer.writerow(["std", f"{std_val:.6f}" if count else ""])

    prov_doc = provenance.build_provenance(ctx, out_csv.name)
    provenance.write_sidecar(out_csv, prov_doc, {"node_id": NODE_ID, "band": band_idx})

    return {
        "file": str(out_csv),
        "kind": "Raster Summary",
        "node": NODE_ID,
    }
```

#### `acme_tools/nodes/raster_summary.i18n.json`

```json
{
  "es": {
    "Raster Summary": "Resumen de ráster",
    "Band index (1-based)": "Índice de banda (desde 1)",
    "Ignore NoData pixels": "Ignorar píxeles NoData",
    "Statistics": "Estadísticas"
  }
}
```

---

## 4. Creating Locale Packs & Theme Packs

### 4.1 Locale Packs (`kind: "locale"`)

A locale pack consists of `manifest.json` (`"kind": "locale"`, `"payload": {"catalog": "<lang>.json"}`) and `<lang>.json`:

```json
{
  "es": {
    "File": "Archivo",
    "Run Pipeline": "Ejecutar flujo",
    "- {n} node(s) added": "- {n} nodo(s) añadido(s)"
  }
}
```

Rules (`lynceus/plugins/locale.py` & `lynceus/tools/extension_tool.py`):
- Top-level key is the language code (lowercased internally for lookup, e.g. `"es"`, `"pt-br"`, `"ja"`).
- Inner keys are **exact English source strings**; values are translated strings.
- **Placeholder parity:** Any `{...}` format tokens in the English key (e.g. `{n}`, `{name}`) must appear with matching `{` / `}` counts in the translation. `extension_tool validate` warns on empty values or placeholder mismatches.
- **Missing keys:** Fall back silently to the original English string.
- **RTL support:** `RTL_LANGS = ("ar",)` automatically mirrors Qt layouts when `"ar"` is active.
- Reference baseline: see `extensions/locales/es/es.json` in the repository for the complete UI/core string inventory.

### 4.2 Theme Packs (`kind: "theme"`)

A theme pack consists of `manifest.json` (`"kind": "theme"`, `"payload": {"palette": "theme.json"}`) and `theme.json` containing any subset of the **12 fixed roles** (`THEME_ROLES` in `lynceus/plugins/theme.py`):

| Role | Default Hex | Purpose in QSS / QPalette / Canvas (`lynceus/ui/theming.py`) |
| :--- | :--- | :--- |
| `background` | `#0b0f1a` | Deep application/window background |
| `surface` | `#1c2333` | Panels, tree views, menus, node fill |
| `border` | `#2f3a4f` | Panel borders, hover, node border |
| `border_strong` | `#3a465c` | Button hover, tree selection |
| `text` | `#e6e9f0` | Primary text (headings, node titles, lockup recolor) |
| `text_body` | `#aeb7c6` | Body text (node labels) |
| `muted` | `#8a93a6` | Secondary text, hints, category captions |
| `accent` | `#7d9fd4` | Selection, focus rings, progress bar |
| `danger` | `#e08a8a` | Close hover, error states |
| `amber` | `#c9a86a` | Modified parameter highlights, warnings |
| `canvas_bg` | `#0b0f1a` | Node-editor canvas background |
| `wire` | `#8a93a6` | Connection wires between ports |

Example `extensions/themes/nord/theme.json`:

```json
{
  "background": "#2e3440",
  "surface": "#3b4252",
  "border": "#434c5e",
  "border_strong": "#4c566a",
  "text": "#eceff4",
  "text_body": "#d8dee9",
  "muted": "#a2b0d0",
  "accent": "#88c0d0",
  "danger": "#bf616a",
  "amber": "#ebcb8b",
  "canvas_bg": "#2e3440",
  "wire": "#7c8aa5"
}
```

- All values must match `^#[0-9a-fA-F]{6}$`.
- Missing roles fall back to the default dark palette (partial palettes are valid, though `extension_tool validate` warns if fewer than 12 roles are provided). Unknown roles or invalid hex strings are ignored with a warning.

---

## 5. CLI Workflow (`lynceus.tools.extension_tool`)

Run from the repository root using the project virtual environment:

### 5.1 `scaffold` — Create a Pack Skeleton

```powershell
# Node pack
.venv\Scripts\python -m lynceus.tools.extension_tool scaffold my_pack --kind node --author "Jane Doe"

# Locale pack
.venv\Scripts\python -m lynceus.tools.extension_tool scaffold pt-PT --kind locale --lang pt-PT --author "Jane Doe"

# Theme pack
.venv\Scripts\python -m lynceus.tools.extension_tool scaffold my_theme --kind theme --author "Jane Doe"
```

Verified flags for `scaffold`:
- `path`: target folder
- `--author` (**required**): pack author attribution
- `--kind {node,locale,theme}` (default: `node`)
- `--name`: pack ID (defaults to target folder name)
- `--lang` (default: `es`): locale catalog language code (`--kind locale`)
- `--homepage`, `--repository`, `--issues`, `--documentation`, `--donate`, `--tags` (comma-separated), `--contributors` (comma-separated) — *note: for `--kind locale`, only `--repository` is accepted among these optional metadata flags*
- `--force`: overwrite existing `manifest.json` (preserves existing node/catalog/palette files)

### 5.2 `validate` — Static Check (Zero Code Execution)

```powershell
.venv\Scripts\python -m lynceus.tools.extension_tool validate my_pack
.venv\Scripts\python -m lynceus.tools.extension_tool validate my_pack\nodes\my_node.py
.venv\Scripts\python -m lynceus.tools.extension_tool validate my_pack.lxpkg
.venv\Scripts\python -m lynceus.tools.extension_tool validate my_pack\theme.json
```

Accepts: a node `.py` file, a node folder, a pack folder or `manifest.json`, a `.lxpkg`/`.lxext` archive, or a payload `.json` file (`theme.json` / `<lang>.json`). Errors exit non-zero; warnings print advice.

### 5.3 `pack` — Bundle into `.lxpkg`

```powershell
# Pack mode (folder with manifest.json, or manifest.json directly)
.venv\Scripts\python -m lynceus.tools.extension_tool pack my_pack -o my_pack.lxpkg

# Standalone node bundle mode (one or more .py files, or folder without manifest.json; auto-includes <stem>.i18n.json)
.venv\Scripts\python -m lynceus.tools.extension_tool pack nodes\my_node.py -o my_node.lxpkg
```

Default `-o` / `--output` names: `<pack_id>.lxpkg` for a pack with `manifest.json`, `<folder>.lxpkg` for a single folder without manifest, or `extensions.lxpkg` for multiple `.py` files. Excludes `.*`, `cache/`, `__pycache__/`, and `*.pyc`.

---

## 6. Runtime Dependencies & AI Agent Checklist

### 6.1 Guaranteed Third-Party Packages

The following packages are explicitly verified in `tests/test_packaging.py` (`test_guaranteed_third_party_imports`) and pinned in `requirements.txt` for the Windows installer:

| Import Name | Package (`requirements.txt`) | Notes |
| :--- | :--- | :--- |
| `numpy` | `numpy==2.5.2` | Arrays & vectorized math |
| `laspy` (+ `lazrs`) | `laspy[lazrs]==2.7.0` | LAS/LAZ point-cloud I/O |
| `rasterio` | `rasterio==1.5.1` | GeoTIFF/VRT raster I/O (GDAL/PROJ bundled) |
| `scipy` | `scipy==1.18.1` | Spatial KD-trees, filters, scientific routines |
| `shapely` | `shapely==2.1.2` | Vector geometry ops |
| `geopandas` | `geopandas==1.1.4` | GeoDataFrames (`pyogrio` engine) |
| `psutil` | `psutil==7.2.2` | RAM & CPU inspection |
| `PIL` | `Pillow==12.3.0` | Raster image encode/decode |
| `PySide6` | `PySide6[Essentials,Addons]==6.11.2` | GUI only (**do not import in nodes**) |
| `OpenGL` | `PyOpenGL==3.1.10` | 3D viewer only (**do not import in nodes**) |

Additional packages pinned in `requirements.txt` and collected in `build/LynceusScan.spec`: `pandas==3.0.5`, `pyogrio==0.13.0`, `affine==3.0.0`, `contourpy==1.3.3`, `openpyxl==3.1.5`, `ezdxf==1.4.5` (plus Python 3.13 standard library).

**NOT guaranteed (do not assume installed):** `matplotlib` (explicitly excluded in `LynceusScan.spec`), `scikit-learn`, `torch`, `cv2`, `pdal`, `open3d`, `requests`, or any unlisted PyPI package. If your node uses optional packages, wrap the import in `try / except ImportError` and raise a clear `RuntimeError`.

### 6.2 AI Agent Do / Don't Checklist

- **DO** keep `NODE_*`, `INPUTS`, `OUTPUTS`, and `PORT_TYPE_DEFS` as plain AST-evaluable literals at module top level.
- **DO** validate with `python -m lynceus.tools.extension_tool validate <target>` before finishing.
- **DO** use `scoped_file(ctx, filename)` for processing barriers, `clean_out_path(tile, ctx, folder)` for `POINT_CLOUD` tile tasks, `scoped_dir(ctx, subdir)` for per-tile rasters/partials, and `node_dir_name(ctx)` / `barrier_input_file()` for file-input barriers (`input_file_key` + `session_file`).
- **DO** include `"*/<filename>"` alongside `"<filename>"` in `output_globs` when using `scoped_file()` so branch-scoped runs match cache reuse cleanly.
- **DO** check `str(raw_path)` before wrapping in `Path(...)` (because `Path("")` evaluates to `Path(".")` which exists!).
- **DO** use `ctx["_raster_grid_memory_budget_bytes"]` / windowed `rasterio` reads when processing full mosaics so huge rasters do not OOM.
- **DO** use `lynceus.resources.resource_path(...)` for core assets if needed, and resolve extension-local data relative to `Path(__file__).resolve().parent`, never `Path.cwd()`.
- **DON'T** import `PySide6`, `OpenGL`, or any GUI module inside a node `.py` file.
- **DON'T** name `barrier_task` with two parameters `(upstream_results, ctx)` — the engine always calls `barrier_task(ctx)`.
- **DON'T** call `scoped_file()` in a node declaring `session_file` without `output_files` (`extension_tool validate` rejects this).
- **DON'T** use placeholder `NODE_AUTHOR` values (`"Your Name"`, `"test"`, `"todo"`).
- **DON'T** write outside `ctx["session_dir"]` or mutate input files in place.

---

## 7. Distribution & Installation

### 7.1 Installing in LynceusScan (Users)

1. Open LynceusScan and go to **File → Extensions...**
2. Install via any of:
   - Clicking **Import extension...** and selecting a `.lxpkg` (or `.lxext` / `.py` / `manifest.json`),
   - Clicking **Import pack folder...** and selecting an unpacked folder containing `manifest.json`, or
   - **Dragging & dropping** a `.lxpkg` / `.py` / pack folder directly onto the Extensions dialog.
3. If the pack or node declares a `eula` / `NODE_EULA`, review and accept it in the Extensions dialog before adding the node to the canvas or running a pipeline.

### 7.2 Sharing with the Community

Publish your validated `.lxpkg` or pack folder to the community catalog repository:  
<https://github.com/Danico19827/LynceusScan-Extensions>

Starting in Beta 7, the online catalog is distributed as a signed index (`v1/index.json` paired with an Ed25519 signature `index.json.sig`).
