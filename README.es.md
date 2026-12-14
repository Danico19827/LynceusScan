# LynceusScan — Beta pública (`0.1.0b7`)

> **English version:** [README.md](README.md) · **Guía rápida de 5 minutos:** [docs/quickstart.md](docs/quickstart.md) · **Autoría de extensiones:** [EXTENSIONES.es.md](EXTENSIONES.es.md) ([en](EXTENSIONS.md))

**LynceusScan** es una aplicación de escritorio de **ETL visual *out-of-core*** y una CLI *headless* para flujos de trabajo geoespaciales a gran escala — tuberías **LiDAR**, **Ráster**, **Imágenes Satelitales (STAC)**, **Vector** y **Tablas** — con visores 2D/3D en vivo, caché direccionada por contenido, archivos *sidecar* de proveniencia auditables y generación automática de proyectos **QGIS (`.qgz`)**.

- **Licencia del núcleo:** `GPL-3.0-or-later` ([LICENSE](LICENSE)) · Términos comerciales / doble licenciamiento y extensiones ([NOTICE](NOTICE), [EXTENSIONES.es.md](EXTENSIONES.es.md))
- **Idioma y temas integrados:** El núcleo incluye interfaz en **inglés** (`en`) con **23 temas visuales integrados** (`default` + 22 packs de tema) y soporta **packs de idioma** descargables (`.lxpkg`).
- **Sitio web y documentación:** https://danico19827.github.io/LynceusScan-Web/ · **Documentación:** https://danico19827.github.io/LynceusScan-Web/docs/
- **Catálogo de extensiones:** https://github.com/Danico19827/LynceusScan-Extensions
- **Incidencias y contacto:** https://github.com/Danico19827/LynceusScan/issues · `lynceusscan@gmail.com`

> **Aviso de Beta pública (`0.1.0b7`):** LynceusScan ejecuta flujos reales de varios gigabytes en LiDAR, ráster, satélite, vector y datos tabulares de punta a punta, pero los esquemas de nodos, el formato de las sesiones y los archivos de proyecto `.lynx` todavía pueden evolucionar antes de la versión `1.0`. Verifica siempre tus resultados frente a puntos de control en terreno (normas ASPRS/USGS) antes de usarlos en producción o con fines comerciales.

---

## Tabla de contenidos

1. [Instalación](#instalación)
   - [Opción A: Instalador para Windows (`.exe` por usuario)](#opción-a-instalador-para-windows-exe-por-usuario)
   - [Opción B: Ejecutar desde fuentes (Python 3.13)](#opción-b-ejecutar-desde-fuentes-python-313)
   - [Ubicación de datos de usuario y salidas](#ubicación-de-datos-de-usuario-y-salidas)
2. [Guía rápida paso a paso (Tu primer flujo de trabajo)](#guía-rápida-paso-a-paso-tu-primer-flujo-de-trabajo)
   - [Paso 1: Iniciar y partir desde una plantilla o lienzo vacío](#paso-1-iniciar-y-partir-desde-una-plantilla-o-lienzo-vacío)
   - [Paso 2: Agregar nodos y conectar puertos tipados](#paso-2-agregar-nodos-y-conectar-puertos-tipados)
   - [Paso 3: Editar de forma eficiente (Grupos, Silenciar, Reemplazar, Insertar en cable)](#paso-3-editar-de-forma-eficiente-grupos-silenciar-reemplazar-insertar-en-cable)
   - [Paso 4: Ejecutar, reutilizar caché e inspeccionar salidas (Visores 2D/3D/Tabla y QGIS)](#paso-4-ejecutar-reutilizar-caché-e-inspeccionar-salidas-visores-2d3dtabla-y-qgis)
3. [Catálogo de nodos integrados (112 nodos por dominio)](#catálogo-de-nodos-integrados-112-nodos-por-dominio)
   - [Conceptos clave del flujo de procesamiento](#conceptos-clave-del-flujo-de-procesamiento)
   - [Geospatial/LiDAR (34 nodos)](#geospatiallidar-34-nodos)
   - [Geospatial/Raster (29 nodos)](#geospatialraster-29-nodos)
   - [Geospatial/Imagery (7 nodos)](#geospatialimagery-7-nodos)
   - [Geospatial/Vector (22 nodos)](#geospatialvector-22-nodos)
   - [Geospatial/ML (5 nodos)](#geospatialml-5-nodos)
   - [Table (11 nodos)](#table-11-nodos)
   - [Flow (4 nodos)](#flow-4-nodos)
4. [Extensiones y packs de idioma](#extensiones-y-packs-de-idioma)
5. [Referencia de CLI (Automatización headless)](#referencia-de-cli-automatización-headless)
6. [Arquitectura y mapa del repositorio (Para agentes de IA y colaboradores)](#arquitectura-y-mapa-del-repositorio-para-agentes-de-ia-y-colaboradores)
   - [Comandos de verificación y benchmark](#comandos-de-verificación-y-benchmark)
7. [Licencia, contribuciones y privacidad](#licencia-contribuciones-y-privacidad)

---

## Instalación

### Opción A: Instalador para Windows (`.exe` por usuario)

1. Descarga `LynceusScan-Setup-0.1.0b7.exe` desde [GitHub Releases](https://github.com/Danico19827/LynceusScan/releases).
2. Ejecuta el instalador de Inno Setup (`packaging/LynceusScan.iss`). Se instala **por usuario** en `%LOCALAPPDATA%\Programs\LynceusScan` (no requiere permisos de administrador) y asocia los archivos de proyecto `.lynx`.
   - *Nota:* Los ejecutables beta no están firmados digitalmente, por lo que Windows SmartScreen puede pedir confirmación en el primer inicio.
3. Abre **LynceusScan** desde el menú Inicio y acepta los Términos y Condiciones de primer arranque.
4. **Instalación silenciosa / automatizada:**
   ```powershell
   .\LynceusScan-Setup-0.1.0b7.exe /VERYSILENT /SUPPRESSMSGBOXES /NORESTART
   ```
   Por defecto, al desinstalar se conservan tus datos de usuario (a menos que elijas borrarlos explícitamente en el desinstalador interactivo).

### Opción B: Ejecutar desde fuentes (Python 3.13)

Requisitos: **Python 3.13** en Windows 10/11 (o Linux con un entorno compatible de Qt/OpenGL).

```powershell
git clone https://github.com/Danico19827/LynceusScan.git
cd LynceusScan
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python main.py
```

Para abrir un proyecto `.lynx` directamente (saltando la lanzadora inicial):

```powershell
.venv\Scripts\python main.py ruta\al\proyecto.lynx
```

<details>
<summary>Dependencias directas fijadas en <code>requirements.txt</code></summary>

| Paquete | Versión | Propósito |
|---|---|---|
| `PySide6[Essentials,Addons]` | `6.11.2` | Interfaz de escritorio (`lynceus/ui/`) |
| `numpy` | `2.5.2` | Arreglos numéricos y procesamiento en grillas por tiles |
| `laspy[lazrs]` | `2.7.0` | Lectura y escritura en streaming de nubes LAS / LAZ |
| `PyOpenGL` | `3.1.10` | Visores 3D acelerados por hardware para nubes de puntos y mallas |
| `rasterio` | `1.5.1` | E/S por ventanas de GeoTIFF / VRT y bindings GDAL/PROJ |
| `scipy` | `1.18.1` | Árboles espaciales y filtrado (SOR/ROR, interpolación) |
| `shapely` | `2.1.2` | Geometrías vectoriales y operaciones topológicas |
| `geopandas` | `1.1.4` | Marcos espaciales vectoriales y atributos |
| `psutil` | `7.2.2` | Planificación adaptativa AIMD de workers según RAM disponible |
| `Pillow` | `12.3.0` | Rasterización de iconos e imágenes |
| `pandas` | `3.0.5` | Transformaciones tabulares y flujos CSV/Excel |
| `pyogrio` | `0.13.0` | Lectura/escritura por bloques de GeoPackage / vectores |
| `affine` | `3.0.0` | Matemática de geotransformaciones afines para ráster |
| `contourpy` | `1.3.3` | Extracción de curvas de nivel por ventanas |
| `openpyxl` | `3.1.5` | Lectura y escritura de tablas Excel (`.xlsx`) |
| `ezdxf` | `1.4.5` | Importación y exportación vectorial AutoCAD DXF |

</details>

### Ubicación de datos de usuario y salidas

- **Datos de usuario (`%APPDATA%\LynceusScan\` en Windows, `$XDG_DATA_HOME/LynceusScan` en Linux):**
  - `extensions/` — archivos `.py` de nodos instalados, carpetas de packs, packs de idioma y temas
  - `templates/` — plantillas de proyecto guardadas por el usuario (`.lynx`)
  - `terms.json`, `eulas.json`, `disabled.json` — aceptación de términos, EULAs por pack e IDs de extensiones deshabilitadas
- **Salidas de sesión:**
  - Aplicación instalada: `%LOCALAPPDATA%\LynceusScan\output\`
  - Ejecución desde fuentes: `<repo>\output\` (personalizable en **Tools → Preferences → General → Output folder** —*Herramientas → Preferencias → General → Carpeta de salida*— o mediante `--output` en la CLI)

---

## Guía rápida paso a paso (Tu primer flujo de trabajo)

*(Nota: los nombres de menús y nodos en el núcleo están en inglés; si instalas el pack de idioma español, verás sus equivalentes traducidos en la interfaz.)*

### Paso 1: Iniciar y partir desde una plantilla o lienzo vacío

1. Al arrancar por primera vez, acepta el diálogo de Términos y Condiciones.
2. El **Start Launcher** (lanzadora inicial) permite abrir un **Blank Canvas** (lienzo vacío), **Open an existing `.lynx` project** (abrir proyecto existente), elegir entre **Recent Projects** (proyectos recientes), ir directo a **Quick Tools** (tarjetas 2×2, incluido el Inspector independiente de nubes de puntos) o iniciar desde una de las **9 plantillas de proyecto localizadas incluidas** (almacenadas en `templates/`, reparadas y auto-ordenadas en `0.1.0b7`):
   - *Análisis profundo de archivo LiDAR* · *Cambio de vegetación entre dos CHM* · *Dataset grande segmentado y consolidado* · *Diagnóstico de vuelo LiDAR* · *Inventario forestal (LiDAR + extensiones)* · *Limpieza de nube LiDAR* · *Modelos de terreno de alta resolución (LiDAR)* · *Simulación Hidrológica y Malla 3D (DTM)* · *Índices de vegetación (multiespectral)*
   - Al abrir una plantilla se crea una **copia sin título** para que el archivo original de la plantilla nunca se sobrescriba.
   - También puedes abrir plantillas en cualquier momento desde **File → New From Template...** (*Archivo → Nuevo desde plantilla...*) o guardar tu propio grafo con **File → Save as Template...** (*Archivo → Guardar como plantilla...*).

### Paso 2: Agregar nodos y conectar puertos tipados

Construyamos desde cero un flujo LiDAR de 6 nodos para terreno y dosel:

1. **Agrega los nodos** arrastrándolos desde la **Node Library** (árbol con buscador a la izquierda) o colocando el cursor sobre el lienzo y presionando **`Tab`** o **`Shift+A`** para abrir **Quick Insert**:
   - `Load LAS/LAZ` (`Geospatial/LiDAR → Source`)
   - `Classify Ground` (`Geospatial/LiDAR → Terrain`)
   - `Generate DTM` (`Geospatial/LiDAR → Terrain`)
   - `Generate DSM` (`Geospatial/LiDAR → Terrain`)
   - `Generate CHM` (`Geospatial/LiDAR → Terrain`)
   - `Contour Lines` (`Geospatial/Raster → Terrain`)
2. **Elige tu archivo de entrada y estrategia:**
   - En `Load LAS/LAZ`, haz clic en **Browse** (o usa el panel **Inspector** a la derecha) y selecciona cualquier archivo `.las` o `.laz`.
   - En `Classify Ground`, elige una estrategia en el desplegable (por ejemplo **`csf`** para bosque/terreno mixto o **`atin`** para relieve escarpado).
3. **Conecta los puertos tipados:**
   - Arrastra desde un conector de salida en el borde derecho de un nodo hasta un conector de entrada compatible en el borde izquierdo del siguiente nodo:
     - `Load LAS/LAZ` (*Point Cloud*) → `Classify Ground` (*Point Cloud*)
     - `Classify Ground` (*Point Cloud*) → `Generate DTM` (*Point Cloud*) **y** `Generate DSM` (*Point Cloud*)
     - `Generate DTM` (*Raster*) → `Generate CHM` (*DTM*) **y** `Contour Lines` (*Raster*)
     - `Generate DSM` (*Raster*) → `Generate CHM` (*DSM*)
   - Los **conectores sólidos** indican entradas obligatorias (`required=True`); los **conectores huecos** indican entradas opcionales (`required=False`, por ejemplo `Generate DTM` acepta opcionalmente líneas de quiebre o máscaras de agua). Solo pueden conectarse puertos de tipos compatibles (`Point Cloud`, `Raster`, `Imagery`, `Vector`, `Table` o el tipo genérico `Data`).

### Paso 3: Editar de forma eficiente (Grupos, Silenciar, Reemplazar, Insertar en cable)

- **Grupos y deshacer anidado (`Ctrl+Z`):** Selecciona varios nodos y presiona **`Ctrl+Shift+G`** (**Group selected** / *Agrupar seleccionados*) para colapsarlos en un nodo `Group` reutilizable (**`Ctrl+Shift+U`** desagrupa). Haz doble clic en un `Group` para entrar usando la barra de ruta (*breadcrumbs*; `Esc` sube un nivel). **`Ctrl+Z` / `Ctrl+Y` (`Ctrl+Shift+Z`)** deshacen y rehacen limpiamente *dentro* del grupo activo manteniendo tu selección y vista intactas.
- **Silenciar (*Mute* / Bypass) un nodo:** Haz clic derecho sobre cualquier nodo → **Mute node** (o **Unmute node**) para omitirlo durante la ejecución sin borrarlo; los nodos de paso 1-entrada / 1-salida se puentean automáticamente.
- **Reemplazar un nodo:** Haz clic derecho sobre un nodo → **Replace node...** (o arrastra un nodo compatible en salida desde la librería o el lienzo directamente encima de otro nodo) para intercambiar implementaciones conservando las conexiones compatibles.
- **Insertar un nodo en un cable:** Haz clic derecho sobre un cable → **Insert node...** (o arrastra un nodo compatible desde la librería directamente sobre un cable) para intercalarlo en línea. Haz doble clic sobre un cable para añadir puntos de quiebre (*waypoints*).
- **Vista y organización:** Presiona **`F`** para encuadrar todos los nodos, **`Ctrl+0`** para restablecer la vista, **`Ctrl+1`** para zoom al 100%, **`Ctrl+G`** para alternar el ajuste a cuadrícula, o haz clic en **Auto-Layout** en la barra flotante del lienzo (`auto_layout` simétrico con enrutamiento de cables consciente del arrastre). Una protección global de rueda evita desplazamientos accidentales en controles sin foco del Inspector. Al guardar (`Ctrl+S`), se preservan tanto el grafo como tu zoom y centro de vista actuales (`view`).

### Paso 4: Ejecutar, reutilizar caché e inspeccionar salidas (Visores 2D/3D/Tabla y QGIS)

1. Presiona **`F5`** o haz clic en **Run** en la barra flotante del lienzo.
   - Para nubes de puntos grandes, el **Asesor pre-vuelo** (**Pre-flight Advisor**) inspecciona la cabecera del archivo y ofrece ajustes en un clic para workers, presupuesto de RAM, resolución, procesamiento por lotes o **caché de tiles** (`keep_intermediates`).
   - Las ejecuciones posteriores **reutilizan automáticamente los nodos aguas arriba sin cambios** mediante huellas direccionadas por contenido.
2. Sigue el progreso en el lienzo e inspecciona los resultados en la galería inferior derecha **Outputs**:
   - **Visores 2D:** `Raster2DViewer`, `Map2DViewer` (capas superpuestas + mapas base predefinidos), `Vector2DViewer` e `ImageViewer`, con soporte para leyendas interactivas de clases, perfiles transversales de elevación y paneo/zoom.
   - **Visores 3D y QA/QC interactivo:** `PointCloud3DViewer` (visor OpenGL de LAS/LAZ con filtrado de clases ASPRS por shader GPU, modos de color, cortes transversales 3D y editor interactivo **Classify/Crop** con reglas de lazo/rectángulo/círculo/caja, pestañas independientes Classify/Crop, vista previa/reinicio manual y exportación asíncrona LAS/LAZ) y `Mesh3DViewer` (visor 3D de mallas de terreno e inundación en `.glb`). Abre el Inspector independiente de nubes de puntos QA/QC en cualquier momento desde **Tools → Explore & Edit**, la barra rápida o las tarjetas **Quick Tools** del Start Launcher.
   - **Visores tabulares y de metadatos:** `TableCsvViewer` (tablas CSV paginadas) y `JsonTreeViewer` (proveniencia y `quality_report.json`).
   - *(Consejo: usa **File → Open Preview...** (`Ctrl+Shift+O`) en cualquier momento para previsualizar archivos externos `.las`/`.laz`, `.tif`, `.gpkg`/`.geojson`, `.csv` o `.json` sin ejecutar ningún flujo.)*
3. **Abrir en QGIS:** Haz clic en **Open in QGIS** en el panel de Outputs/Runs (o haz doble clic en `lynceus.qgz` dentro de la carpeta de sesión). Cada sesión completada genera:
   - `artifacts/` — GeoTIFFs con teselado interno de 256×256 y pirámides, GeoPackages, CSVs, mallas `.glb`, archivos `.laz`/`.las` exportados y estilos `.qml` asociados
   - `lynceus.qgz` — proyecto QGIS autónomo y portable con rutas relativas `./artifacts/...`, grupos de capas, estilos continuos/paleteados/categorizados con `<labeling>` y capas nativas de nube de puntos `pdal`
   - `quality_report.json`, `qgis_project_manifest.json` y `provenance.json`

---

## Catálogo de nodos integrados (112 nodos por dominio)

Los **112 nodos integrados** se ejecutan sin Qt dentro de `lynceus/nodes/`, de modo que exactamente el mismo grafo se ejecuta de forma idéntica en la GUI y en la CLI *headless*.

### Conceptos clave del flujo de procesamiento

- **Tiling y segmentación (`Load LAS/LAZ`):** `Load LAS/LAZ` divide nubes de puntos grandes en bloques espaciales (`tile_size_m`, por defecto `100 m`) con solapamiento (`buffer_m`, por defecto `10 m`), reproyección automática opcional a UTM (`reproject_mode = auto_utm`), subdivisión adaptativa (`max_points_per_tile`), fusión de tiles dispersos (`merge_sparse_below`) y procesamiento secuencial por lotes seguro en memoria (`max_points_per_part` + `merge_segments`).
- **Nodos de estrategia:** Los nodos con múltiples algoritmos exponen una única interfaz unificada de puertos y un selector **Strategy** integrado:
  - `Classify Ground` (`lynceus.nodes.lidar.terrain.classify_ground`): **`pmf`** (Progressive Morphological Filter), **`csf`** (Cloth Simulation Filter), **`smrf`** (Simple Morphological Filter), **`mcc`** (Multiscale Curvature Classification), **`atin`** (Adaptive TIN).
  - `Terrain Derivatives` (`lynceus.nodes.raster.ops.terrain_derivatives`): **`slope`**, **`aspect`**, **`hillshade`**, **`multidirectional_hillshade`**, **`tri`**, **`tpi`**, **`roughness`**, **`curvature`**.
- **Puertos opcionales (`required=False`) y variables de tipo genéricas:** Los conectores opcionales se muestran huecos en el lienzo (por ejemplo la entrada opcional `DTM` de `Grid Vegetation`, el `Vector` AOI opcional de `Fetch Satellite Imagery` o las entradas extra opcionales de `Raster Calculator`). `Consolidate` utiliza un conector genérico `type_var="T"` que se adapta automáticamente a `Raster`, `Imagery`, `Vector` o `Table`.

<details>
<summary><h3>Geospatial/LiDAR (34 nodos)</h3></summary>

| Subcategoría | Nombre del nodo (`NODE_NAME`) | ID del módulo (`NODE_ID`) | Notas |
|---|---|---|---|
| **Source** | `File Info` | `lynceus.nodes.lidar.source.file_info` | Inspección de cabecera, CRS, conteo de puntos y QA |
| **Source** | `Load LAS/LAZ` | `lynceus.nodes.lidar.source.load_las_laz` | Streaming por tiles, auto-UTM, segmentación |
| **Source** | `Raster to Point Cloud` | `lynceus.nodes.lidar.source.raster_to_point_cloud` | Genera LAZ georreferenciado desde DEM/DSM + RGB opcional |
| **Cleaning** | `Classify Noise` | `lynceus.nodes.lidar.clean.class_noise` | Clasificación de valores atípicos SOR / ROR |
| **Cleaning** | `Clip by Polygon` | `lynceus.nodes.lidar.clean.clip_polygon` | Recorte por archivo poligonal o puerto `Vector` |
| **Cleaning** | `Colorize Point Cloud` | `lynceus.nodes.lidar.clean.colorize_cloud` | Muestreo de bandas RGB desde ráster o imagen |
| **Cleaning** | `Decimate` | `lynceus.nodes.lidar.clean.decimate` | Reducción/diezmado de puntos |
| **Cleaning** | `Denormalize Heights` | `lynceus.nodes.lidar.clean.denormalize_heights` | Restaura la cota Z absoluta a partir de un DTM |
| **Cleaning** | `Elevation Range` | `lynceus.nodes.lidar.clean.elevation_range` | Filtra puntos por rango de elevación Z |
| **Cleaning** | `Filter by Classification` | `lynceus.nodes.lidar.clean.filter_classification` | Conserva o descarta clases ASPRS |
| **Cleaning** | `Filter by QA Flags` | `lynceus.nodes.lidar.clean.filter_qa_flags` | Filtra banderas synthetic/keypoint/withheld/overlap |
| **Cleaning** | `Filter by Return` | `lynceus.nodes.lidar.clean.return_filter` | Primeros, últimos, únicos o múltiples retornos |
| **Cleaning** | `Intensity Range` | `lynceus.nodes.lidar.clean.intensity_range` | Filtra puntos por límites de intensidad |
| **Cleaning** | `Merge Point Clouds` | `lynceus.nodes.lidar.clean.merge_point_clouds` | Combina múltiples nubes LAZ/LAS o flujos por tiles |
| **Cleaning** | `Normalize Heights` | `lynceus.nodes.lidar.clean.normalize_heights` | Resta suelo / DTM para obtener altura sobre el terreno |
| **Cleaning** | `Reclassify Points` | `lynceus.nodes.lidar.clean.reclassify` | Reasigna o desclasifica clases LAS |
| **Cleaning** | `Sample Raster to Point Cloud` | `lynceus.nodes.lidar.clean.sample_raster_to_cloud` | Muestrea rásters arbitrarios hacia ExtraBytes |
| **Cleaning** | `Scan Angle` | `lynceus.nodes.lidar.clean.scan_angle` | Filtra puntos por ángulo de escaneo |
| **Cleaning** | `Transform Point Cloud` | `lynceus.nodes.lidar.clean.transform_point_cloud` | Reproyección de CRS, desplazamiento de datum/Z y escala |
| **Cleaning** | `Voxel Grid Downsampling` | `lynceus.nodes.lidar.clean.voxel_downsample` | Submuestreo mediante grilla de vóxeles 3D |
| **Terrain** | `Classify Above-Ground (ASPRS)` | `lynceus.nodes.lidar.terrain.classify_above_ground` | Clasifica vegetación y edificaciones sobre el suelo |
| **Terrain** | `Classify Ground` | `lynceus.nodes.lidar.terrain.classify_ground` | Estrategias: `atin`, `csf`, `mcc`, `pmf`, `smrf` |
| **Terrain** | `Generate CHM` | `lynceus.nodes.lidar.terrain.generate_chm` | Modelo de Altura de Dosel (DSM - DTM o normalizado) |
| **Terrain** | `Generate DSM` | `lynceus.nodes.lidar.terrain.generate_dsm` | Modelo Digital de Superficie |
| **Terrain** | `Generate DTM` | `lynceus.nodes.lidar.terrain.generate_dtm` | Modelo Digital de Terreno (líneas de quiebre/agua opcionales) |
| **Terrain** | `Vertical Datum & GCP Check` | `lynceus.nodes.lidar.terrain.vertical_datum` | Control de exactitud vertical y ajuste de sesgo frente a GCPs |
| **Analysis** | `Canopy Penetration` | `lynceus.nodes.lidar.analysis.canopy_penetration` | Penetración láser y proporción de retornos de suelo |
| **Analysis** | `Flightline Coverage` | `lynceus.nodes.lidar.analysis.flightline_coverage` | Solape por Point-Source-ID y cobertura de pasadas |
| **Analysis** | `Grid Metrics` | `lynceus.nodes.lidar.analysis.grid_metrics` | Estadísticas estándar por celda de Z e intensidad |
| **Analysis** | `Grid Vegetation` | `lynceus.nodes.lidar.analysis.grid_vegetation` | Métricas forestales verticales (entrada `DTM` opcional) |
| **Analysis** | `Intensity Orthophoto` | `lynceus.nodes.lidar.analysis.intensity_ortho` | Ráster reticulado de intensidad LiDAR |
| **Analysis** | `Point Density Raster` | `lynceus.nodes.lidar.analysis.point_density` | Ráster de densidad en puntos/m² |
| **Analysis** | `Scan Area & Perimeter` | `lynceus.nodes.lidar.analysis.scan_boundary` | Huella del levantamiento (alpha-shape / envolvente) |
| **Export** | `Export Point Cloud` | `lynceus.nodes.lidar.output.export_point_cloud` | Salida consolidada en `.laz` / `.las` |

</details>

<details>
<summary><h3>Geospatial/Raster (29 nodos)</h3></summary>

| Subcategoría | Nombre del nodo (`NODE_NAME`) | ID del módulo (`NODE_ID`) | Notas |
|---|---|---|---|
| **Input** | `Input Raster` | `lynceus.nodes.raster.input_raster` | Carga GeoTIFF / VRT / IMG / JP2 con preset QML |
| **Source** | `Fetch OGC WCS` | `lynceus.nodes.raster.ops.fetch_ogc_wcs` | Descarga coberturas desde servicios OGC WCS |
| **Terrain** | `Contour Lines` | `lynceus.nodes.raster.ops.contour_lines` | Curvas de nivel por ventanas + unión de líneas + etiquetas de índice |
| **Terrain** | `Cross-Section Profile` | `lynceus.nodes.raster.ops.cross_section` | Perfil de elevación o valor a lo largo de una línea |
| **Terrain** | `Flood & Flow Simulation 3D` | `lynceus.nodes.raster.ops.flood_simulation` | Simulación 3D de inundación y visualización `.glb` |
| **Terrain** | `Hydrology & Terrain Wetness` | `lynceus.nodes.raster.ops.hydrology` | Dirección de flujo, acumulación de flujo, TWI |
| **Terrain** | `Multi-Scale TPI & Landforms` | `lynceus.nodes.raster.ops.multiscale_tpi` | Clasificación de geoformas en múltiples radios |
| **Terrain** | `Stream Network` | `lynceus.nodes.raster.ops.stream_network` | Extracción de red de drenaje y orden de cauces |
| **Terrain** | `Terrain Derivatives` | `lynceus.nodes.raster.ops.terrain_derivatives` | 8 estrategias: `slope`, `aspect`, `hillshade`, `multidirectional_hillshade`, `tri`, `tpi`, `roughness`, `curvature` |
| **Terrain** | `Terrain Mesh 3D` | `lynceus.nodes.raster.ops.terrain_mesh` | Exporta malla 3D texturizada `.glb` |
| **Terrain** | `Zonal Cut/Fill Volume` | `lynceus.nodes.raster.ops.zonal_volume` | Volúmenes de desmonte y terraplén por polígono |
| **Transform** | `Band Stack & Split` | `lynceus.nodes.raster.ops.band_stack_split` | Apila múltiples rásters o extrae una banda individual |
| **Transform** | `Clip / Mask Raster` | `lynceus.nodes.raster.ops.clip_raster` | Recorta por polígono o caja delimitadora (*bounding box*) |
| **Transform** | `Focal & Morphological Filter` | `lynceus.nodes.raster.ops.focal_filter` | Filtros de media/mediana/Gaussiano y núcleos morfológicos |
| **Transform** | `Gap-Fill / Inpaint Raster` | `lynceus.nodes.raster.ops.gap_fill_raster` | Interpola vacíos NoData |
| **Transform** | `Merge Rasters` | `lynceus.nodes.raster.ops.merge_rasters` | Mosaico continuo de rásters solapados |
| **Transform** | `Polygonize Raster` | `lynceus.nodes.raster.ops.polygonize_raster` | Convierte clases ráster en polígonos vectoriales |
| **Transform** | `Reclassify Raster` | `lynceus.nodes.raster.ops.reclassify_raster` | Reasignación de rangos de valores o clases |
| **Transform** | `Reproject / Resample Raster` | `lynceus.nodes.raster.ops.reproject_raster` | Reproyección de CRS y remuestreo de resolución |
| **Analysis** | `CHM Difference` | `lynceus.nodes.raster.ops.chm_difference` | Cambio multitemporal de dosel (`CHM B - CHM A`) |
| **Analysis** | `Fire Weather Index (FWI)` | `lynceus.nodes.raster.ops.fire_weather_index` | CFFWIS (Van Wagner 1987) en formatos espaciales/tabulares |
| **Analysis** | `Land Cover Transition Matrix` | `lynceus.nodes.raster.ops.transition_matrix` | Tabla de transición clase a clase |
| **Analysis** | `Management Zones` | `lynceus.nodes.raster.ops.management_zones` | Polígonos de zonas de manejo por K-means o cuantiles |
| **Analysis** | `Raster Calculator` | `lynceus.nodes.raster.ops.raster_calculator` | Expresiones matemáticas seguras en numpy sobre hasta 4 rásters |
| **Analysis** | `Raster Difference` | `lynceus.nodes.raster.ops.raster_difference` | Diferencia numérica de rásters + cambio volumétrico |
| **Analysis** | `Sample Raster at Points` | `lynceus.nodes.raster.ops.sample_raster_points` | Extrae valores de banda ráster en entidades puntuales |
| **Analysis** | `Zonal Histogram` | `lynceus.nodes.raster.ops.zonal_histogram` | Conteo de clases o intervalos por polígono de zona |
| **Analysis** | `Zonal Statistics` | `lynceus.nodes.raster.ops.zonal_statistics` | Estadísticas mín/máx/media/desv/suma por polígono |
| **Export** | `Export Raster` | `lynceus.nodes.raster.ops.export_raster` | Exporta GeoTIFF con compresión, teselado y QML |

</details>

<details>
<summary><h3>Geospatial/Imagery (7 nodos)</h3></summary>

| Subcategoría | Nombre del nodo (`NODE_NAME`) | ID del módulo (`NODE_ID`) | Notas |
|---|---|---|---|
| **Source** | `Fetch Basemap Orthomosaic` | `lynceus.nodes.imagery.fetch_basemap_ortho` | GeoTIFF RGB georreferenciado de alta resolución desde tiles XYZ |
| **Source** | `Fetch Satellite Imagery` | `lynceus.nodes.imagery.fetch_satellite` | Streaming STAC COG en la nube (Sentinel-2 L2A, Landsat C2 L2, HLS 30 m) |
| **Source** | `Input Imagery` | `lynceus.nodes.imagery.input_imagery` | Carga imágenes ópticas/multiespectrales multibanda locales |
| **Preprocess** | `Cloud & Shadow Mask` | `lynceus.nodes.imagery.cloud_mask` | Enmascara nubes, cirros y sombras mediante bandas QA/SCL |
| **Indices** | `Band Composite (RGB)` | `lynceus.nodes.imagery.band_composite` | Visualizaciones satelitales RGB de falso color y temáticas |
| **Indices** | `Spectral Index` | `lynceus.nodes.raster.ops.vegetation_index` | NDVI, NDRE, GNDVI, NDMI, NDWI, NBR, NDBI, SAVI, VARI, GLI o fórmula personalizada |
| **Analysis** | `Satellite Time Series` | `lynceus.nodes.imagery.time_series` | Compuesto STAC multifecha y estadísticas temporales |

</details>

<details>
<summary><h3>Geospatial/Vector (22 nodos)</h3></summary>

| Subcategoría | Nombre del nodo (`NODE_NAME`) | ID del módulo (`NODE_ID`) | Notas |
|---|---|---|---|
| **Input** | `CSV Points to Vector` | `lynceus.nodes.vector.csv_to_vector` | Construye capa vectorial de puntos desde columnas XY o WKT |
| **Input** | `Draw Polygons` | `lynceus.nodes.vector.draw_polygons` | Digitalizador interactivo de polígonos sobre mapa satelital |
| **Input** | `Input DXF (CAD)` | `lynceus.nodes.vector.input_dxf` | Importa planos AutoCAD `.dxf` mediante `ezdxf` |
| **Input** | `Input Vector` | `lynceus.nodes.vector.input_vector` | Carga `.gpkg`, `.shp`, `.geojson`, etc. |
| **Source** | `Fetch OGC Features (WFS / API)` | `lynceus.nodes.vector.fetch_ogc_features` | Consulta endpoints OGC WFS / OGC API Features |
| **Source** | `Fetch OSM` | `lynceus.nodes.vector.fetch_osm` | Descarga vectores de OpenStreetMap para un AOI |
| **Geometry** | `Edit Vector` | `lynceus.nodes.vector.edit_vector` | Editor interactivo sobre mapa satelital para capas vectoriales existentes |
| **Geometry** | `Geometry Type Converter` | `lynceus.nodes.vector.geometry_converter` | Convierte entre puntos/líneas/polígonos (centroides, bordes) |
| **Geometry** | `Multipart <-> Singlepart` | `lynceus.nodes.vector.multipart_singlepart` | Explota o agrupa multigeometrías |
| **Geometry** | `Simplify / Smooth / Densify` | `lynceus.nodes.vector.simplify_smooth` | Douglas-Peucker, suavizado Chaikin, densificación |
| **Transform** | `Buffer Vector` | `lynceus.nodes.vector.transform.buffer_vector` | Áreas de influencia fijas o basadas en atributo |
| **Transform** | `Clip Vector` | `lynceus.nodes.vector.transform.clip_vector` | Recorta geometrías usando capa máscara |
| **Transform** | `Dissolve Vector` | `lynceus.nodes.vector.transform.dissolve_vector` | Disuelve entidades con agregación de atributos |
| **Transform** | `Overlay Vector` | `lynceus.nodes.vector.transform.overlay_vector` | Intersección, unión, diferencia y diferencia simétrica |
| **Transform** | `Rasterize Vector` | `lynceus.nodes.vector.transform.rasterize_vector` | Graba atributos vectoriales sobre grilla GeoTIFF |
| **Transform** | `Reproject Vector` | `lynceus.nodes.vector.transform.reproject_vector` | Transforma el CRS vectorial |
| **Analysis** | `Point Interpolation` | `lynceus.nodes.vector.analysis.point_interpolation` | Interpolación IDW / lineal / vecino más cercano desde puntos |
| **Analysis** | `Spatial Join` | `lynceus.nodes.vector.analysis.spatial_join` | Unión de atributos por predicado espacial o cercanía |
| **QA & Topology** | `Topology Checker (Overlaps & Gaps)` | `lynceus.nodes.vector.topology_checker` | Detecta autosolapamientos, huecos y astillas (*slivers*) |
| **QA & Topology** | `Validate & Repair Geometry` | `lynceus.nodes.vector.validate_repair` | Verifica y repara geometrías inválidas (`make_valid`) |
| **Export** | `Export Agricultural Prescription` | `lynceus.nodes.vector.export_prescription` | Exporta mapas de prescripción por zonas |
| **Export** | `Export Vector` | `lynceus.nodes.vector.export_vector` | Exporta `.gpkg`, `.geojson` o `.dxf` |

</details>

<details>
<summary><h3>Geospatial/ML (5 nodos)</h3></summary>

| Subcategoría | Nombre del nodo (`NODE_NAME`) | ID del módulo (`NODE_ID`) | Notas |
|---|---|---|---|
| **Analysis** | `Apply Point Classifier` | `lynceus.nodes.ml.apply_point_classifier` | Etiqueta puntos de una clase LAS aprendida |
| **Analysis** | `Cluster Objects (DBSCAN)` | `lynceus.nodes.ml.cluster_objects` | Agrupamiento DBSCAN → polígonos + tabla de métricas |
| **Analysis** | `Detect Patterns` | `lynceus.nodes.ml.detect_patterns` | Clasifica nube de puntos y vectoriza objetos coincidentes |
| **Analysis** | `Train Pattern Model` | `lynceus.nodes.ml.train_pattern_model` | Aprendizaje *few-shot* desde polígonos positivos/negativos |
| **Analysis** | `Train Point Classifier` | `lynceus.nodes.ml.train_point_classifier` | Aprende una clase LAS a partir de una nube clasificada |

</details>

<details>
<summary><h3>Table (11 nodos)</h3></summary>

| Subcategoría | Nombre del nodo (`NODE_NAME`) | ID del módulo (`NODE_ID`) | Notas |
|---|---|---|---|
| **Input** | `Input GeoPackage` | `lynceus.nodes.table.input_gpkg` | Lee tabla de atributos o capa espacial desde `.gpkg` |
| **Input** | `Input Table` | `lynceus.nodes.table.input_table` | Carga `.csv`, `.tsv`, `.txt` o `.xlsx` |
| **Transform** | `Concatenate Tables` | `lynceus.nodes.table.concatenate_tables` | Anexa filas verticalmente con conectores dinámicos |
| **Transform** | `Deduplicate / Sort / Top-N` | `lynceus.nodes.table.deduplicate_sort` | Elimina duplicados, ordena y extrae los N primeros/últimos |
| **Transform** | `Field Calculator & Geometry Attributes` | `lynceus.nodes.table.field_calculator` | Calcula columnas, área, longitud y coordenadas |
| **Transform** | `Filter Table` | `lynceus.nodes.table.filter_table` | Filtra filas mediante expresiones sobre columnas |
| **Transform** | `Group By / Aggregate Table` | `lynceus.nodes.table.group_by` | Agrupa y resume columnas numéricas o de texto |
| **Transform** | `Join Tables` | `lynceus.nodes.table.join_tables` | Uniones de atributos left/inner/outer |
| **Transform** | `Schema Mapper` | `lynceus.nodes.table.schema_mapper` | Renombra, reordena, convierte tipos y elimina columnas |
| **Transform** | `Text & Regex Cleaner` | `lynceus.nodes.table.text_cleaner` | Limpia espacios, normaliza mayúsculas, reemplaza/extrae con regex |
| **Export** | `Export Table` | `lynceus.nodes.table.export_table` | Exporta `.csv` o `.xlsx` |

</details>

<details>
<summary><h3>Flow (4 nodos)</h3></summary>

| Subcategoría | Nombre del nodo (`NODE_NAME`) | ID del módulo (`NODE_ID`) | Notas |
|---|---|---|---|
| *(nivel superior)* | `Consolidate` | `lynceus.nodes.flow.consolidate` | Fusión polimórfica (`type_var="T"`) entre ejecuciones segmentadas |
| *(nivel superior)* | `Group` | `lynceus.nodes.flow.group` | Contenedor reutilizable de subgrafos anidados |
| **Export** | `Report Generator` | `lynceus.nodes.flow.report_generator` | Genera reportes estructurados de ejecución en HTML/Markdown/JSON |
| **QA** | `Schema & QA Validator Gate` | `lynceus.nodes.flow.qa_validator_gate` | Verifica columnas, CRS y umbrales antes de pasos aguas abajo |

</details>

---

## Extensiones y packs de idioma

LynceusScan admite tres tipos de extensiones empaquetadas como **`.lxpkg`** (archivos zip con un `manifest.json` v2), `.lxext`, carpetas de pack o archivos `.py` individuales:

1. **Packs de nodos (`kind: "node"`):** Añaden nodos de dominio, definiciones personalizadas de `PortType` (`PORT_TYPE_DEFS`) y archivos *sidecar* opcionales `.i18n.json`.
2. **Packs de idioma (`kind: "locale"`):** Habilitan idiomas adicionales en la interfaz (14 packs de idioma actualizados a `0.1.1` con 4,638 claves en el repositorio de extensiones: `ar`, `bn`, `de`, `es`, `fr`, `hi`, `id`, `it`, `ja`, `ko`, `pl`, `pt-BR`, `ru`, `zh`).
3. **Packs de tema (`kind: "theme"`):** Paletas de colores personalizadas (22 packs de tema incluidos junto a `default`: `catppuccin`, `catppuccin-latte`, `dark`, `dracula`, `ember`, `everforest`, `github-light`, `gruvbox`, `gruvbox-light`, `light`, `mono`, `nord`, `ocean`, `one-dark`, `phosphor`, `rose-pine`, `rose-pine-dawn`, `sepia`, `solarized-dark`, `solarized-light`, `tokyo-night`, `tokyo-night-light`).

### Cómo instalar y gestionar packs

- **Descargar packs:** Explora el cliente firmado del catálogo en línea de extensiones (con verificación de firma **Ed25519**), o abre **Tools → Preferences → General → Language** (*Herramientas → Preferencias → General → Idioma*) y haz clic en **"Download additional language packs here"** (o usa **Help → Get Extensions**), lo que abre https://github.com/Danico19827/LynceusScan-Extensions.
- **Instalar packs `.lxpkg` / `.py`:** Abre **File → Extensions...** (*Archivo → Extensiones...*), haz clic en **Import extension...** (o **Import pack folder...**), o arrastra y suelta archivos `.lxpkg` / `.py` directamente sobre el diálogo de Extensiones o sobre el lienzo.
- **Cambiar de idioma o tema:** Ve a **Tools → Preferences → General**, elige el **Language** y el **Theme** instalados y haz clic en **Ok** (se aplica de inmediato).
- **Crea tu propia extensión:** Consulta [EXTENSIONES.es.md](EXTENSIONES.es.md) ([en inglés](EXTENSIONS.md)) y usa `.venv\Scripts\python -m lynceus.tools.extension_tool` (`scaffold`, `validate`, `pack`).

---

## Referencia de CLI (Automatización headless)

La CLI ejecuta exactamente el mismo motor `PipelineController` sin Qt, el mismo cálculo de huellas, reutilización de caché y generación de proyectos `.qgz` para QGIS que la interfaz gráfica (`lynceus/cli.py`).

### Subcomandos

```powershell
# 1. Listar todos los nodos integrados y de extensión registrados (con sus estrategias)
.venv\Scripts\python -m lynceus.cli nodes list [--json]

# 2. Validar el grafo de un proyecto .lynx sin ejecutarlo (siempre imprime JSON)
.venv\Scripts\python -m lynceus.cli validate ruta\al\proyecto.lynx

# 3. Ejecutar un proyecto .lynx en modo headless
.venv\Scripts\python -m lynceus.cli run ruta\al\proyecto.lynx [opciones]
```

### Opciones de `run`

| Opción / Flag | Descripción |
|---|---|
| `project` | Ruta al archivo de proyecto `.lynx` (posicional, obligatorio). |
| `--source VALUE` | Sobrescribe una entrada basada en archivo (`PATH` cuando hay un único nodo de entrada con archivo, o repetible `iid=PATH` para grafos con múltiples entradas). |
| `--output DIR` | Carpeta raíz personalizada para las sesiones de salida (anula el valor predeterminado de la app / Preferencias). |
| `--workers N` | Entero positivo con el tamaño del pool de workers (por defecto: selección AIMD del motor). |
| `--memory-gb GB` | Número decimal positivo para el presupuesto de memoria en GiB (por defecto: selección del motor). |
| `--keep-intermediates` | Conserva los archivos intermedios por tile y la caché de tiles. |
| `--operator-name NAME` | Nombre del operador registrado en los *sidecars* de proveniencia (modifica las huellas de los nodos). |
| `--operator-org ORG` | Organización del operador registrada en los *sidecars* de proveniencia. |
| `--json` | Imprime un reporte de ejecución legible por máquina en JSON (`status`, `session_dir`, `qgis_project`, `tiles_processed`, `failed_tasks`, `products`, `warnings`, `errors`) por `stdout` (el progreso va por `stderr`). |
| `--quiet` | Suprime logs informativos, de progreso y de éxito; imprime solo advertencias y errores en `stderr`. |
| `--accept-terms` | Registra la aceptación de los Términos y Condiciones para ejecuciones *headless*/CI (alternativa: definir `LYNCEUS_ACCEPT_TERMS=1`). |

### Códigos de salida

| Código | Significado |
|---|---|
| `0` | Ejecutado sin errores (`failed_tasks == 0`). |
| `1` | Error de uso, de carga del proyecto o de validación del grafo. |
| `2` | Bloqueado antes de ejecutar (Términos/EULAs sin aceptar, extensión deshabilitada, estrategia sin seleccionar o archivo de entrada/fuente requerido faltante). |
| `3` | La ejecución falló (`failed_tasks > 0`), falló al iniciar o fue cancelada (`KeyboardInterrupt`). |

---

## Arquitectura y mapa del repositorio (Para agentes de IA y colaboradores)

LynceusScan separa estrictamente su **dominio y motor libres de Qt** de la **interfaz gráfica PySide6**:

```text
LynceusScan/
├── main.py                      # Punto de entrada GUI (QSS, gate de T&C, StartDialog, MainWindow)
├── requirements.txt             # Dependencias directas fijadas (Python 3.13, Win 10/11)
├── lynceus/
│   ├── __init__.py              # __version__ ("0.1.0b7")
│   ├── cli.py                   # CLI headless (run, validate, nodes list)
│   ├── mcp_server.py            # Servidor local MCP JSON-RPC y puente en vivo (list_nodes, get_node_schema, read_product, ...)
│   ├── links.py                 # Única fuente de verdad para URLs públicas
│   ├── project.py               # Serialización y validación JSON de proyectos .lynx
│   ├── templates.py             # Descubrimiento y metadatos de plantillas integradas y de usuario
│   ├── resources.py             # Resolución de rutas resource_path() frozen/source (nunca relativa al CWD)
│   ├── nodes/                   # Dominio de nodos sin Qt (descubiertos vía AST + pkgutil)
│   │   ├── ports.py             # PortType, PortSpec (parent/traits), PortDef (required/group/accepts/type_var/dynamic)
│   │   ├── lidar/               # Source, clean, terrain (+ estrategias classify_ground), analysis, output
│   │   ├── raster/              # input_raster y ops/ (+ estrategias terrain_derivatives, vegetation_index)
│   │   ├── imagery/             # Descarga STAC, input_imagery, cloud_mask, time_series
│   │   ├── vector/              # Input, source, geometry, transform, analysis, QA & topology, export
│   │   ├── ml/                  # Clasificadores de puntos, modelos few-shot de patrones, clustering DBSCAN
│   │   ├── table/               # Input, transform, export
│   │   └── flow/                # Consolidate, Group, Report Generator, Schema & QA Validator Gate
│   ├── processing/              # Motor de ejecución sin Qt
│   │   ├── controller.py        # PipelineController, planificación DAG, lotes de segmentación, preflight
│   │   ├── executor.py          # Pool de procesos, escalado adaptativo AIMD, presupuestos de memoria
│   │   ├── tiler.py             # Tiling espacial LiDAR, enrutamiento L3, reproyección auto-UTM
│   │   ├── provenance.py        # Huellas direccionadas por contenido y reutilización de caché
│   │   ├── qgis_project.py      # Generador portable .qgz + estilos .qml embebidos
│   │   └── products.py          # Catálogo OutputProduct compartido por UI, CLI y exportador QGIS
│   ├── plugins/                 # Registro AST de extensiones, importador .lxpkg, ConsentStore, locales, temas
│   ├── tools/                   # extension_tool.py (scaffold / validate / pack) y check_push_target.py
│   ├── ai/                      # Puente de Asistente IA, lector multimodal/visión de productos, proveedores
│   └── ui/                      # Lienzo PySide6, inspector, panel Outputs, preferencias, visores 2D/3D/tabla
├── packaging/                   # Spec de PyInstaller (LynceusScan.spec), script de Inno Setup (LynceusScan.iss)
├── templates/                   # 9 plantillas de proyecto .lynx localizadas incluidas
├── tools/perf/                  # Benchmark reproducible (public_benchmark.py)
├── licenses/                    # Texto LGPL-3.0-only + THIRD-PARTY.md
└── tests/                       # Suite de pruebas con unittest de la biblioteca estándar
```

### Comandos de verificación y benchmark

```powershell
# Chequeo estático de código muerto y noqa sin uso (configurado en ruff.toml)
.venv\Scripts\python -m ruff check lynceus main.py extensions tests

# Suite completa de pruebas unitarias y smoke tests
.venv\Scripts\python -m unittest discover -s tests -v

# Benchmark reproducible sintético o sobre USGS 3DEP (RAM, tiempo de ejecución, RMSE de DTM/CHM)
.venv\Scripts\python tools/perf/public_benchmark.py --synthetic --md-out bench.md --json-out bench.json
.venv\Scripts\python tools/perf/public_benchmark.py --input ruta\al\usgs_3dep_tile.laz --strategy csf --resolution 1.0 --md-out bench.md

# CLI para autoría de extensiones
.venv\Scripts\python -m lynceus.tools.extension_tool --help
```

---

## Licencia, contribuciones y privacidad

- **Licencia:** `GPL-3.0-or-later` ([LICENSE](LICENSE)). Las salidas generadas con LynceusScan te pertenecen y no quedan restringidas por la GPL al redistribuirse.
- **Atribución y términos comerciales:** Consulta [NOTICE](NOTICE) y [licenses/THIRD-PARTY.md](licenses/THIRD-PARTY.md) (incluido PySide6 bajo `LGPL-3.0-only`). Para consultas sobre licenciamiento comercial o doble licenciamiento, escribe a `lynceusscan@gmail.com`.
- **Contribuciones y citación:** Las contribuciones de terceros se rigen por [CLA.md](CLA.md). Si utilizas LynceusScan en investigación, por favor cítalo usando [CITATION.cff](CITATION.cff).
- **Privacidad ([PRIVACY.md](PRIVACY.md)):** El procesamiento corre **100% en local** con **cero telemetría, analítica o envío automático de fallos**. Solo se establecen conexiones de red cuando invocas explícitamente un nodo en línea (por ejemplo STAC `Fetch Satellite Imagery`, `Fetch OSM`, `Fetch OGC Features`, `Fetch OGC WCS` u Open-Meteo), abres enlaces externos de extensiones/documentación o configuras tu propia clave API en el Asistente IA opcional.
