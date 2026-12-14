# Guía de creación de extensiones de LynceusScan (Beta `0.1.0b7`)

> **English:** [EXTENSIONS.md](EXTENSIONS.md) · **Documentación principal (ES):** [README.es.md](README.es.md)  
> **Versión objetivo:** LynceusScan `0.1.0b7` (Beta 7)  
> **Repositorio de extensiones:** <https://github.com/Danico19827/LynceusScan-Extensions>

Esta guía es la especificación completa y autoritativa para crear, validar, empaquetar y distribuir extensiones de LynceusScan. Está redactada para ser clara e inequívoca tanto para **autores humanos** como para **agentes de IA de programación** que generen extensiones desde cero.

> [!NOTE]
> **Herencia `GPL-3.0-or-later`:** El núcleo de LynceusScan está licenciado bajo `GPL-3.0-or-later` y carga las extensiones dentro del mismo proceso. No existe DRM, archivos `.lic` ni servidor de licencias o permisos — únicamente una puerta opcional de consentimiento por pack o por nodo mediante `eula` (`NODE_EULA`) guardada localmente en `eulas.json`.

---

## 1. Visión general de la arquitectura y contrato de descubrimiento

LynceusScan admite tres **tipos (`kind`)** de extensión:

| Tipo (`kind`) | Propósito | Contenido (`payload`) |
| :--- | :--- | :--- |
| **`node`** | Nodos de procesamiento, nodos de entrada de archivos o tipos de puerto personalizados | Uno o más módulos `.py` (+ sidecars opcionales `<stem>.i18n.json`) |
| **`locale`** | Catálogo de traducción de la interfaz que habilita un idioma en Preferencias | `manifest.json` + `<lang>.json` |
| **`theme`** | Paleta de 12 roles de color `#rrggbb` que reestiliza toda la interfaz Qt | `manifest.json` + `theme.json` |

### 1.1 Dónde viven las extensiones (código fuente vs. instalador empaquetado)

`PluginManager` (`lynceus/plugins/registry.py`) resuelve `DEFAULT_EXTENSIONS_DIR` según cómo se lance la aplicación:

- **Ejecución desde código fuente (`python main.py`):** `<repo>/extensions/`
- **Instalador Windows empaquetado (`sys.frozen == True`):** `%APPDATA%\LynceusScan\extensions\` (mediante `data_root() / "extensions"` en `lynceus/plugins/store.py`; en Linux, `$XDG_DATA_HOME/LynceusScan/extensions` o `~/.local/share/LynceusScan/extensions`).

En la primera ejecución de una compilación empaquetada, `seed_bundled_extensions()` (`lynceus/plugins/importer.py`) copia los packs incluidos (como los temas integrados) desde el directorio de instalación de solo lectura hacia `%APPDATA%\LynceusScan\extensions\` sin sobrescribir nunca archivos existentes del usuario.

Dentro del directorio de extensiones, los artefactos instalados se organizan por tipo:

```text
extensions/
├── nodes/
│   └── <pack_id>/
│       ├── my_node.py
│       └── my_node.i18n.json        # traducciones opcionales por nodo
├── locales/
│   └── <lang_id>/
│       ├── manifest.json
│       └── <lang>.json
├── themes/
│   └── <theme_id>/
│       ├── manifest.json
│       └── theme.json
└── cache/                           # creado automáticamente para packs node .lxpkg
    └── <pack_id>/<version>/
```

### 1.2 Descubrimiento AST sin ejecución e importación perezosa

Cuando LynceusScan arranca (o actualiza la librería de nodos), `PluginManager.discover()` **nunca ejecuta** los archivos `.py` de las extensiones:

1. Los nodos integrados bajo `lynceus/nodes/` se escanean con `pkgutil.walk_packages`.
2. `extensions/` se escanea recursivamente mediante `_register_dir()`:
   - Un directorio que contiene `manifest.json` se trata como un **pack** y es dueño de su carpeta (sus archivos `.py` internos se registran únicamente a través de `payload.nodes`, no se escanean por separado).
   - Los directorios sin `manifest.json` se recorren recursivamente buscando archivos `.py` independientes (los archivos sin `NODE_ID` se omiten como módulos auxiliares) y archivos `.lxpkg` / `.lxext`.
   - Los directorios que empiezan por `.` y `cache/` se omiten durante el recorrido recursivo.
3. Los metadatos (`NODE_*`, `INPUTS`, `OUTPUTS`, `PORT_TYPE_DEFS`, `VARIANT_*`) y los campos de interfaz de `PROCESSING_SPECS` (`_ast_specs`) se extraen con el módulo `ast` de Python (`ast_meta()`).
4. **Ejecución perezosa:** Tu módulo `.py` se importa mediante `importlib.util.spec_from_file_location` únicamente cuando el usuario arrastra el nodo al lienzo, abre un proyecto `.lynx` que lo contiene o ejecuta un flujo.

> [!IMPORTANT]
> Como el descubrimiento usa `ast` sin ejecutar código, `NODE_*`, `INPUTS`, `OUTPUTS` y `PORT_TYPE_DEFS` **deben ser literales simples a nivel de módulo** (cadenas, tuplas, listas, diccionarios, `PortType.<MEMBER>` y llamadas a `PortDef(...)`). Nunca los construyas dinámicamente con funciones auxiliares, bucles, comprensiones, f-strings ni variables importadas.

### 1.3 Multiprocesamiento (`spawn`) y ejecución headless

- Toda función `tile_task` y `barrier_task` corre en **procesos worker `spawn`** (en Windows y en la CLI headless `python -m lynceus.cli`).
- El motor despacha las tareas de extensión mediante el envoltorio de nivel superior `run_file_node_task(module_id, fn_name, args, variant_key=None)` en `lynceus/plugins/registry.py`, que vuelve a importar el módulo de extensión por ruta dentro del proceso hijo.
- Por lo tanto:
  - **Nunca importes `PySide6` / Qt** dentro de un módulo de nodo.
  - Todas las funciones de tarea (`tile_task`, `barrier_task`, `consolidate_task`) deben ser **funciones de nivel superior** en el archivo del nodo.
  - Todos los valores de `ctx` y los diccionarios devueltos deben ser **serializables con `pickle` (picklables)**.

### 1.4 Formatos de archivo `.lxpkg`

`.lxpkg` (formato principal; `.lxext` se acepta como legado) es un archivo ZIP estándar con dos disposiciones admitidas:

1. **Archivo de pack (incluye `manifest.json` en la raíz del ZIP):**
   - Contiene `manifest.json` más todos los archivos del payload (`nodes/*.py`, `<lang>.json` o `theme.json`).
   - Al importar: los packs `theme` y `locale` se extraen directamente a `extensions/themes/<id>/` y `extensions/locales/<id>/`. Los packs `node` con `manifest.json` se copian como `.lxpkg` y se materializan en `extensions/cache/<id>/<version>/` durante el descubrimiento.
2. **Paquete de nodos independientes (sin `manifest.json`):**
   - Contiene uno o más archivos `.py` de nodo en la raíz del ZIP más sidecars opcionales `<node_stem>.i18n.json`.
   - Cada `.py` debe declarar `NODE_ID` (`<pack>.<name>`) y `NODE_AUTHOR`.
   - Al importar, los archivos se validan por AST y se extraen en `extensions/nodes/<NODE_FOLDER o prefijo de NODE_ID>/`.

Reglas de seguridad aplicadas por `_safe_zip_entries()` y `_materialize_zip()`: se rechazan las entradas ZIP con rutas absolutas, letras de unidad de Windows (`C:`), recorrido hacia arriba (`..`) o enlaces simbólicos.

---

## 2. Formato de paquete (`manifest.json`, esquema v2)

Todos los packs (`node`, `locale`, `theme`) comparten la misma envolvente v2 validada por `ExtensionManifest.from_dict()` (`lynceus/plugins/manifest.py`).

### 2.1 Referencia de campos

| Campo | Tipo | Obligatorio | Reglas y comportamiento |
| :--- | :--- | :--- | :--- |
| `schema_version` | `int` | **Sí** | Debe ser `2`. |
| `id` | `str` | **Sí** | Identificador del pack que cumpla `^[A-Za-z0-9_-]+$`. |
| `version` | `str` | **Sí** | Versión que cumpla `^\d+\.\d+(\.\d+)?$` (p. ej. `"0.1.0"`, `"1.0.0"`). |
| `author` | `str` | **Sí** | Cadena de atribución no vacía. |
| `payload` | `dict` | **Sí** | Objeto específico del tipo (`nodes`, `catalog` o `palette`). |
| `kind` | `str` | Recomendado | `"node"` (valor por defecto si se omite), `"locale"` o `"theme"`. |
| `display_name` | `str` | Opcional | Título legible del pack (por defecto toma el valor de `id`). |
| `description` | `str` | Opcional | Resumen breve del pack. |
| `min_app_version` | `str` | Opcional | Versión mínima de LynceusScan (p. ej. `"0.1.0b7"`). |
| `license` | `str` | Opcional | Identificador SPDX que cumpla `^[A-Za-z0-9][A-Za-z0-9.\-]*$`. Si se omite, toma `"GPL-3.0-or-later"`. |
| `eula` | `str` | Opcional | Texto de consentimiento mostrado una sola vez antes del primer uso. La aceptación se guarda por hash SHA-256 en `%APPDATA%\LynceusScan\eulas.json`; hasta aceptarse en **File → Extensions...** (o **Archivo → Extensiones...**), se bloquea agregar o ejecutar el pack. |
| `disclaimer` | `str` | Opcional | Aviso breve de atribución o advertencia grabado en los sidecars de procedencia de los productos (cada nodo puede sobrescribirlo con `NODE_DISCLAIMER`). |
| `contributors` | `list` | Opcional | Lista de cadenas o de objetos `{"name", "email", "role", "years"}` (también se acepta `"credits"` como alias). |
| `copyright` | `str` | Opcional | Aviso de copyright (p. ej. `"2026 Jane Doe"`). |
| `tags` | `list[str]` | Opcional | Lista de palabras clave no vacías. |
| `compatibility` | `list[str]` | Opcional | Cadenas no vacías de versiones de la app probadas con el pack. |
| `homepage` | `str` | Opcional | Debe comenzar por `http://` o `https://`. |
| `repository` | `str` | Opcional | Debe comenzar por `http://` o `https://`. |
| `issues` | `str` | Opcional | Debe comenzar por `http://` o `https://`. |
| `documentation` | `str` | Opcional | Debe comenzar por `http://` o `https://`. |
| `donate` | `str` | Opcional | Debe comenzar por `http://` o `https://`. |
| `changelog` | `str` | Opcional | URL o nombre de archivo del registro de cambios. |

### 2.2 Ejemplos completos listos para copiar

#### Pack de nodos (`kind: "node"`)

En `payload.nodes`, cada entrada requiere `"id"` y `"file"`. Cada `"id"` de nodo **debe** empezar por `"<pack_id>."` seguido de un identificador que cumpla `^[A-Za-z_][A-Za-z0-9_.-]*$`, y `"file"` debe permanecer dentro de la carpeta del pack.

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

#### Pack de idioma (`kind: "locale"`)

`payload.catalog` debe ser un nombre de archivo válido que cumpla `^[A-Za-z_][A-Za-z0-9_.-]*$` relativo a la carpeta del pack.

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

#### Pack de tema (`kind: "theme"`)

`payload.palette` debe ser un nombre de archivo válido que cumpla `^[A-Za-z_][A-Za-z0-9_.-]*$` relativo a la carpeta del pack.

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

## 3. Cómo escribir una extensión de nodo

### 3.1 Constantes de metadatos a nivel de módulo

Colócalas en el nivel superior de tu archivo `.py` usando literales AST simples:

| Constante | Tipo | Obligatoria | Notas |
| :--- | :--- | :--- | :--- |
| `NODE_ID` | `str` | **Sí** | ID único global `"<pack>.<node>"` (p. ej. `"forestry.treetops"`). Nunca lo renombres tras publicar: los proyectos `.lynx` guardan `NODE_ID`. |
| `NODE_NAME` | `str` | **Sí** | Nombre visible en la librería de nodos y en el lienzo. |
| `NODE_CATEGORY` | `str` | **Sí** | Ruta de categoría en la librería. Admite anidamiento separado por `"/"` o tuplas (p. ej. `"Geospatial/Forestry"`, `"Image"`). Las raíces integradas son `"Flow"`, `"Table"`, `"Geospatial"`; las raíces personalizadas se ordenan alfabéticamente después. |
| `NODE_SUBCATEGORY` | `str` | Opcional | Subcarpeta(s) anidadas bajo `NODE_CATEGORY` (p. ej. `"Analysis"`, `"Input"`, `"Transform"`). |
| `NODE_AUTHOR` | `str` | **Sí** (standalone) | Obligatoria al importar archivos `.py` sueltos o paquetes sin manifiesto (y comprobada por `extension_tool validate`). Evita textos genéricos como `"test"` o `"Your Name"`. |
| `NODE_FOLDER` | `str` | Opcional | Subcarpeta bajo `extensions/nodes/` para importaciones independientes. **Debe coincidir con el prefijo de `NODE_ID` antes del primer `.`**. |
| `NODE_DESCRIPTION` | `str` | Opcional | Guía con texto enriquecido mostrada en el Inspector (admite `<b>`, `<code>`, `<i>`, `<br>`). |
| `INPUTS` | `tuple` | Recomendada | Tupla de declaraciones de puertos de entrada (`()` para nodos que solo son fuente). |
| `OUTPUTS` | `tuple` | **Sí** | Tupla de declaraciones de puertos de salida (`()` para nodos sumidero; `extension_tool validate` exige que `OUTPUTS` esté declarado). |
| `PROCESSING_SPECS` | `dict` | **Sí** | Contrato de ejecución, archivos, memoria, estilo y esquema de parámetros. |
| `NODE_LICENSE` | `str` | Opcional | Identificador de licencia SPDX (por defecto `"GPL-3.0-or-later"`). |
| `NODE_EULA` | `str` | Opcional | Texto de consentimiento por nodo mostrado una sola vez antes del primer uso (equivalente en `.py` independiente al `eula` del manifiesto). |
| `NODE_DISCLAIMER` | `str` | Opcional | Aviso grabado en los sidecars de procedencia de salida (sobrescribe el `disclaimer` del manifiesto). |
| `NODE_COPYRIGHT` | `str` | Opcional | Cadena de aviso de copyright. |
| `NODE_CONTRIBUTORS` | `list` | Opcional | Lista de nombres de colaboradores o diccionarios `{"name", "email", "role", "years"}`. |
| `NODE_TAGS` | `list[str]` | Opcional | Etiquetas de búsqueda. |
| `NODE_HOMEPAGE` / `NODE_REPOSITORY` / `NODE_ISSUES` / `NODE_DOCUMENTATION` / `NODE_DONATE` / `NODE_CHANGELOG` | `str` | Opcional | Enlaces de atribución y soporte (URLs `http(s)://`; `NODE_CHANGELOG` puede ser un nombre de archivo). |
| `NODE_TRANSLATIONS` | `dict` | Opcional | Traducciones de respaldo en línea `{lang: {src: dst}}` (ver §3.5). |

> [!TIP]
> **`SUBGROUP_ORDER` canónico:** Al elegir `NODE_SUBCATEGORY`, los nombres estándar (`"Source"`, `"Input"`, `"Cleaning"`, `"Preprocess"`, `"Transform"`, `"QA & Topology"`, `"Geometry"`, `"QA"`, `"Terrain"`, `"Indices"`, `"Operations"`, `"Analysis"`, `"Concatenate"`, `"Export"`, `"LiDAR"`, `"Imagery"`, `"Raster"`, `"Vector"`, `"Forestry"`, `"Weather"`) aparecen en orden canónico de flujo de trabajo; cualquier otro nombre de subcategoría también funciona y se ordena alfabéticamente después.

### 3.2 Sistema de puertos (`PortType`, `PortDef`, `PORT_TYPE_DEFS`)

#### Jerarquía integrada de `PortType` (`lynceus/nodes/ports.py`)

La Beta 7 utiliza un sistema jerárquico unificado de 6 tipos de puerto (enum `PortType`):

| Miembro del Enum | ID string canónico | Color | Padre (`parent`) | Rasgos (`traits`) | Visor (`viewer_kind`) | Significado |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `PortType.DATA` | `"data"` | `#8a93a6` | `None` | `()` | `None` | Supertipo agnóstico de dominio |
| `PortType.POINT_CLOUD` | `"point_cloud"` | `#e8a33d` | `"data"` | `()` | `None` | Nube de puntos 3D (LAS/LAZ) |
| `PortType.RASTER` | `"raster"` | `#4caf6d` | `"data"` | `()` | `"raster"` | Grilla georreferenciada mono o multibanda |
| `PortType.IMAGERY` | `"imagery"` | `#3cb4c8` | `"raster"` | `()` | `"raster"` | Ráster óptico/satelital multibanda + `.bands.json` |
| `PortType.VECTOR` | `"vector"` | `#4a90d9` | `"data"` | `("table",)` | `None` | Geometría vectorial + capa de atributos |
| `PortType.TABLE` | `"table"` | `#b98c6b` | `"data"` | `()` | `None` | Conjunto tabular (CSV / tabla GeoPackage) |

#### Matriz de compatibilidad

`can_connect(output_port, input_port)` calcula la alcanzabilidad a través de `parent`, `traits` y `compatible`:

| Salida \ Entrada | `data` | `point_cloud` | `raster` | `imagery` | `vector` | `table` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`POINT_CLOUD`** | Sí | Sí | — | — | — | — |
| **`RASTER`** | Sí | — | Sí | — | — | — |
| **`IMAGERY`** | Sí | — | Sí | Sí | — | — |
| **`VECTOR`** | Sí | — | — | — | Sí | Sí |
| **`TABLE`** | Sí | — | — | — | — | Sí |
| **`DATA`** | Sí | — | — | — | — | — |

(Además de `ANY_PORT_ID = "__any__"`, usado internamente para fronteras de grupos).

#### Declaraciones `PortDef` en `INPUTS` / `OUTPUTS`

Las entradas en `INPUTS` y `OUTPUTS` son normalizadas por `port_metadata()` y pueden adoptar cualquiera de estas formas literales AST:

- `PortType.RASTER` — puerto obligatorio sin etiqueta personalizada
- `"my.custom_port"` — cadena de puerto personalizado obligatorio
- `(PortType.RASTER, "CHM")` — puerto obligatorio con etiqueta traducida explícita `"CHM"`
- `PortDef(port_type, name=None, required=True, group=None, accepts=None, type_var=None, dynamic=False)`:

| Parámetro | Tipo | Valor por defecto | Comportamiento |
| :--- | :--- | :--- | :--- |
| `port_type` | `PortType \| str` | *(obligatorio)* | Tipo principal del conector, color e identidad visual. |
| `name` | `str \| None` | `None` | Etiqueta personalizada mostrada junto al conector (traducida vía `t()`). |
| `required` | `bool` | `True` | `False` dibuja un conector hueco (`Optional`) y nunca bloquea las ejecuciones si queda desconectado. |
| `group` | `str \| None` | `None` | Grupo de exclusión mutua en entradas: solo un puerto de entrada que comparta la misma cadena `group` puede tener un cable conectado a la vez. |
| `accepts` | `tuple[PortType \| str, ...] \| None` | `None` | Conector de unión polimórfica: restringe o amplía los tipos aguas arriba aceptados más allá de `port_type` (se dibuja como un conector en rombo si hay >1 tipo). Ejemplo: `PortDef(PortType.DATA, name="AOI / Source", required=False, accepts=(PortType.VECTOR, PortType.RASTER, PortType.POINT_CLOUD))`. |
| `type_var` | `str \| None` | `None` | Enlace de tipo genérico (p. ej. `"T"`): vincula puertos de entrada y salida con el mismo `type_var` para que las salidas se especialicen automáticamente al subtipo conectado aguas arriba mediante `lowest_common_supertype`. |
| `dynamic` | `bool` | `False` | Permite que una ranura de entrada opcional final se clone automáticamente conforme se conectan más cables (con tope `MAX_DYNAMIC_PORTS = 8`). |

#### Tipos de puerto personalizados con `PORT_TYPE_DEFS`

Declara tipos de puerto personalizados a nivel de módulo en `PORT_TYPE_DEFS` (una `list` o `tuple` de `dict` literales). `ast_meta()` los lee durante el descubrimiento sin importar tu módulo.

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

Claves exactas reconocidas por `ast_meta()` y `_seed_ports_from_meta()` (`lynceus/plugins/registry.py`):

| Clave | Tipo | Obligatoria | Descripción |
| :--- | :--- | :--- | :--- |
| `"id"` | `str` | **Sí** | Identificador único en cadena (prefija con el ID de tu pack, p. ej. `"demo.image"`). |
| `"display_name"` | `str` | **Sí** | Etiqueta legible del tipo. |
| `"color"` | `str` | **Sí** | Color hexadecimal `"#rrggbb"` (7 caracteres). |
| `"compatible"` | `tuple[str, ...]` o `list[str]` | **Sí\*** | IDs de puertos de entrada a los que pueden conectarse las salidas de este tipo (inclúyete a ti mismo, p. ej. `("acme.image",)`). |
| `"parent"` | `str` | Opcional\* | ID de puerto supertipo para herencia (p. ej. `"raster"`). |
| `"traits"` | `tuple[str, ...]` o `list[str]` | Opcional\* | IDs de puerto de capacidad adicional (p. ej. `("table",)`). |
| `"viewer_kind"` | `str` | Opcional | Visor de vista previa integrado a usar: `"raster"`, `"image"`, `"vector"`, `"table_csv"`, `"point_cloud"`, `"mesh_3d"` o `"json"`. |

*\*Nota:* `ast_meta()` acepta cualquier entrada que tenga al menos una de `"compatible"`, `"parent"` o `"traits"`, **pero `extension_tool validate` exige explícitamente `"compatible"`** en cada diccionario de `PORT_TYPE_DEFS`. Incluye siempre `"compatible"` (p. ej. `("my.type",)`). Además, declara cada ID de puerto personalizado **una sola vez** dentro de tu pack (en su módulo productor principal) para evitar advertencias de puerto duplicado o errores de definición conflictiva.

### 3.3 Tareas de procesamiento (`tile_task` vs. `barrier_task`) y aislamiento de sesión

Un nodo puede implementar:
- **Solo `tile_task`**: transforma una nube de puntos por tile (p. ej. nodos de limpieza/filtrado) o genera archivos por tile.
- **Solo `barrier_task`**: opera una sola vez sobre entradas completas (p. ej. procesamiento ráster/vectorial/tabular, nodos de entrada de archivo o consultas a APIs).
- **Tanto `tile_task` como `barrier_task`**: procesa tiles en paralelo (`tile_task`) y luego fusiona o resume todos los resultados parciales cuando todas las tiles han terminado (`barrier_task`).

#### Firmas exactas de función

```python
def tile_my_node(tile: dict, ctx: dict) -> dict:
    ...

def barrier_my_node(ctx: dict) -> dict:
    ...
```

> [!CAUTION]
> `barrier_task` recibe **un único argumento `(ctx: dict)`** — nunca `(upstream_results, ctx)`. Los archivos provenientes de nodos anteriores se resuelven mediante claves de ruta en `ctx` (`ctx["<port>_path"]`, `ctx["in0_path"]`, etc.).

#### Claves del diccionario `tile` (pasado a `tile_task`)

| Clave | Tipo | Significado |
| :--- | :--- | :--- |
| `"tile_id"` | `str` | Identificador único de la tile (p. ej. `"0_0"`). |
| `"file"` | `str` | Ruta absoluta al archivo LAS/LAZ crudo generado por el tiler. |
| `"point_count"` | `int` | Total de puntos en el archivo de la tile (incluyendo buffer). |
| `"x_min"`, `"y_min"`, `"x_max"`, `"y_max"` | `float` | Límites completos de la tile (incluyendo buffer). |
| `"core_x_min"`, `"core_y_min"`, `"core_x_max"`, `"core_y_max"` | `float` | Límites del núcleo (sin solape) de la tile. Usa `lynceus.processing.raster.core_mask(x, y, tile)` para excluir duplicados del buffer. |
| `"buffer_m"` | `float` | Ancho del buffer de tile en metros. |
| `"grid_ox"`, `"grid_oy"` | `float` | Coordenadas globales de anclaje de la grilla de tiling para alinear rásteres. |
| `"col"`, `"row"`, `"sub_level"`, `"sub_row"`, `"sub_col"`, `"span"` | `int` | Índices de la grilla de tiles. |

#### Claves del diccionario `ctx` (pasado a `tile_task` y `barrier_task`)

| Clave | Tipo | Significado |
| :--- | :--- | :--- |
| `"session_dir"` | `str` | Directorio `artifacts/` de la corrida. **Escribe todas las salidas dentro de este directorio.** |
| `"crs"` | `str` | Cadena CRS de la sesión (puede ser `"Unknown"` — normalízala con `clean_crs(ctx.get("crs"))` de `lynceus.nodes._point_source`). |
| `"node_iid"` | `str` | ID de instancia en el lienzo de este nodo. |
| `"module_id"` | `str` | El `NODE_ID` de este nodo. |
| `"tile_scope"` | `str` | Ámbito de aislamiento de rama (`""` cuando no hay bifurcaciones paralelas, o el scope de instancia cuando existen ramas paralelas del mismo módulo). |
| `"intermediate_ext"` | `str` | Extensión intermedia para nubes de puntos (`"laz"` o `"las"`). |
| `"point_source_dir"` | `str` | (Opcional) `point_cloud_dir` del proveedor inmediatamente anterior. Es preferible usar `point_src(tile, ctx)` para resolver el LAZ/LAS de la tile a leer. |
| `"file_path"` | `str` | Ruta de archivo elegida (presente en nodos de entrada que declaren `"input_file_key": "file_path"`). |
| `"<port_id>_path"` | `str` | Ruta del producto aguas arriba indexada por ID de puerto (p. ej. `ctx["raster_path"]`, `ctx["vector_path"]`, `ctx["table_path"]`, `ctx["demo.image_path"]`). |
| `"in<pos>_path"` / `"in<pos>_type"` | `str` | Ruta posicional de entrada y tipo de puerto concreto recibido (`"in0_path"`, `"in0_type"`, `"in1_path"`, ...). Esencial para nodos multi-entrada o polimórficos. |
| `"<config_key>"` | `Any` | Valor resuelto del parámetro (`default` de `config_schema` sobrescrito por el Inspector). |
| `"<flag>"` | `Any` | Banderas de contrato resueltas aguas arriba (`"classified"`, etc.). |
| `"_raster_grid_memory_budget_bytes"` | `int` | Presupuesto de RAM por worker para operaciones ráster grandes por ventanas. |
| `"provenance"` | `dict` | Plantilla de procedencia de la ejecución para `lynceus.processing.provenance.build_provenance(ctx, filename)`. |
| `"acceleration"` | `dict` | `{"device": ..., "backend": ..., "available": ...}`. |
| `"meta"` | `dict` | Diccionario de metadatos de origen del tiler. |

#### Convenciones del diccionario de retorno

- **Desde `tile_task`:**
  ```python
  return {
      "tile_id": tile["tile_id"],
      "node": NODE_ID,
      "output": str(out_path),
      # Opcionales:
      # "warnings": ["Non-fatal per-tile warning"],
      # "skipped": True,
  }
  ```
- **Desde `barrier_task`:**
  ```python
  return {
      "file": str(out_path),            # Producto principal mostrado en la galería Outputs
      "kind": "Summary",                # Etiqueta breve del producto en inglés
      "node": NODE_ID,
      # Extras opcionales:
      # "file_2": str(extra_path),      # Cualquier ruta string con extensión visualizable (.tif, .gpkg, .csv, .png, .json, ...) se expone automáticamente
      # "display_name": "My Product",   # Etiqueta personalizada en la galería
      # "warnings": ["Notice text"],    # Mostrado en los logs/advertencias de la UI
      # "count": len(rows),             # Metadatos (no se trata como ruta de archivo)
  }
  ```

#### Reglas críticas de aislamiento de sesión (`clean_out_path`, `scoped_file`, `node_iid`)

Varias instancias del mismo nodo en el lienzo pueden ejecutarse en ramas paralelas (`_branch_scope_map`). Usa siempre el helper de ruta correcto para tu patrón de nodo:

1. **`tile_task` que escribe tiles `POINT_CLOUD` transformadas:**
   - Declara `"point_cloud_dir": "<folder>"` y `"output_globs": ("<folder>/**/*.laz",)` (o `"<folder>/**/*"`).
   - Lee la entrada con `point_src(tile, ctx)` y calcula la salida con **`clean_out_path(tile, ctx, "<folder>")`** (`lynceus.nodes._point_source`), que gestiona tanto el aislamiento por `tile_scope` como `ctx["intermediate_ext"]`.
2. **`tile_task` que escribe rásteres por tile o archivos parciales `.npz`:**
   - Escribe bajo `scoped_dir(ctx, "<subdir>")` o `tile_raster_path(tile, ctx, "<subdir>")` de `lynceus.nodes._paths`.
3. **`barrier_task` de procesamiento (tiene entradas aguas arriba, declara `output_files`):**
   - Escribe cada archivo final usando **`scoped_file(ctx, "<filename>")`** (`lynceus.nodes._paths`), p. ej.:
     ```python
     from lynceus.nodes._paths import scoped_file
     out_path = Path(scoped_file(ctx, "summary.csv"))
     ```
   - Declara `"output_files": {"<out_port>": "summary.csv"}` y `"output_globs": ("summary.csv", "*/summary.csv")` (o `("summary.*", "*/summary.*")`) para que tanto ejecuciones sin ramas como ejecuciones con ámbito por rama encuentren la caché de reúso.
4. **`barrier_task` de entrada de archivo (declara `input_file_key` + `session_file`, SIN `output_files`):**
   - **¡NUNCA llames a `scoped_file()`!** `extension_tool validate` falla explícitamente con un **error** si un nodo declara `session_file` sin `output_files` y llama a `scoped_file()`, porque el motor resuelve `session_file` bajo `session_dir/<fs_safe_scope(src_iid)>/<session_file>`, mientras que `scoped_file()` escribe en la raíz de la sesión cuando no hay bifurcación.
   - Delega en `barrier_input_file(ctx, target)` (`lynceus.nodes._product_input`), o escribe directamente en:
     ```python
     from lynceus.nodes._paths import node_dir_name
     out_path = Path(ctx["session_dir"]) / node_dir_name(ctx) / "image.png"
     out_path.parent.mkdir(parents=True, exist_ok=True)
     ```

### 3.4 Referencia completa de `PROCESSING_SPECS`

A continuación se listan únicamente las claves leídas realmente por `lynceus/processing/steps.py`, `lynceus/plugins/registry.py` y `lynceus/ui/inspector.py`:

#### Ejecución, puertos, archivos y reúso

| Clave | Tipo | Descripción |
| :--- | :--- | :--- |
| `"tile_task"` | `str` | Nombre de la función de nivel superior `(tile, ctx) -> dict`. |
| `"barrier_task"` | `str` | Nombre de la función de nivel superior `(ctx) -> dict`. |
| `"visual_task"` | `str` | Nombre opcional de función de tarea visual. |
| `"consolidator"` | `bool` | Establece `True` solo para nodos diferidos de consolidación en sesión final. |
| `"consolidate_task"` | `str` | Nombre de la función de consolidación `(ctx) -> dict`. |
| `"triggers_tiling"` | `bool` | Establece `True` para fuentes de tiling LAS/LAZ crudas. |
| `"input_ports"` / `"input_port"` | `tuple[str, ...]` / `str` | Cadena(s) de ID de puertos de entrada declarados. |
| `"output_ports"` / `"output_port"` | `tuple[str, ...]` / `str` | Cadena(s) de ID de puertos de salida declarados. |
| `"output_files"` | `dict[str, str]` | Mapa `{out_port_id: basename}` (o respaldo `"*"`) para salidas escritas con `scoped_file(ctx, basename)`. |
| `"session_file"` | `str` | Nombre base canónico escrito bajo `session_dir/<node_dir_name(ctx)>/<session_file>` por barriers de entrada de archivo. |
| `"output_globs"` | `tuple[str, ...]` | Patrones glob relativos a `session_dir` para verificar salidas escritas y copiar artefactos al reutilizar caché. Evita declarar globs que nunca coincidan con ningún archivo escrito (genera advertencias de telemetría). |
| `"input_globs"` | `tuple[str, ...]` | Patrones glob opcionales para estimación de admisión de RAM en barriers de fragmentos por tile. |
| `"point_cloud_dir"` | `str` | Subcarpeta bajo `session_dir` para salidas transformadas de tiles `POINT_CLOUD`. |
| `"point_cloud_export"` | `bool` | Inyecta `_point_cloud_sources` en el `ctx` del barrier para exportación multi-tile de nubes de puntos. |

#### Convención de interfaz para nodos de entrada de archivo

| Clave | Tipo | Descripción |
| :--- | :--- | :--- |
| `"input_file_key"` | `str` | Pon `"file_path"` para mostrar un botón **Browse…** y una etiqueta de archivo en el nodo del lienzo (leído por AST). |
| `"file_filters"` | `str` | Cadena de filtro del diálogo de archivo de Qt (p. ej. `"CSV tables (*.csv *.tsv)"`). |
| `"kind_group"` | `str` | Usado por `barrier_input_file`: `"raster"`, `"multispectral"`, `"table_gpkg"`, `"table"`, o `"none"`/`"custom"`. |
| `"kind_label"` | `str` | Etiqueta de tipo mostrada (p. ej. `"Image"`). |

#### Banderas de contrato y planificación de memoria

| Clave | Tipo | Descripción |
| :--- | :--- | :--- |
| `"provides"` | `dict[str, Any]` | Banderas de contrato suministradas a nodos aguas abajo (p. ej. `{"classified": True}`). |
| `"requires"` | `dict[str, Any]` | Banderas consultivas esperadas desde aguas arriba (registra una advertencia y degrada con elegancia si no se cumplen; nunca bloquea). |
| `"passes_flags"` | `tuple[str, ...]` | Banderas aguas arriba propagadas a través de este nodo (p. ej. `("classified",)`). |
| `"memory_factor"` | `float` | Multiplicador de RAM en barrier sobre los bytes de entrada en disco (`0.0` = valor por defecto del motor). |
| `"tile_weight_factor"` | `float` | Multiplicador de RAM por punto para `tile_task` (`0.0` = `1.0` por defecto). |
| `"grid_bytes_per_cell"` | `float` | Bytes de RAM de grilla por celda para tareas de tile que escalan por área. |
| `"grid_resolution_keys"` | `tuple[str, ...]` | Claves de configuración consultadas para la resolución de grilla (por defecto `("resolution", "cell_size")`). |
| `"merge_copies"` | `float` | Copias de celdas en modo directo para barriers de fusión. |
| `"merge_cell_bytes"` | `int` | Bytes por celda para el modelo de fusión (`0` = `4`, float32). |

#### Estilos para QGIS (`"qml"`)

Asocia nombre base del archivo de salida -> especificación de estilo (`lynceus/processing/qml_style.py`):
- **Rampa ráster integrada:** `{"dtm_mosaic.tif": "dtm"}` o `{"out.tif": {"ramp": "chm", "reversed": False}}`
- **Paradas ráster personalizadas:** `{"out.tif": {"name": "My Ramp", "stops": [...], "discrete": False, "min": 0.0, "max": 10.0}}`
- **Clases vectoriales graduadas:** `{"treetops.gpkg": {"field": "height_m", "name": "Tree Height", "classes": [(0.0, 5.0, "#ffffb2", "0 - 5 m"), ...]}}`
- **Autoestilado:** `{"out.tif": {"self_styled": True}}` (el nodo genera su propio sidecar `.qml`).

#### Esquema de parámetros (`"config_schema"`)

Cada clave dentro de `"config_schema"` se convierte en un widget en el **Inspector** (`lynceus/ui/inspector.py`):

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

Claves admitidas en `config_schema`:
- `"type"`: `"str"`, `"int"`, `"float"`, `"bool"` (nota: `"list"` también se usa en esquemas y se renderiza como caja de texto salvo que se indique `"options"`).
- `"default"`: valor por defecto coherente con `"type"`.
- `"label"`: etiqueta legible (si falta, usa `key.replace("_", " ")`).
- `"description"`: tooltip y texto de ayuda de respaldo.
- `"impact"`: texto guía mostrado debajo del widget.
- `"group"`: encabezado visual / colapsable de grupo en el Inspector.
- `"advanced"`: `bool` — ubica el campo bajo **Advanced options**.
- `"minimum"` / `"min"`, `"maximum"` / `"max"`, `"step"`: límites numéricos e incremento del spinbox (`float` muestra 3 decimales).
- `"options"` (o `"enum"`): lista de valores o tuplas de 2 elementos `(label, data)` (renderiza un `QComboBox`).
- `"option_hints"`: `dict[str, str]` que asocia el valor `data` de cada opción con un texto guía dinámico bajo el desplegable.
- `"visible_when"`: `dict[str, Any]` que evalúa el valor de otro parámetro (escalar, `bool` o `list`/`tuple`/`set` de valores permitidos) para mostrar u ocultar el campo dinámicamente.

### 3.5 Internacionalización (sidecars `.i18n.json`)

Para cada archivo de nodo `<stem>.py`, puedes colocar un archivo `<stem>.i18n.json` justo al lado (o declarar `NODE_TRANSLATIONS` en línea dentro del módulo `.py`; el sidecar tiene prioridad sobre `NODE_TRANSLATIONS`):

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

- Las claves son las **cadenas originales exactas en inglés** de `NODE_NAME`, `NODE_CATEGORY`, `NODE_SUBCATEGORY`, `NODE_DESCRIPTION`, `PortDef(..., name=...)` y `config_schema` (`label`, `description`, `impact`, `group`, etiquetas de `options`, `option_hints`).
- **Importante (`lynceus/plugins/locale.py`):** Los sidecars de nodo únicamente complementan idiomas ya habilitados por un **pack de idioma (`kind: "locale"`)** instalado. Un sidecar de nodo por sí solo nunca agrega un idioma nuevo al selector de Preferencias.

### 3.6 Ejemplo completo funcional de extremo a extremo (`acme_tools`)

A continuación se muestra un pack `node` completo, mínimo e idiomático (`acme_tools`) que pasa `extension_tool validate` con **cero errores y cero advertencias**.

Estructura de carpetas:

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

## 4. Creación de packs de idioma (`locale`) y temas (`theme`)

### 4.1 Packs de idioma (`kind: "locale"`)

Un pack de idioma consta de `manifest.json` (`"kind": "locale"`, `"payload": {"catalog": "<lang>.json"}`) y `<lang>.json`:

```json
{
  "es": {
    "File": "Archivo",
    "Run Pipeline": "Ejecutar flujo",
    "- {n} node(s) added": "- {n} nodo(s) añadido(s)"
  }
}
```

Reglas (`lynceus/plugins/locale.py` y `lynceus/tools/extension_tool.py`):
- La clave de nivel superior es el código de idioma (convertido a minúsculas internamente para búsqueda, p. ej. `"es"`, `"pt-br"`, `"ja"`).
- Las claves internas son las **cadenas originales exactas en inglés**; los valores son las traducciones.
- **Paridad de marcadores (`placeholders`):** Todo token de formato `{...}` presente en la clave en inglés (p. ej. `{n}`, `{name}`) debe aparecer con el mismo conteo de `{` / `}` en la traducción. `extension_tool validate` emite advertencias ante valores vacíos o desajustes de marcadores.
- **Claves faltantes:** Caen silenciosamente a la cadena original en inglés.
- **Soporte RTL:** `RTL_LANGS = ("ar",)` invierte automáticamente la disposición de Qt cuando `"ar"` está activo.
- Catálogo base de referencia: consulta `extensions/locales/es/es.json` en el repositorio para ver el inventario completo de cadenas de la interfaz y el núcleo.

### 4.2 Packs de tema (`kind: "theme"`)

Un pack de tema consta de `manifest.json` (`"kind": "theme"`, `"payload": {"palette": "theme.json"}`) y `theme.json` con cualquier subconjunto de los **12 roles fijos** (`THEME_ROLES` en `lynceus/plugins/theme.py`):

| Rol | Hex por defecto | Propósito en QSS / QPalette / Lienzo (`lynceus/ui/theming.py`) |
| :--- | :--- | :--- |
| `background` | `#0b0f1a` | Fondo profundo de aplicación y ventana |
| `surface` | `#1c2333` | Paneles, vistas de árbol, menús y relleno de nodos |
| `border` | `#2f3a4f` | Bordes de paneles, estado hover y borde de nodos |
| `border_strong` | `#3a465c` | Hover de botones y selección en árboles |
| `text` | `#e6e9f0` | Texto principal (encabezados, títulos de nodos, recolor del logo) |
| `text_body` | `#aeb7c6` | Texto de cuerpo (etiquetas de puertos/nodos) |
| `muted` | `#8a93a6` | Texto secundario, pistas y subtítulos de categorías |
| `accent` | `#7d9fd4` | Selección, anillos de foco y barra de progreso |
| `danger` | `#e08a8a` | Hover de cierre y estados de error |
| `amber` | `#c9a86a` | Resaltado de parámetros modificados y advertencias |
| `canvas_bg` | `#0b0f1a` | Fondo del lienzo del editor de nodos |
| `wire` | `#8a93a6` | Cables de conexión entre puertos |

Ejemplo `extensions/themes/nord/theme.json`:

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

- Todos los valores deben cumplir `^#[0-9a-fA-F]{6}$`.
- Los roles ausentes heredan la paleta oscura por defecto (las paletas parciales son válidas, aunque `extension_tool validate` advierte si se proveen menos de 12 roles). Los roles desconocidos o cadenas hexadecimales inválidas se ignoran con una advertencia.

---

## 5. Flujo de trabajo con la CLI (`lynceus.tools.extension_tool`)

Ejecútalo desde la raíz del repositorio usando el entorno virtual del proyecto:

### 5.1 `scaffold` — Crear un esqueleto de pack

```powershell
# Pack de nodos
.venv\Scripts\python -m lynceus.tools.extension_tool scaffold my_pack --kind node --author "Jane Doe"

# Pack de idioma
.venv\Scripts\python -m lynceus.tools.extension_tool scaffold pt-PT --kind locale --lang pt-PT --author "Jane Doe"

# Pack de tema
.venv\Scripts\python -m lynceus.tools.extension_tool scaffold my_theme --kind theme --author "Jane Doe"
```

Flags verificados para `scaffold`:
- `path`: carpeta de destino
- `--author` (**obligatorio**): atribución de autoría del pack
- `--kind {node,locale,theme}` (por defecto: `node`)
- `--name`: ID del pack (por defecto toma el nombre de la carpeta destino)
- `--lang` (por defecto: `es`): código de idioma del catálogo (`--kind locale`)
- `--homepage`, `--repository`, `--issues`, `--documentation`, `--donate`, `--tags` (separados por comas), `--contributors` (separados por comas) — *nota: para `--kind locale`, solo `--repository` es aceptado entre estos flags opcionales de metadatos*
- `--force`: sobrescribe un `manifest.json` existente (conserva los archivos existentes de nodo, catálogo o paleta)

### 5.2 `validate` — Comprobación estática (sin ejecución de código)

```powershell
.venv\Scripts\python -m lynceus.tools.extension_tool validate my_pack
.venv\Scripts\python -m lynceus.tools.extension_tool validate my_pack\nodes\my_node.py
.venv\Scripts\python -m lynceus.tools.extension_tool validate my_pack.lxpkg
.venv\Scripts\python -m lynceus.tools.extension_tool validate my_pack\theme.json
```

Acepta: un archivo `.py` de nodo, una carpeta de nodos, una carpeta de pack o `manifest.json`, un archivo `.lxpkg`/`.lxext`, o un archivo `.json` de payload (`theme.json` / `<lang>.json`). Los errores terminan con código de salida distinto de cero; las advertencias muestran recomendaciones.

### 5.3 `pack` — Empaquetar en `.lxpkg`

```powershell
# Modo pack (carpeta con manifest.json, o manifest.json directamente)
.venv\Scripts\python -m lynceus.tools.extension_tool pack my_pack -o my_pack.lxpkg

# Modo paquete de nodo independiente (uno o más .py, o carpeta sin manifest.json; incluye automáticamente <stem>.i18n.json)
.venv\Scripts\python -m lynceus.tools.extension_tool pack nodes\my_node.py -o my_node.lxpkg
```

Nombres por defecto de `-o` / `--output`: `<pack_id>.lxpkg` para un pack con `manifest.json`, `<folder>.lxpkg` para una única carpeta sin manifiesto, o `extensions.lxpkg` para múltiples archivos `.py`. Excluye `.*`, `cache/`, `__pycache__/` y `*.pyc`.

---

## 6. Dependencias en tiempo de ejecución y lista de verificación para agentes de IA

### 6.1 Paquetes de terceros garantizados

Los siguientes paquetes están verificados explícitamente en `tests/test_packaging.py` (`test_guaranteed_third_party_imports`) y fijados en `requirements.txt` para el instalador de Windows:

| Nombre de importación | Paquete (`requirements.txt`) | Notas |
| :--- | :--- | :--- |
| `numpy` | `numpy==2.5.2` | Arreglos y cálculo vectorizado |
| `laspy` (+ `lazrs`) | `laspy[lazrs]==2.7.0` | Lectura/escritura de nubes LAS/LAZ |
| `rasterio` | `rasterio==1.5.1` | Lectura/escritura GeoTIFF/VRT (GDAL/PROJ incluidos) |
| `scipy` | `scipy==1.18.1` | Árboles KD espaciales, filtros y rutinas científicas |
| `shapely` | `shapely==2.1.2` | Operaciones de geometría vectorial |
| `geopandas` | `geopandas==1.1.4` | GeoDataFrames (motor `pyogrio`) |
| `psutil` | `psutil==7.2.2` | Inspección de RAM y CPU |
| `PIL` | `Pillow==12.3.0` | Codificación/decodificación de imágenes ráster |
| `PySide6` | `PySide6[Essentials,Addons]==6.11.2` | Solo GUI (**no importar en nodos**) |
| `OpenGL` | `PyOpenGL==3.1.10` | Solo visor 3D (**no importar en nodos**) |

Paquetes adicionales fijados en `requirements.txt` y empaquetados en `build/LynceusScan.spec`: `pandas==3.0.5`, `pyogrio==0.13.0`, `affine==3.0.0`, `contourpy==1.3.3`, `openpyxl==3.1.5`, `ezdxf==1.4.5` (además de la biblioteca estándar de Python 3.13).

**NO garantizados (no asumas que están instalados):** `matplotlib` (excluido explícitamente en `LynceusScan.spec`), `scikit-learn`, `torch`, `cv2`, `pdal`, `open3d`, `requests`, ni ningún paquete de PyPI no listado. Si tu nodo usa paquetes opcionales, envuelve la importación en `try / except ImportError` y lanza un `RuntimeError` claro.

### 6.2 Lista de verificación (Do / Don't) para agentes de IA y autores

- **HAZ (`DO`)** mantener `NODE_*`, `INPUTS`, `OUTPUTS` y `PORT_TYPE_DEFS` como literales simples evaluables por AST a nivel de módulo.
- **HAZ (`DO`)** validar con `python -m lynceus.tools.extension_tool validate <target>` antes de dar el trabajo por terminado.
- **HAZ (`DO`)** usar `scoped_file(ctx, filename)` en barriers de procesamiento, `clean_out_path(tile, ctx, folder)` en `tile_task` de `POINT_CLOUD`, `scoped_dir(ctx, subdir)` para rásteres/parciales por tile, y `node_dir_name(ctx)` / `barrier_input_file()` para barriers de entrada de archivo (`input_file_key` + `session_file`).
- **HAZ (`DO`)** incluir `"*/<filename>"` junto a `"<filename>"` en `output_globs` al usar `scoped_file()` para que las ejecuciones con ámbito por rama coincidan limpiamente con la caché de reúso.
- **HAZ (`DO`)** comprobar `str(raw_path)` antes de envolver en `Path(...)` (¡porque `Path("")` equivale a `Path(".")`, que sí existe!).
- **HAZ (`DO`)** respetar `ctx["_raster_grid_memory_budget_bytes"]` y lecturas por ventanas con `rasterio` al procesar mosaicos completos para evitar errores de falta de memoria (OOM).
- **HAZ (`DO`)** usar `lynceus.resources.resource_path(...)` para recursos del núcleo si fuera necesario, y resolver datos propios de la extensión respecto a `Path(__file__).resolve().parent`, nunca respecto a `Path.cwd()`.
- **NO (`DON'T`)** importes `PySide6`, `OpenGL` ni ningún módulo de interfaz gráfica dentro del `.py` de un nodo.
- **NO (`DON'T`)** definas `barrier_task` con dos parámetros `(upstream_results, ctx)` — el motor siempre llama a `barrier_task(ctx)`.
- **NO (`DON'T`)** llames a `scoped_file()` en un nodo que declare `session_file` sin `output_files` (`extension_tool validate` lo rechaza).
- **NO (`DON'T`)** uses valores de marcador en `NODE_AUTHOR` (`"Your Name"`, `"test"`, `"todo"`).
- **NO (`DON'T`)** escribas fuera de `ctx["session_dir"]` ni modifiques los archivos de entrada en su lugar.

---

## 7. Distribución e instalación

### 7.1 Instalar en LynceusScan (usuarios)

1. Abre LynceusScan y ve a **File → Extensions...** (o **Archivo → Extensiones...** si usas el pack de idioma español).
2. Instala mediante cualquiera de estas opciones:
   - Haz clic en **Import extension...** (**Importar extensión...**) y selecciona un archivo `.lxpkg` (o `.lxext` / `.py` / `manifest.json`),
   - Haz clic en **Import pack folder...** (**Importar carpeta de pack...**) y selecciona una carpeta descomprimida que contenga `manifest.json`, o
   - **Arrastra y suelta** un `.lxpkg` / `.py` / carpeta de pack directamente sobre el diálogo de Extensiones.
3. Si el pack o el nodo declara `eula` / `NODE_EULA`, revísalo y acéptalo en el diálogo de Extensiones antes de añadir el nodo al lienzo o ejecutar un flujo.

### 7.2 Compartir con la comunidad

Publica tu `.lxpkg` o carpeta de pack validada en el repositorio comunitario del catálogo de extensiones:  
<https://github.com/Danico19827/LynceusScan-Extensions>

A partir de la Beta 7, el catálogo en línea se distribuye como un índice firmado (`v1/index.json` acompañado de una firma Ed25519 `index.json.sig`).
