# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""QSettings keys shared across the UI (no Qt)."""

SETTINGS_ORG = "LynceusScan"
SETTINGS_APP = "LynceusScan"
OPERATOR_NAME_KEY = "operator_name"
OPERATOR_ORG_KEY = "operator_org"
RECENT_KEY = "recent_projects"
SHOW_START_KEY = "show_start_dialog"
# Preferences (Tools > Preferences...): performance + general.
CPU_PERCENT_KEY = "cpu_percent"
CPU_PERCENT_DEFAULT = 100
MEMORY_PERCENT_KEY = "memory_percent"
MEMORY_PERCENT_DEFAULT = 80
ACCEL_MODE_KEY = "acceleration_mode"
ACCEL_BACKEND_KEY = "acceleration_backend"
ACCEL_DEVICE_KEY = "acceleration_device"
# Preferences round 2: display budgets, canvas behavior, operator.
DISPLAY_BUDGET_KEY = "display_point_budget"
DISPLAY_BUDGET_DEFAULT = "auto"
DISPLAY_RASTER_CELLS_KEY = "display_raster_cells"
DISPLAY_RASTER_CELLS_DEFAULT = 4_000_000
DISPLAY_TABLE_ROWS_KEY = "display_table_rows"
DISPLAY_TABLE_ROWS_DEFAULT = 5000
RECENT_LIMIT_KEY = "recent_limit"
RECENT_LIMIT_DEFAULT = 10
SNAP_KEY = "snap_enabled"
# Finals-only sessions: keep per-tile intermediates + shared tile cache.
KEEP_INTERMEDIATES_KEY = "keep_intermediates"
KEEP_INTERMEDIATES_DEFAULT = True
# Color theme pack id (Preferences > General); "default" is the core dark. 
THEME_KEY = "theme"
THEME_DEFAULT = "default"
# Main-window splitter layouts (QSplitter.saveState/restoreState blobs).
SPLITTER_MAIN_KEY = "splitter_main"
SPLITTER_LEFT_KEY = "splitter_left"
SPLITTER_RIGHT_KEY = "splitter_right"
# Interface font family (Preferences > General); "" is the system default.
FONT_FAMILY_KEY = "font_family"
FONT_FAMILY_DEFAULT = ""
# Interface font size as percent (Preferences > General); 100 = theme size.
FONT_SIZE_KEY = "font_size"
FONT_SIZE_DEFAULT = 100
# Pre-flight advisor: suppress the sizing dialog once the operator opts out.
PREFLIGHT_QUIET_KEY = "preflight_advisor_disabled"
# Configurable run output root (Preferences > General); "" = default root.
OUTPUT_ROOT_KEY = "output_root"
# 3D point-cloud viewer: LAS classes switched off in the classification view
# (comma-separated class codes; "" = every class visible).
VIEWER_HIDDEN_CLASSES_KEY = "viewer/classification_hidden"
# Hidden-by-default Python Terminal dock height in pixels.
TERMINAL_HEIGHT_KEY = "terminal_panel_height"
TERMINAL_HEIGHT_DEFAULT = 240
# Optional explicit QGIS executable path (Preferences > General); "" = OS default.
QGIS_EXECUTABLE_KEY = "qgis_executable"
# Corporate network / proxy settings (Preferences > Network).
PROXY_MODE_KEY = "network/proxy_mode"
PROXY_MODE_DEFAULT = "system"
PROXY_HTTP_KEY = "network/http_proxy"
PROXY_HTTPS_KEY = "network/https_proxy"
PROXY_NO_PROXY_KEY = "network/no_proxy"
PROXY_NO_PROXY_DEFAULT = "localhost,127.0.0.1"
PROXY_USER_KEY = "network/proxy_user"
PROXY_USE_SYSTEM_CA_KEY = "network/use_system_ca"
PROXY_USE_SYSTEM_CA_DEFAULT = True
PROXY_CA_BUNDLE_KEY = "network/ca_bundle"