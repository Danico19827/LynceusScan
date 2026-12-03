# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Compatibility facade for the Qt-free product catalog.

The catalog moved to :mod:`lynceus.processing.products` so the engine and
the QGIS exporter can consume it without importing the UI package. Existing
UI imports keep working through this module.
"""

from lynceus.processing.products import (
    VIEWER_KIND_LABELS,
    OutputProduct,
    compute_flow_segments,
    display_labels,
    flatten_outputs,
    product_for_path,
    products_from_session,
    render_flow,
    viewer_for_path,
    viewer_kind_label,
)

__all__ = [
    "VIEWER_KIND_LABELS",
    "OutputProduct",
    "compute_flow_segments",
    "display_labels",
    "flatten_outputs",
    "product_for_path",
    "products_from_session",
    "render_flow",
    "viewer_for_path",
    "viewer_kind_label",
]
