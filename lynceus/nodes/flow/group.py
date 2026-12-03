# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Group (subgraph) container node definition (Qt-free)."""

from __future__ import annotations

NODE_ID = "lynceus.nodes.flow.group"
NODE_NAME = "Group"
NODE_CATEGORY = "Flow"
NODE_DESCRIPTION = (
    "<b>Group</b> -- Organize Sub-Workflows into Reusable Blocks<br><br>"
    "Bundles connected processing nodes into a clean container so large pipelines "
    "stay easy to read, teach, and reuse.<br><br>"
    "<b>How it works:</b> Double-click the Group node to step inside, edit its "
    "internal connections, and automatically expose inputs and outputs on the outer "
    "block.<br><br>"
    "<b>Tips:</b> Group repeating workflows (such as Terrain Derivatives or Cloud "
    "Mask + Spectral Index) into named blocks for cleaner project diagrams."
)

GROUP_NODE_ID = NODE_ID
GROUP_INPUT_ID = "__group_input__"
GROUP_OUTPUT_ID = "__group_output__"

INPUTS = ()
OUTPUTS = ()

PROCESSING_SPECS = {
    "is_group": True,
}
