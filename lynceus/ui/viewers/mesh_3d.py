# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 Taritolay, Nicolás Daniel <lynceusscan@gmail.com>
"""Interactive Georeferenced OpenGL 3D Viewer for Terrain & Animated Water Flow.

Renders continuous 3D terrain meshes (.glb) with optional dynamic water surface,
pulsating directional flow shaders, 3D flow arrows, real-time water level
adjustment, vertical exaggeration, and georeferenced cursor probing.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np
from OpenGL.GL import (
    GL_BLEND,
    GL_CLAMP_TO_EDGE,
    GL_COLOR_BUFFER_BIT,
    GL_DEPTH_BUFFER_BIT,
    GL_DEPTH_TEST,
    GL_FALSE,
    GL_FILL,
    GL_FLOAT,
    GL_LEQUAL,
    GL_LINE,
    GL_LINEAR,
    GL_LINEAR_MIPMAP_LINEAR,
    GL_LINES,
    GL_ONE_MINUS_SRC_ALPHA,
    GL_RGBA,
    GL_RGBA8,
    GL_SRC_ALPHA,
    GL_TEXTURE0,
    GL_TEXTURE_2D,
    GL_TEXTURE_MAG_FILTER,
    GL_TEXTURE_MIN_FILTER,
    GL_TEXTURE_WRAP_S,
    GL_TEXTURE_WRAP_T,
    GL_TRIANGLES,
    GL_TRUE,
    GL_UNSIGNED_BYTE,
    GL_UNSIGNED_INT,
    glActiveTexture,
    glBindTexture,
    glBindVertexArray,
    glBlendFunc,
    glClear,
    glClearColor,
    glDeleteTextures,
    glDepthFunc,
    glDepthMask,
    glDisable,
    glDrawArrays,
    glDrawElements,
    glEnable,
    glGenTextures,
    glGenerateMipmap,
    glGetFloatv,
    glLineWidth,
    glPolygonMode,
    glTexImage2D,
    glTexParameterf,
    glTexParameteri,
    glUniform1f,
    glUniform1i,
    glViewport,
)
from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtGui import QMatrix4x4, QSurfaceFormat, QVector3D
from PySide6.QtOpenGL import (
    QOpenGLBuffer,
    QOpenGLShader,
    QOpenGLShaderProgram,
    QOpenGLVertexArrayObject,
)
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QWidget,
)

from lynceus.plugins.locale import t
from lynceus.processing.raster.mesh_3d import (
    Mesh3DScene,
    build_water_mesh_arrays,
    read_glb,
)
from lynceus.ui.viewers.base import BaseViewer
from lynceus.ui.viewers.registry import register

logger = logging.getLogger(__name__)

_TERRAIN_VERT_SRC = """
#version 330 core
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec3 a_color;
layout(location = 3) in vec2 a_uv;

uniform mat4 u_mvp;
uniform float u_z_scale;
uniform float u_z_span;
uniform int u_color_mode; // 0=vertex/overlay, 1=elevation, 2=hillshade

out vec3 v_normal;
out vec3 v_color;
out vec3 v_pos;
out vec2 v_uv;

vec3 hypsometric(float t) {
    vec3 c0 = vec3(0.24, 0.44, 0.26);
    vec3 c1 = vec3(0.52, 0.62, 0.34);
    vec3 c2 = vec3(0.72, 0.62, 0.44);
    vec3 c3 = vec3(0.58, 0.50, 0.44);
    vec3 c4 = vec3(0.90, 0.90, 0.92);
    if (t < 0.25) return mix(c0, c1, t / 0.25);
    if (t < 0.55) return mix(c1, c2, (t - 0.25) / 0.30);
    if (t < 0.80) return mix(c2, c3, (t - 0.55) / 0.25);
    return mix(c3, c4, (t - 0.80) / 0.20);
}

void main() {
    vec3 p = vec3(a_pos.x, a_pos.y, a_pos.z * u_z_scale);
    vec3 n = normalize(vec3(a_normal.x * u_z_scale, a_normal.y * u_z_scale, max(a_normal.z, 1e-4)));
    v_normal = n;
    v_pos = p;
    v_uv = a_uv;
    if (u_color_mode == 1) {
        float t = clamp(a_pos.z / max(u_z_span, 1e-3), 0.0, 1.0);
        v_color = hypsometric(t);
    } else if (u_color_mode == 2) {
        v_color = vec3(0.84, 0.82, 0.78);
    } else {
        v_color = a_color;
    }
    gl_Position = u_mvp * vec4(p, 1.0);
}
"""

_TERRAIN_FRAG_SRC = """
#version 330 core
in vec3 v_normal;
in vec3 v_color;
in vec3 v_pos;
in vec2 v_uv;

uniform sampler2D u_overlay_tex;
uniform int u_has_overlay_tex;
uniform int u_color_mode;

out vec4 fragColor;

void main() {
    vec3 n = normalize(v_normal);
    vec3 sun = normalize(vec3(-0.45, 0.45, 0.77));
    float diff = max(dot(n, sun), 0.0);
    float hemi = 0.28 + 0.16 * clamp(n.z, 0.0, 1.0);
    vec3 base_col = v_color;
    if (u_has_overlay_tex == 1 && u_color_mode == 0) {
        vec4 ov = texture(u_overlay_tex, v_uv);
        if (ov.a < 0.1) {
            discard;
        }
        base_col = clamp(ov.rgb / max(ov.a, 0.01), 0.0, 1.0);
    }
    vec3 lit = base_col * (hemi + 0.78 * diff);
    fragColor = vec4(clamp(lit, 0.0, 1.0), 1.0);
}
"""

_WATER_VERT_SRC = """
#version 330 core
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec2 a_flow;
layout(location = 3) in vec2 a_depth;

uniform mat4 u_mvp;
uniform float u_z_scale;
uniform float u_time;

out vec3 v_normal;
out vec2 v_xy;
out vec2 v_flow;
out vec2 v_depth;

void main() {
    float ripple = 0.0;
    if (a_depth.x > 0.02) {
        ripple = 0.015 * sin(a_pos.x * 0.6 + a_pos.y * 0.6 - u_time * 3.0);
    }
    vec3 p = vec3(a_pos.x, a_pos.y, (a_pos.z + ripple) * u_z_scale);
    v_normal = normalize(vec3(a_normal.x * u_z_scale, a_normal.y * u_z_scale, max(a_normal.z, 1e-4)));
    v_xy = a_pos.xy;
    v_flow = a_flow;
    v_depth = a_depth;
    gl_Position = u_mvp * vec4(p, 1.0);
}
"""

_WATER_FRAG_SRC = """
#version 330 core
in vec3 v_normal;
in vec2 v_xy;
in vec2 v_flow;
in vec2 v_depth;

uniform float u_time;
uniform float u_opacity;
uniform float u_wave_scale;
uniform int u_show_pulses;

out vec4 fragColor;

void main() {
    float depth = v_depth.x;
    if (depth <= 0.005) {
        discard;
    }
    float speed = v_depth.y;
    vec3 shallow_col = vec3(0.14, 0.72, 0.90);
    vec3 deep_col    = vec3(0.03, 0.22, 0.52);
    float d_t = clamp(depth / 2.5, 0.0, 1.0);
    vec3 base_col = mix(shallow_col, deep_col, d_t);

    // Directional pulsating flow waves ("palpitando" from upstream to downstream)
    float flow_mag = length(v_flow);
    vec3 pulse_col = base_col;
    if (u_show_pulses == 1 && flow_mag > 1e-4) {
        vec2 dir = v_flow / flow_mag;
        vec2 perp = vec2(-dir.y, dir.x);
        float along = dot(v_xy, dir) / max(u_wave_scale, 0.5);
        float across = dot(v_xy, perp) / max(u_wave_scale, 0.5);
        // Chevron-shaped traveling wave crests advecting downstream
        float chevron = along - 0.35 * abs(sin(across * 3.14159));
        float phase = chevron - u_time * (0.9 + clamp(speed, 0.1, 4.0) * 0.55);
        float wave = pow(0.5 + 0.5 * sin(phase * 6.28318), 3.0);
        // Gentle global breathing pulse so pools also look alive
        float breathe = 0.85 + 0.15 * sin(u_time * 2.4 - along * 1.2);
        vec3 crest_col = vec3(0.58, 0.95, 1.00);
        pulse_col = mix(base_col * breathe, crest_col, wave * 0.58);
    }

    vec3 sun = normalize(vec3(-0.45, 0.45, 0.77));
    float diff = 0.55 + 0.45 * max(dot(normalize(v_normal), sun), 0.0);
    float alpha = clamp(u_opacity * (0.48 + 0.44 * smoothstep(0.01, 0.45, depth)), 0.12, 0.96);
    fragColor = vec4(pulse_col * diff, alpha);
}
"""

_ARROW_VERT_SRC = """
#version 330 core
layout(location = 0) in vec3 a_pos;
layout(location = 1) in float a_phase;

uniform mat4 u_mvp;
uniform float u_z_scale;
out float v_phase;

void main() {
    v_phase = a_phase;
    vec3 p = vec3(a_pos.x, a_pos.y, a_pos.z * u_z_scale);
    gl_Position = u_mvp * vec4(p, 1.0);
}
"""

_ARROW_FRAG_SRC = """
#version 330 core
in float v_phase;
uniform float u_time;
out vec4 fragColor;

void main() {
    float pulse = 0.45 + 0.55 * pow(0.5 + 0.5 * sin((v_phase - u_time * 1.8) * 6.28318), 2.0);
    vec3 col = mix(vec3(0.15, 0.80, 0.98), vec3(0.95, 1.0, 1.0), pulse);
    fragColor = vec4(col, 0.92);
}
"""


def _build_flow_arrow_vertices(
    scene: Mesh3DScene,
    wse_grid_local: np.ndarray | None,
    *,
    density: int = 3,
    size_scale: float = 1.0,
    min_speed: float = 0.08,
) -> tuple[np.ndarray, np.ndarray]:
    """Build 3D directional arrow segments along active currents (auto + manual tuning).

    Automatically filters out stagnant pools (``speed < min_speed``), smooths
    flow directions over a 5x5 neighborhood weighted by depth, and selects the
    highest-discharge cell per spatial block so arrows remain legible and uncluttered.
    """
    if (
        wse_grid_local is None
        or scene.terrain_grid_z is None
        or scene.flow_grid_vx is None
        or scene.flow_grid_vy is None
    ):
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    rows, cols = scene.grid_shape
    if rows < 2 or cols < 2:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    from scipy.ndimage import uniform_filter

    dx, dy = scene.cell_size
    cx, cy, _z0 = scene.origin_xyz
    minx, _miny, _maxx, maxy = scene.bounds
    x_orig = (minx + 0.5 * dx) - cx
    y_orig = (maxy - 0.5 * dy) - cy

    # Map manual density (1=Sparse .. 5=Dense) to target grid divisions
    divs_map = {1: 10, 2: 16, 3: 24, 4: 34, 5: 46}
    divs = divs_map.get(int(density), 24)
    stride = max(2, min(rows, cols) // divs)
    arrow_len = max(dx, dy) * stride * 0.72 * max(0.3, float(size_scale))
    head_len = arrow_len * 0.32
    lift = max(0.08, (scene.z_max - scene.z_min) * 0.008)

    pts: list[list[float]] = []
    phases: list[float] = []
    wet = (
        np.isfinite(wse_grid_local)
        & np.isfinite(scene.terrain_grid_z)
        & (wse_grid_local > scene.terrain_grid_z + 0.01)
    )
    depth_map = np.where(wet, np.maximum(0.0, wse_grid_local - scene.terrain_grid_z), 0.0)
    vx_w = uniform_filter(np.where(wet, scene.flow_grid_vx * depth_map, 0.0), size=5, mode="nearest")
    vy_w = uniform_filter(np.where(wet, scene.flow_grid_vy * depth_map, 0.0), size=5, mode="nearest")
    raw_spd = np.hypot(scene.flow_grid_vx, scene.flow_grid_vy)
    discharge = np.where(wet & (raw_spd >= min_speed), depth_map * raw_spd, 0.0)

    for r0 in range(0, rows, stride):
        r1 = min(rows, r0 + stride)
        for c0 in range(0, cols, stride):
            c1 = min(cols, c0 + stride)
            block_q = discharge[r0:r1, c0:c1]
            if float(np.max(block_q)) <= 0.0:
                continue
            br, bc = np.unravel_index(int(np.argmax(block_q)), (r1 - r0, c1 - c0))
            r, c = r0 + int(br), c0 + int(bc)
            vx = float(vx_w[r, c])
            vy = float(vy_w[r, c])
            spd = math.hypot(vx, vy)
            if spd < 1e-6:
                vx = float(scene.flow_grid_vx[r, c])
                vy = float(scene.flow_grid_vy[r, c])
                spd = math.hypot(vx, vy)
            if spd < 1e-5:
                continue
            ux, uy = vx / spd, vy / spd
            px, py = -uy, ux
            x0 = x_orig + c * dx
            y0 = y_orig - r * dy
            z0 = float(wse_grid_local[r, c]) + lift
            x1 = x0 + ux * arrow_len
            y1 = y0 + uy * arrow_len
            pts.extend([[x0, y0, z0], [x1, y1, z0]])
            phases.extend([0.0, 1.0])
            lx = x1 - ux * head_len + px * head_len * 0.55
            ly = y1 - uy * head_len + py * head_len * 0.55
            pts.extend([[x1, y1, z0], [lx, ly, z0]])
            phases.extend([1.0, 0.75])
            rx = x1 - ux * head_len - px * head_len * 0.55
            ry = y1 - uy * head_len - py * head_len * 0.55
            pts.extend([[x1, y1, z0], [rx, ry, z0]])
            phases.extend([1.0, 0.75])

    if not pts:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    return np.asarray(pts, dtype=np.float32), np.asarray(phases, dtype=np.float32)


class _MeshGLCanvas(QOpenGLWidget):
    """Orbital OpenGL 3D canvas for continuous terrain + animated water flow."""

    def __init__(self, parent: QWidget | None = None):
        fmt = QSurfaceFormat()
        fmt.setVersion(3, 3)
        fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
        fmt.setDepthBufferSize(24)
        fmt.setSamples(4)
        super().__init__(parent)
        self.setFormat(fmt)
        self.setMouseTracking(True)

        self._scene: Mesh3DScene | None = None
        self._gl_ready = False
        self._dirty_terrain = False
        self._dirty_water = False

        # Camera state (orbital around target)
        self._target = QVector3D(0.0, 0.0, 0.0)
        self._distance = 250.0
        self._yaw = 40.0
        self._pitch = 35.0
        self._last_pos = QPoint()
        self._drag_mode: str | None = None

        # Interactive parameters
        self.z_scale = 1.0
        self.water_opacity = 0.78
        self.color_mode = 0  # 0=surface, 1=elevation, 2=hillshade
        self.wireframe = False
        self.show_arrows = True
        self.arrow_density = 3
        self.arrow_size = 1.0
        self.show_pulses = True
        self.anim_playing = True
        self.flow_speed_mult = 1.0
        self._sim_time = 0.0
        self._water_level_offset = 0.0
        self._active_wse_local: np.ndarray | None = None
        self._probe_cb = None

        # GL resources
        self._t_prog: QOpenGLShaderProgram | None = None
        self._w_prog: QOpenGLShaderProgram | None = None
        self._a_prog: QOpenGLShaderProgram | None = None

        self._t_vao = QOpenGLVertexArrayObject()
        self._t_vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
        self._t_ebo = QOpenGLBuffer(QOpenGLBuffer.Type.IndexBuffer)
        self._t_idx_count = 0
        self._t_tex = 0
        self._has_overlay_tex = False

        self._w_vao = QOpenGLVertexArrayObject()
        self._w_vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
        self._w_ebo = QOpenGLBuffer(QOpenGLBuffer.Type.IndexBuffer)
        self._w_idx_count = 0

        self._a_vao = QOpenGLVertexArrayObject()
        self._a_vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
        self._a_vert_count = 0

        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(33)
        self._anim_timer.timeout.connect(self._on_tick)

    def set_probe_callback(self, cb) -> None:
        self._probe_cb = cb

    def set_scene(self, scene: Mesh3DScene) -> None:
        self._scene = scene
        self._water_level_offset = 0.0
        self._active_wse_local = scene.water_grid_wse.copy() if scene.water_grid_wse is not None else None
        self._dirty_terrain = True
        self._dirty_water = True
        self.reset_camera()
        if scene.has_water and self.anim_playing:
            self._anim_timer.start()
        else:
            self._anim_timer.stop()
        self.update()

    def set_water_level_offset(self, offset_m: float) -> dict[str, float]:
        """Dynamically raise/lower water surface (only when scene has water)."""
        self._water_level_offset = float(offset_m)
        stats: dict[str, float] = {
            "flooded_area_m2": 0.0,
            "total_volume_m3": 0.0,
            "max_depth_m": 0.0,
        }
        if (
            self._scene is None
            or not self._scene.has_water
            or self._scene.terrain_grid_z is None
            or self._scene.water_grid_wse is None
        ):
            return stats

        z_loc = self._scene.terrain_grid_z
        valid = np.isfinite(z_loc)
        base_wse = self._scene.water_grid_wse
        adj = base_wse + np.float32(offset_m)
        if offset_m > 0.0 and np.isfinite(base_wse).any():
            ref_lvl = float(np.nanpercentile(adj[np.isfinite(adj)], 50))
            adj = np.where(np.isfinite(adj), adj, np.where(valid & (z_loc < ref_lvl), ref_lvl, np.nan))
        self._active_wse_local = adj.astype(np.float32)

        wet = valid & np.isfinite(self._active_wse_local) & (self._active_wse_local > z_loc)
        dx, dy = self._scene.cell_size
        cell_area = dx * dy
        if wet.any():
            d = self._active_wse_local[wet] - z_loc[wet]
            stats = {
                "flooded_area_m2": float(np.count_nonzero(wet) * cell_area),
                "total_volume_m3": float(np.sum(d) * cell_area),
                "max_depth_m": float(np.max(d)),
            }

        self._dirty_water = True
        self.update()
        return stats

    def reset_camera(self, top_view: bool = False) -> None:
        if self._scene is None or self._scene.terrain_positions.size == 0:
            return
        pos = self._scene.terrain_positions
        mn = pos.min(axis=0)
        mx = pos.max(axis=0)
        center = 0.5 * (mn + mx)
        span = float(np.linalg.norm(mx - mn))
        self._target = QVector3D(float(center[0]), float(center[1]), float(center[2] * self.z_scale))
        self._distance = max(10.0, span * 1.15)
        self._yaw = 0.0 if top_view else 42.0
        self._pitch = 88.0 if top_view else 34.0
        self.update()

    def set_playing(self, playing: bool) -> None:
        self.anim_playing = bool(playing)
        if self.anim_playing and self._scene is not None and (self._scene.has_water or self._active_wse_local is not None):
            self._anim_timer.start()
        else:
            self._anim_timer.stop()

    def _on_tick(self) -> None:
        self._sim_time += 0.033 * self.flow_speed_mult
        self.update()

    def initializeGL(self) -> None:
        glEnable(GL_DEPTH_TEST)
        glDepthFunc(GL_LEQUAL)
        glClearColor(0.09, 0.11, 0.14, 1.0)

        self._t_prog = self._compile(_TERRAIN_VERT_SRC, _TERRAIN_FRAG_SRC)
        self._w_prog = self._compile(_WATER_VERT_SRC, _WATER_FRAG_SRC)
        self._a_prog = self._compile(_ARROW_VERT_SRC, _ARROW_FRAG_SRC)

        self._t_vao.create()
        self._t_vbo.create()
        self._t_ebo.create()
        self._w_vao.create()
        self._w_vbo.create()
        self._w_ebo.create()
        self._a_vao.create()
        self._a_vbo.create()
        self._gl_ready = True

    def _compile(self, vert_src: str, frag_src: str) -> QOpenGLShaderProgram:
        prog = QOpenGLShaderProgram(self)
        if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, vert_src):
            logger.warning("Vertex shader error: %s", prog.log())
        if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, frag_src):
            logger.warning("Fragment shader error: %s", prog.log())
        prog.link()
        return prog

    def _upload_terrain(self) -> None:
        self._dirty_terrain = False
        if not self._gl_ready or self._scene is None:
            return
        pos = self._scene.terrain_positions
        nrm = self._scene.terrain_normals
        col = self._scene.terrain_colors
        uv = self._scene.terrain_uv
        if uv is None or uv.shape[0] != pos.shape[0]:
            uv = np.zeros((pos.shape[0], 2), dtype=np.float32)
        idx = self._scene.terrain_indices
        if pos.shape[0] == 0 or idx.size == 0:
            self._t_idx_count = 0
            self._has_overlay_tex = False
            return

        interleaved = np.ascontiguousarray(np.hstack([pos, nrm, col, uv]), dtype=np.float32)
        self._t_vao.bind()
        self._t_vbo.bind()
        self._t_vbo.allocate(interleaved.tobytes(), interleaved.nbytes)
        self._t_ebo.bind()
        idx_c = np.ascontiguousarray(idx, dtype=np.uint32)
        self._t_ebo.allocate(idx_c.tobytes(), idx_c.nbytes)
        stride = 11 * 4
        if self._t_prog is not None:
            self._t_prog.enableAttributeArray(0)
            self._t_prog.setAttributeBuffer(0, GL_FLOAT, 0, 3, stride)
            self._t_prog.enableAttributeArray(1)
            self._t_prog.setAttributeBuffer(1, GL_FLOAT, 3 * 4, 3, stride)
            self._t_prog.enableAttributeArray(2)
            self._t_prog.setAttributeBuffer(2, GL_FLOAT, 6 * 4, 3, stride)
            self._t_prog.enableAttributeArray(3)
            self._t_prog.setAttributeBuffer(3, GL_FLOAT, 9 * 4, 2, stride)
        self._t_vao.release()
        self._t_idx_count = int(idx_c.size)

        ov = self._scene.overlay_rgba
        if self._t_tex:
            glDeleteTextures([int(self._t_tex)])
            self._t_tex = 0
        self._has_overlay_tex = False
        if ov is not None and ov.ndim == 3 and ov.shape[2] == 4:
            tex_id = int(glGenTextures(1))
            ov_c = np.ascontiguousarray(ov, dtype=np.uint8)
            glBindTexture(GL_TEXTURE_2D, tex_id)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
            glTexImage2D(
                GL_TEXTURE_2D,
                0,
                GL_RGBA8,
                int(ov_c.shape[1]),
                int(ov_c.shape[0]),
                0,
                GL_RGBA,
                GL_UNSIGNED_BYTE,
                ov_c.tobytes(),
            )
            glGenerateMipmap(GL_TEXTURE_2D)
            try:
                max_aniso = float(np.asarray(glGetFloatv(0x84FF)).flat[0])
                if max_aniso >= 2.0:
                    glTexParameterf(GL_TEXTURE_2D, 0x84FE, min(16.0, max_aniso))
            except Exception:
                pass
            glBindTexture(GL_TEXTURE_2D, 0)
            self._t_tex = tex_id
            self._has_overlay_tex = True

    def _upload_water(self) -> None:
        self._dirty_water = False
        if not self._gl_ready or self._scene is None:
            return
        scene = self._scene
        wse_grid = self._active_wse_local

        if wse_grid is not None and scene.terrain_grid_z is not None:
            dx, dy = scene.cell_size
            cx, cy, _z0 = scene.origin_xyz
            minx, _miny, _maxx, maxy = scene.bounds
            x_orig = (minx + 0.5 * dx) - cx
            y_orig = (maxy - 0.5 * dy) - cy
            rows, cols = scene.grid_shape
            vx = scene.flow_grid_vx if scene.flow_grid_vx is not None else np.zeros((rows, cols), dtype=np.float32)
            vy = scene.flow_grid_vy if scene.flow_grid_vy is not None else np.zeros((rows, cols), dtype=np.float32)
            w_pos, w_nrm, w_flow, w_dep, w_idx = build_water_mesh_arrays(
                scene.terrain_grid_z, wse_grid, vx, vy, x_orig, y_orig, dx, dy
            )
        elif scene.has_water and scene.water_positions is not None:
            w_pos = scene.water_positions
            w_nrm = scene.water_normals
            w_flow = scene.water_flow_uv
            w_dep = scene.water_depth_uv
            w_idx = scene.water_indices
        else:
            self._w_idx_count = 0
            self._a_vert_count = 0
            return

        if w_pos.shape[0] == 0 or w_idx.size == 0:
            self._w_idx_count = 0
            self._a_vert_count = 0
            return

        interleaved = np.ascontiguousarray(np.hstack([w_pos, w_nrm, w_flow, w_dep]), dtype=np.float32)
        self._w_vao.bind()
        self._w_vbo.bind()
        self._w_vbo.allocate(interleaved.tobytes(), interleaved.nbytes)
        self._w_ebo.bind()
        idx_c = np.ascontiguousarray(w_idx, dtype=np.uint32)
        self._w_ebo.allocate(idx_c.tobytes(), idx_c.nbytes)
        stride = 10 * 4
        if self._w_prog is not None:
            self._w_prog.enableAttributeArray(0)
            self._w_prog.setAttributeBuffer(0, GL_FLOAT, 0, 3, stride)
            self._w_prog.enableAttributeArray(1)
            self._w_prog.setAttributeBuffer(1, GL_FLOAT, 3 * 4, 3, stride)
            self._w_prog.enableAttributeArray(2)
            self._w_prog.setAttributeBuffer(2, GL_FLOAT, 6 * 4, 2, stride)
            self._w_prog.enableAttributeArray(3)
            self._w_prog.setAttributeBuffer(3, GL_FLOAT, 8 * 4, 2, stride)
        self._w_vao.release()
        self._w_idx_count = int(idx_c.size)

        # Flow arrows
        a_pts, a_ph = _build_flow_arrow_vertices(
            scene, wse_grid, density=self.arrow_density, size_scale=self.arrow_size
        )
        if a_pts.shape[0] > 0:
            a_inter = np.ascontiguousarray(np.column_stack([a_pts, a_ph]), dtype=np.float32)
            self._a_vao.bind()
            self._a_vbo.bind()
            self._a_vbo.allocate(a_inter.tobytes(), a_inter.nbytes)
            if self._a_prog is not None:
                self._a_prog.enableAttributeArray(0)
                self._a_prog.setAttributeBuffer(0, GL_FLOAT, 0, 3, 4 * 4)
                self._a_prog.enableAttributeArray(1)
                self._a_prog.setAttributeBuffer(1, GL_FLOAT, 3 * 4, 1, 4 * 4)
            self._a_vao.release()
            self._a_vert_count = int(a_pts.shape[0])
        else:
            self._a_vert_count = 0

    def _mvp_matrix(self) -> tuple[QMatrix4x4, QMatrix4x4, QMatrix4x4]:
        proj = QMatrix4x4()
        aspect = max(1, self.width()) / max(1, self.height())
        near = max(0.2, self._distance * 0.005)
        far = max(2000.0, self._distance * 25.0)
        proj.perspective(45.0, aspect, near, far)

        yaw_r = math.radians(self._yaw)
        pitch_r = math.radians(self._pitch)
        eye = QVector3D(
            self._target.x() + self._distance * math.cos(pitch_r) * math.sin(yaw_r),
            self._target.y() - self._distance * math.cos(pitch_r) * math.cos(yaw_r),
            self._target.z() + self._distance * math.sin(pitch_r),
        )
        view = QMatrix4x4()
        view.lookAt(eye, self._target, QVector3D(0.0, 0.0, 1.0))
        return proj * view, view, proj

    def resizeGL(self, w: int, h: int) -> None:
        glViewport(0, 0, max(1, w), max(1, h))

    def paintGL(self) -> None:
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        if not self._gl_ready or self._scene is None:
            return
        if self._dirty_terrain:
            self._upload_terrain()
        if self._dirty_water:
            self._upload_water()

        mvp, _view, _proj = self._mvp_matrix()

        # 1. Terrain Mesh
        if self._t_idx_count > 0 and self._t_prog is not None:
            glPolygonMode(0x0408, GL_LINE if self.wireframe else GL_FILL)
            self._t_prog.bind()
            self._t_prog.setUniformValue("u_mvp", mvp)
            glUniform1f(self._t_prog.uniformLocation("u_z_scale"), float(self.z_scale))
            glUniform1f(
                self._t_prog.uniformLocation("u_z_span"),
                float(max(1.0, self._scene.z_max - self._scene.z_min)),
            )
            glUniform1i(self._t_prog.uniformLocation("u_color_mode"), int(self.color_mode))
            glUniform1i(
                self._t_prog.uniformLocation("u_has_overlay_tex"),
                1 if self._has_overlay_tex else 0,
            )
            glUniform1i(self._t_prog.uniformLocation("u_overlay_tex"), 0)
            if self._has_overlay_tex and self._t_tex:
                glActiveTexture(GL_TEXTURE0)
                glBindTexture(GL_TEXTURE_2D, int(self._t_tex))
            self._t_vao.bind()
            glDrawElements(GL_TRIANGLES, self._t_idx_count, GL_UNSIGNED_INT, None)
            self._t_vao.release()
            if self._has_overlay_tex and self._t_tex:
                glBindTexture(GL_TEXTURE_2D, 0)
            self._t_prog.release()
            glPolygonMode(0x0408, GL_FILL)

        # 2. Translucent Animated Water Surface
        if self._w_idx_count > 0 and self._w_prog is not None:
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            glDepthMask(GL_FALSE)
            wave_scale = max(4.0, (self._scene.bounds[2] - self._scene.bounds[0]) * 0.05)
            self._w_prog.bind()
            self._w_prog.setUniformValue("u_mvp", mvp)
            glUniform1f(self._w_prog.uniformLocation("u_z_scale"), float(self.z_scale))
            glUniform1f(self._w_prog.uniformLocation("u_time"), float(self._sim_time))
            glUniform1f(self._w_prog.uniformLocation("u_opacity"), float(self.water_opacity))
            glUniform1f(self._w_prog.uniformLocation("u_wave_scale"), float(wave_scale))
            glUniform1i(
                self._w_prog.uniformLocation("u_show_pulses"),
                1 if self.show_pulses else 0,
            )
            self._w_vao.bind()
            glDrawElements(GL_TRIANGLES, self._w_idx_count, GL_UNSIGNED_INT, None)
            self._w_vao.release()
            self._w_prog.release()
            glDepthMask(GL_TRUE)
            glDisable(GL_BLEND)

        # 3. Animated 3D Flow Arrows
        if self.show_arrows and self._a_vert_count > 0 and self._a_prog is not None:
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            glLineWidth(2.0)
            self._a_prog.bind()
            self._a_prog.setUniformValue("u_mvp", mvp)
            glUniform1f(self._a_prog.uniformLocation("u_z_scale"), float(self.z_scale))
            glUniform1f(self._a_prog.uniformLocation("u_time"), float(self._sim_time))
            self._a_vao.bind()
            glDrawArrays(GL_LINES, 0, self._a_vert_count)
            self._a_vao.release()
            self._a_prog.release()
            glLineWidth(1.0)
            glDisable(GL_BLEND)

        glBindVertexArray(0)

    def _ray_probe(self, pos: QPoint) -> None:
        """Intersect mouse ray with terrain bounding plane / grid for georeferenced readout."""
        if self._probe_cb is None or self._scene is None or self._scene.terrain_grid_z is None:
            return
        w, h = max(1, self.width()), max(1, self.height())
        nx = (2.0 * pos.x() / w) - 1.0
        ny = 1.0 - (2.0 * pos.y() / h)

        mvp, _view, _proj = self._mvp_matrix()
        inv, ok = mvp.inverted()
        if not ok:
            return
        p_near = inv.map(QVector3D(nx, ny, -1.0))
        p_far = inv.map(QVector3D(nx, ny, 1.0))
        ray_dir = (p_far - p_near).normalized()
        if abs(ray_dir.z()) < 1e-5:
            return

        # Intersect against mean terrain Z plane first, then refine 2 steps against grid Z
        z_grid = self._scene.terrain_grid_z
        dx, dy = self._scene.cell_size
        cx, cy, z0 = self._scene.origin_xyz
        minx, _miny, _maxx, maxy = self._scene.bounds
        x_orig = (minx + 0.5 * dx) - cx
        y_orig = (maxy - 0.5 * dy) - cy
        rows, cols = self._scene.grid_shape

        t_hit = (self._target.z() - p_near.z()) / ray_dir.z()
        for _ in range(3):
            if t_hit <= 0:
                return
            hit = p_near + ray_dir * t_hit
            c_idx = int(round((hit.x() - x_orig) / dx))
            r_idx = int(round((y_orig - hit.y()) / dy))
            if 0 <= r_idx < rows and 0 <= c_idx < cols and np.isfinite(z_grid[r_idx, c_idx]):
                z_local = float(z_grid[r_idx, c_idx]) * self.z_scale
                t_hit = (z_local - p_near.z()) / ray_dir.z()

        hit = p_near + ray_dir * t_hit
        c_idx = int(round((hit.x() - x_orig) / dx))
        r_idx = int(round((y_orig - hit.y()) / dy))
        if not (0 <= r_idx < rows and 0 <= c_idx < cols) or not np.isfinite(z_grid[r_idx, c_idx]):
            return

        world_x = minx + (c_idx + 0.5) * dx
        world_y = maxy - (r_idx + 0.5) * dy
        terrain_z = float(z_grid[r_idx, c_idx]) + z0

        depth = 0.0
        speed = 0.0
        az_deg = None
        if self._active_wse_local is not None and np.isfinite(self._active_wse_local[r_idx, c_idx]):
            depth = max(0.0, float(self._active_wse_local[r_idx, c_idx] - z_grid[r_idx, c_idx]))
        if depth > 0.005 and self._scene.flow_grid_vx is not None and self._scene.flow_grid_vy is not None:
            vx = float(self._scene.flow_grid_vx[r_idx, c_idx])
            vy = float(self._scene.flow_grid_vy[r_idx, c_idx])
            speed = math.hypot(vx, vy)
            if speed > 1e-4:
                az_deg = (math.degrees(math.atan2(vx, vy)) + 360.0) % 360.0

        self._probe_cb(world_x, world_y, terrain_z, depth, speed, az_deg)

    def mousePressEvent(self, event) -> None:
        self._last_pos = event.position().toPoint()
        if event.button() == Qt.MouseButton.LeftButton and not (event.modifiers() & Qt.KeyboardModifier.ShiftModifier):
            self._drag_mode = "orbit"
        elif event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton) or (
            event.button() == Qt.MouseButton.LeftButton and (event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        ):
            self._drag_mode = "pan"

    def mouseMoveEvent(self, event) -> None:
        cur = event.position().toPoint()
        if self._drag_mode is None:
            self._ray_probe(cur)
            return
        dx = cur.x() - self._last_pos.x()
        dy = cur.y() - self._last_pos.y()
        self._last_pos = cur
        if self._drag_mode == "orbit":
            self._yaw = (self._yaw + dx * 0.45) % 360.0
            self._pitch = max(-85.0, min(89.0, self._pitch + dy * 0.45))
            self.update()
        elif self._drag_mode == "pan":
            yaw_r = math.radians(self._yaw)
            right = QVector3D(math.cos(yaw_r), math.sin(yaw_r), 0.0)
            forward = QVector3D(-math.sin(yaw_r), math.cos(yaw_r), 0.0)
            scale = self._distance * 0.0018
            self._target -= right * (dx * scale)
            self._target += forward * (dy * scale)
            self.update()

    def mouseReleaseEvent(self, _event) -> None:
        self._drag_mode = None

    def mouseDoubleClickEvent(self, _event) -> None:
        self.reset_camera()

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y()
        factor = 0.88 if delta > 0 else 1.14
        self._distance = max(2.0, self._distance * factor)
        self.update()


class Mesh3DViewer(BaseViewer):
    """Interactive georeferenced 3D Terrain & Water Flow viewer."""

    def __init__(self, kind: str = "mesh_3d", parent: QWidget | None = None):
        super().__init__(kind, parent)
        self._scene: Mesh3DScene | None = None
        self._canvas = _MeshGLCanvas(self)
        self._canvas.set_probe_callback(self._on_probe)
        self._controls_bar = self._build_controls_bar()
        self._water_bar = self._build_water_bar()
        self._hud_bar = self._build_hud_bar()

        self._layout.insertWidget(0, self._controls_bar)
        self._layout.insertWidget(1, self._water_bar)
        self._layout.insertWidget(2, self._canvas, stretch=1)
        self._layout.insertWidget(3, self._hud_bar)
        self._canvas.hide()
        self._controls_bar.hide()
        self._water_bar.hide()
        self._hud_bar.hide()

    def _build_controls_bar(self) -> QFrame:
        bar = QFrame(self)
        bar.setObjectName("viewerToolbar")
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(8, 4, 8, 4)
        lay.setSpacing(8)

        lay.addWidget(QLabel(t("Z Scale:"), bar))
        self._z_slider = QSlider(Qt.Orientation.Horizontal, bar)
        self._z_slider.setRange(5, 50)  # 0.5x .. 5.0x
        self._z_slider.setValue(10)
        self._z_slider.setFixedWidth(90)
        self._z_slider.valueChanged.connect(self._on_z_changed)
        lay.addWidget(self._z_slider)
        self._z_val_lbl = QLabel("1.0x", bar)
        lay.addWidget(self._z_val_lbl)

        lay.addWidget(QLabel(t("Shading:"), bar))
        self._mode_combo = QComboBox(bar)
        self._mode_combo.addItem(t("Surface / Overlay"), 0)
        self._mode_combo.addItem(t("Elevation"), 1)
        self._mode_combo.addItem(t("Hillshade"), 2)
        self._mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        lay.addWidget(self._mode_combo)

        self._wire_chk = QCheckBox(t("Wireframe"), bar)
        self._wire_chk.setChecked(False)
        self._wire_chk.toggled.connect(self._on_wire_toggled)
        lay.addWidget(self._wire_chk)

        reset_btn = QPushButton(t("Reset"), bar)
        reset_btn.clicked.connect(lambda: self._canvas.reset_camera(top_view=False))
        lay.addWidget(reset_btn)

        top_btn = QPushButton(t("Top"), bar)
        top_btn.clicked.connect(lambda: self._canvas.reset_camera(top_view=True))
        lay.addWidget(top_btn)

        lay.addStretch(1)
        self.install_snapshot_button(lay)
        self.install_help_button(lay)
        return bar

    def _build_water_bar(self) -> QFrame:
        bar = QFrame(self)
        bar.setObjectName("viewerToolbar")
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(8, 3, 8, 3)
        lay.setSpacing(8)

        self._play_btn = QPushButton(t("Pause"), bar)
        self._play_btn.setCheckable(True)
        self._play_btn.setChecked(True)
        self._play_btn.toggled.connect(self._on_play_toggled)
        lay.addWidget(self._play_btn)

        self._water_lbl = QLabel(t("Water Level:"), bar)
        lay.addWidget(self._water_lbl)
        self._water_slider = QSlider(Qt.Orientation.Horizontal, bar)
        self._water_slider.setRange(-50, 150)  # steps of 0.1 m (-5.0 m .. +15.0 m)
        self._water_slider.setValue(0)
        self._water_slider.setFixedWidth(110)
        self._water_slider.valueChanged.connect(self._on_water_level_changed)
        lay.addWidget(self._water_slider)
        self._water_val_lbl = QLabel("+0.0 m", bar)
        lay.addWidget(self._water_val_lbl)

        self._arrows_chk = QCheckBox(t("Flow Arrows"), bar)
        self._arrows_chk.setChecked(True)
        self._arrows_chk.toggled.connect(self._on_arrows_toggled)
        lay.addWidget(self._arrows_chk)

        self._arrow_density_lbl = QLabel(t("Density:"), bar)
        lay.addWidget(self._arrow_density_lbl)
        self._arrow_density_slider = QSlider(Qt.Orientation.Horizontal, bar)
        self._arrow_density_slider.setRange(1, 5)
        self._arrow_density_slider.setValue(3)
        self._arrow_density_slider.setFixedWidth(75)
        self._arrow_density_slider.valueChanged.connect(self._on_arrow_style_changed)
        lay.addWidget(self._arrow_density_slider)

        self._arrow_size_lbl = QLabel(t("Size:"), bar)
        lay.addWidget(self._arrow_size_lbl)
        self._arrow_size_slider = QSlider(Qt.Orientation.Horizontal, bar)
        self._arrow_size_slider.setRange(5, 30)
        self._arrow_size_slider.setValue(10)
        self._arrow_size_slider.setFixedWidth(75)
        self._arrow_size_slider.valueChanged.connect(self._on_arrow_style_changed)
        lay.addWidget(self._arrow_size_slider)

        lay.addStretch(1)
        return bar

    def _build_hud_bar(self) -> QFrame:
        bar = QFrame(self)
        bar.setObjectName("viewerStatusBar")
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(8, 3, 8, 3)
        lay.setSpacing(12)
        self._crs_lbl = QLabel("", bar)
        self._stats_lbl = QLabel("", bar)
        self._probe_lbl = QLabel(t("Hover terrain for coordinates & depth"), bar)
        lay.addWidget(self._crs_lbl)
        lay.addWidget(self._stats_lbl)
        lay.addStretch(1)
        lay.addWidget(self._probe_lbl)
        return bar

    def help_text(self) -> str:
        return t(
            "<b>3D Terrain &amp; Water Flow Controls</b><br>"
            "• <b>Left-drag:</b> Orbit camera<br>"
            "• <b>Right-drag / Shift+Left-drag:</b> Pan<br>"
            "• <b>Mouse Wheel:</b> Zoom<br>"
            "• <b>Double-click:</b> Reset view<br>"
            "• <b>Water Level slider:</b> Interactively raise or lower the water surface.<br>"
            "• <b>Hover terrain:</b> Read georeferenced X, Y, Z, Water Depth &amp; Flow Speed."
        )

    def set_payload(self, payload: dict) -> None:
        path = str(payload.get("file") or "").strip()
        if not path or not Path(path).is_file():
            self.show_placeholder(t("3D mesh file not found."))
            self._canvas.hide()
            return
        self.start_async_load(
            lambda _cancel: read_glb(path),
            self._on_loaded,
            self._on_failed,
        )

    def _on_failed(self, message: str) -> None:
        self._canvas.hide()
        self._controls_bar.hide()
        self._water_bar.hide()
        self._hud_bar.hide()
        self.show_placeholder(message or t("Could not load 3D mesh."))

    def _on_loaded(self, scene: Mesh3DScene) -> None:
        self._scene = scene
        self._placeholder.hide()
        self._controls_bar.show()
        self._canvas.show()
        self._hud_bar.show()
        self._has_content = True
        self._canvas.set_scene(scene)

        crs_txt = scene.crs or "Local"
        self._crs_lbl.setText(f"CRS: {crs_txt}")
        self._update_stats_label(scene.water_stats)
        self._water_bar.setVisible(bool(scene.has_water))

    def _update_stats_label(self, stats: dict[str, float] | None) -> None:
        if not stats or stats.get("flooded_area_m2", 0.0) <= 0.0:
            if self._scene is not None:
                n_tris = int(self._scene.terrain_indices.size // 3)
                self._stats_lbl.setText(
                    f"Z: {self._scene.z_min:.1f}–{self._scene.z_max:.1f} m · {n_tris:,} tris"
                )
            return
        area_ha = stats["flooded_area_m2"] / 10000.0
        vol = stats["total_volume_m3"]
        max_d = stats["max_depth_m"]
        self._stats_lbl.setText(
            f"Flooded: {area_ha:.2f} ha · Vol: {vol:,.0f} m³ · Max Depth: {max_d:.2f} m"
        )

    def _on_play_toggled(self, checked: bool) -> None:
        self._play_btn.setText(t("Pause") if checked else t("Play"))
        self._canvas.set_playing(checked)

    def _on_water_level_changed(self, val: int) -> None:
        offset_m = val * 0.1
        sign = "+" if offset_m >= 0 else ""
        self._water_val_lbl.setText(f"{sign}{offset_m:.1f} m")
        stats = self._canvas.set_water_level_offset(offset_m)
        self._update_stats_label(stats)
        if stats.get("flooded_area_m2", 0.0) > 0:
            self._canvas.set_playing(self._play_btn.isChecked())

    def _on_z_changed(self, val: int) -> None:
        scale = val * 0.1
        self._z_val_lbl.setText(f"{scale:.1f}x")
        self._canvas.z_scale = scale
        self._canvas.update()

    def _on_mode_changed(self, _idx: int) -> None:
        self._canvas.color_mode = int(self._mode_combo.currentData() or 0)
        self._canvas.update()

    def _on_arrows_toggled(self, checked: bool) -> None:
        self._canvas.show_arrows = bool(checked)
        self._canvas.update()

    def _on_arrow_style_changed(self, _val: int) -> None:
        self._canvas.arrow_density = int(self._arrow_density_slider.value())
        self._canvas.arrow_size = float(self._arrow_size_slider.value()) * 0.1
        self._canvas._dirty_water = True
        self._canvas.update()

    def _on_wire_toggled(self, checked: bool) -> None:
        self._canvas.wireframe = bool(checked)
        self._canvas.update()

    def _on_probe(
        self,
        wx: float,
        wy: float,
        tz: float,
        depth: float,
        speed: float,
        az_deg: float | None,
    ) -> None:
        txt = f"X: {wx:,.2f}  Y: {wy:,.2f}  Z: {tz:.2f} m"
        if depth > 0.005:
            txt += f"  |  Depth: {depth:.2f} m  |  Flow: {speed:.2f} m/s"
            if az_deg is not None:
                txt += f" ({az_deg:.0f}°)"
        self._probe_lbl.setText(txt)


for _kind in ("mesh_3d",):
    register(_kind, Mesh3DViewer)
