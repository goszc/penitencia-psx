"""Procedural PSX-style generator: Medieval Castle on a Rocky Island.

Targets authentic PlayStation 1 budgets:
  * ~17k triangles for the whole scene (versus 500k+ in a modern PBR model)
  * 32x32 / 64x64 4-bit (<=16 colour) nearest-filtered textures
  * flat-shaded faceted geometry, vertex colours for baked AO/moss/strata
  * no normal maps, no roughness maps, no chamfers, no bevels

Output: castle_island.glb (glTF 2.0 binary) with NEAREST sampler filtering.
"""

from __future__ import annotations

import json
import math
import os
import struct
import time
import numpy as np
import trimesh
from trimesh.visual.material import PBRMaterial

from textures import generate_all_textures

# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------

def C(r: int, g: int, b: int) -> np.ndarray:
    return np.array([r, g, b], dtype=np.float32) / 255.0


WHITE = np.array([1.0, 1.0, 1.0], dtype=np.float32)
MOSS = C(176, 214, 160)
MOSS_DARK = C(150, 196, 140)
WET = C(126, 158, 178)
DIRT = C(164, 94, 62)          # terra roxa - red earth roads of the interior


def tint_white(rng, base: float = 0.96, spread: float = 0.05, warm: float = 0.0) -> np.ndarray:
    b = float(rng.uniform(base - spread, base + spread))
    w = warm + float(rng.uniform(-0.02, 0.03))
    return np.clip(np.array([b + w, b, b - w * 0.7], dtype=np.float32), 0.0, 1.0)


def hash01(a: np.ndarray) -> np.ndarray:
    """Deterministic pseudo-random in [0,1) from arrays."""
    x = np.sin(a * 12.9898 + 78.233) * 43758.5453
    return x - np.floor(x)


def mixc(a: np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
    t = np.asarray(t)
    if t.ndim == 1 and a.ndim == 2:
        t = t[:, None]
    return a * (1.0 - t) + b * t


# ---------------------------------------------------------------------------
# Mesh accumulation & PSX finalisation
# ---------------------------------------------------------------------------

class Group:
    """Accumulates parts sharing one material & shading mode (flat by default)."""

    def __init__(self, name: str, material: PBRMaterial, flat: bool = True,
                 tile_m: float = 4.0, uv_mode: str = "planar3"):
        self.name = name
        self.material = material
        self.flat = flat
        self.tile_m = tile_m
        self.uv_mode = uv_mode
        self.parts: list[tuple] = []

    def add(self, vertices, faces, uv=None, color=None, alpha=None) -> None:
        v = np.asarray(vertices, dtype=np.float64)
        f = np.asarray(faces, dtype=np.int64)
        if len(v) == 0 or len(f) == 0:
            return
        self.parts.append((v, f,
                           None if uv is None else np.asarray(uv, dtype=np.float32),
                           color, alpha))

    @property
    def tri_count(self) -> int:
        return sum(len(p[1]) for p in self.parts)


def _triplanar_uv(v3: np.ndarray, tile_m: float) -> np.ndarray:
    """Per-triangle dominant-axis planar projection in metres (v3 = 3F corners)."""
    v0, v1, v2 = v3[0::3], v3[1::3], v3[2::3]
    fn = np.cross(v1 - v0, v2 - v0)
    dom = np.argmax(np.abs(fn), axis=1)
    uv = np.empty((len(v3), 2), dtype=np.float32)
    inv = 1.0 / max(tile_m, 1e-4)
    for axis, (ci, cj) in enumerate(((2, 1), (0, 2), (0, 1))):
        m = np.repeat(dom == axis, 3)
        uv[m, 0] = v3[m, ci] * inv
        uv[m, 1] = v3[m, cj] * inv
    return uv


def finalize(group: Group) -> trimesh.Trimesh:
    vs, fs, uvs, cols, alphas = [], [], [], [], []
    v_off = 0
    for (v, f, uv, color, alpha) in group.parts:
        F = len(f)
        if group.flat:
            corner = f.reshape(-1)
            v3 = v[corner]
            f3 = np.arange(len(corner)).reshape(-1, 3) + v_off
            if uv is not None:
                uv3 = uv[corner]
            elif group.uv_mode == "planar3":
                uv3 = _triplanar_uv(v3, group.tile_m)
            elif group.uv_mode == "planar_xz":
                uv3 = np.stack([v3[:, 0] / group.tile_m, v3[:, 2] / group.tile_m], axis=-1).astype(np.float32)
            else:
                uv3 = np.zeros((len(corner), 2), dtype=np.float32)
            if color is None:
                c3 = np.ones((len(corner), 3), dtype=np.float32)
            elif isinstance(color, np.ndarray) and color.ndim == 2:
                c3 = np.repeat(np.asarray(color, dtype=np.float32), 3, axis=0)
            else:
                c3 = np.tile(np.asarray(color, dtype=np.float32), (len(corner), 1))
            a3 = alpha[corner] if alpha is not None else np.ones(len(corner), dtype=np.float32)
            vs.append(v3); fs.append(f3); uvs.append(uv3); cols.append(c3); alphas.append(a3)
            v_off += len(corner)
        else:
            if uv is not None:
                uv_v = uv
            elif group.uv_mode == "planar_xz":
                uv_v = np.stack([v[:, 0] / group.tile_m, v[:, 2] / group.tile_m], axis=-1).astype(np.float32)
            else:
                uv_v = np.zeros((len(v), 2), dtype=np.float32)
            if color is None:
                c_v = np.ones((len(v), 3), dtype=np.float32)
            elif isinstance(color, np.ndarray) and color.ndim == 2:
                c_v = np.asarray(color, dtype=np.float32)
            else:
                c_v = np.tile(np.asarray(color, dtype=np.float32), (len(v), 1))
            a_v = alpha if alpha is not None else np.ones(len(v), dtype=np.float32)
            vs.append(v); fs.append(f + v_off); uvs.append(uv_v); cols.append(c_v); alphas.append(a_v)
            v_off += len(v)

    verts = np.vstack(vs)
    faces = np.vstack(fs)
    uv = np.vstack(uvs).astype(np.float32)
    colors = np.clip(np.vstack(cols), 0.0, 1.0)
    alpha = np.clip(np.concatenate(alphas), 0.0, 1.0)

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=group.material)
    rgba = np.concatenate([colors * 255.0, (alpha * 255.0)[:, None]], axis=1).astype(np.uint8)
    mesh.visual.vertex_attributes["color"] = rgba
    _ = mesh.vertex_normals  # populate cache so the exporter writes NORMAL
    return mesh


# ---------------------------------------------------------------------------
# Low-poly geometry helpers
# ---------------------------------------------------------------------------

def rot_y_matrix(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def place(v: np.ndarray, rot_y: float, offset) -> np.ndarray:
    return v @ rot_y_matrix(rot_y).T + np.asarray(offset, dtype=np.float64)


def box(center, size, rot_y: float = 0.0, max_edge: float = 3.6) -> tuple[np.ndarray, np.ndarray]:
    """Axis-aligned (optionally Y-rotated around its own centre) box, automatically
    subdivided so no triangle spans more than ~max_edge metres.

    PS1 hardware used affine texture mapping with no perspective correction, so
    developers split large surfaces (floors, walls) into small polygons to keep
    the texture swim subtle. Small boxes still produce just 12 triangles."""
    sx, sy, sz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    nx = max(1, int(math.ceil(size[0] / max_edge)))
    ny = max(1, int(math.ceil(size[1] / max_edge)))
    nz = max(1, int(math.ceil(size[2] / max_edge)))
    verts: list[np.ndarray] = []
    faces: list[list[int]] = []

    def grid_face(origin, u_vec, v_vec, nu: int, nv: int, normal) -> None:
        base = len(verts)
        o = np.asarray(origin, dtype=np.float64)
        u = np.asarray(u_vec, dtype=np.float64)
        v = np.asarray(v_vec, dtype=np.float64)
        for iv in range(nv + 1):
            for iu in range(nu + 1):
                verts.append(o + u * (iu / nu) + v * (iv / nv))
        nref = np.asarray(normal, dtype=np.float64)
        for iv in range(nv):
            for iu in range(nu):
                a = base + iv * (nu + 1) + iu
                b = a + 1
                c = a + (nu + 1) + 1
                d = a + (nu + 1)
                nrm = np.cross(verts[b] - verts[a], verts[c] - verts[a])
                if np.dot(nrm, nref) < 0.0:
                    faces.extend([[a, c, b], [a, d, c]])
                else:
                    faces.extend([[a, b, c], [a, c, d]])

    grid_face((-sx, sy, -sz), (2 * sx, 0, 0), (0, 0, 2 * sz), nx, nz, (0, 1, 0))
    grid_face((-sx, -sy, -sz), (2 * sx, 0, 0), (0, 0, 2 * sz), nx, nz, (0, -1, 0))
    grid_face((sx, -sy, -sz), (0, 0, 2 * sz), (0, 2 * sy, 0), nz, ny, (1, 0, 0))
    grid_face((-sx, -sy, -sz), (0, 0, 2 * sz), (0, 2 * sy, 0), nz, ny, (-1, 0, 0))
    grid_face((-sx, -sy, sz), (2 * sx, 0, 0), (0, 2 * sy, 0), nx, ny, (0, 0, 1))
    grid_face((-sx, -sy, -sz), (2 * sx, 0, 0), (0, 2 * sy, 0), nx, ny, (0, 0, -1))

    v = np.array(verts, dtype=np.float64)
    if rot_y != 0.0:
        v = v @ rot_y_matrix(rot_y).T
    v = v + np.asarray(center, dtype=np.float64)
    return v, np.array(faces, dtype=np.int64)


def revolve(profile, segments: int, center=(0.0, 0.0, 0.0), phase: float = 0.0,
            cap_bottom: bool = True, cap_top: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Low-poly surface of revolution around Y. profile = [(radius, y), ...] bottom->top."""
    verts: list[list[float]] = []
    rings: list[list[int]] = []
    angles = [2.0 * math.pi * s / segments + phase for s in range(segments)]
    for (r, y) in profile:
        if r <= 1e-7:
            rings.append([len(verts)])
            verts.append([0.0, float(y), 0.0])
        else:
            ring = []
            for a in angles:
                ring.append(len(verts))
                verts.append([r * math.cos(a), float(y), r * math.sin(a)])
            rings.append(ring)
    faces: list[list[int]] = []

    def orient(a: int, b: int, c: int, ref: np.ndarray) -> None:
        va, vb, vc = verts[a], verts[b], verts[c]
        n = np.cross(np.array(vb) - np.array(va), np.array(vc) - np.array(va))
        if np.dot(n, ref) < 0.0:
            faces.append([a, c, b])
        else:
            faces.append([a, b, c])

    for i in range(len(profile) - 1):
        r0, y0 = profile[i]
        r1, y1 = profile[i + 1]
        dr, dy = r1 - r0, y1 - y0
        lo, hi = rings[i], rings[i + 1]
        for s in range(segments):
            s2 = (s + 1) % segments
            am = 0.5 * (angles[s] + angles[s2]) if s != segments - 1 else angles[s] + math.pi / segments
            radial = np.array([math.cos(am), 0.0, math.sin(am)])
            ref = radial * dy + np.array([0.0, -dr, 0.0])
            if len(lo) == 1 and len(hi) == 1:
                continue
            if len(lo) == 1:
                orient(lo[0], hi[s], hi[s2], ref)
            elif len(hi) == 1:
                orient(lo[s], lo[s2], hi[0], ref)
            else:
                orient(lo[s], lo[s2], hi[s2], ref)
                orient(lo[s], hi[s2], hi[s], ref)
    if cap_bottom and profile[0][0] > 1e-6:
        ring = rings[0]
        ci = len(verts)
        verts.append([0.0, float(profile[0][1]), 0.0])
        for s in range(segments):
            orient(ci, ring[s], ring[(s + 1) % segments], np.array([0.0, -1.0, 0.0]))
    if cap_top and profile[-1][0] > 1e-6:
        ring = rings[-1]
        ci = len(verts)
        verts.append([0.0, float(profile[-1][1]), 0.0])
        for s in range(segments):
            orient(ci, ring[s], ring[(s + 1) % segments], np.array([0.0, 1.0, 0.0]))
    v_arr = np.array(verts, dtype=np.float64) + np.asarray(center, dtype=np.float64)
    return v_arr, np.array(faces, dtype=np.int64)


def hull_mesh(points) -> tuple[np.ndarray, np.ndarray]:
    h = trimesh.convex.convex_hull(np.asarray(points, dtype=np.float64))
    return np.asarray(h.vertices, dtype=np.float64), np.asarray(h.faces, dtype=np.int64)


def face_centroids(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    return (v[f[:, 0]] + v[f[:, 1]] + v[f[:, 2]]) / 3.0


def face_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    ln = np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    return n / ln


def orient_up(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Flip faces whose normal points downward (for heightfields)."""
    n = face_normals(v, f)
    f = f.copy()
    flip = n[:, 1] < 0.0
    f[flip] = f[flip][:, ::-1]
    return f


def jitter_verts(v: np.ndarray, amp: float, seed: int, freq: float = 1.0) -> np.ndarray:
    p = seed * 0.731
    x, y, z = v[:, 0] * freq, v[:, 1] * freq, v[:, 2] * freq
    dx = (np.sin(x * 1.37 + p) * np.cos(y * 1.73 - p) * np.sin(z * 1.19 + p * 0.5)) * amp
    dy = (np.sin(x * 3.11 - y * 2.41 + p * 1.3) * np.cos(z * 2.89 + x * 1.11)) * amp * 0.7
    dz = (np.cos(y * 5.17 + z * 4.73 - x * 3.61 + p * 2.1)) * amp
    out = v.copy()
    out[:, 0] += dx
    out[:, 1] += dy * 0.6
    out[:, 2] += dz
    return out


def arch_blocks(center, radius: float, thickness: float, depth: float, segments: int,
                gothic: bool = False, rot_y: float = 0.0, seed: int = 1,
                jitter: float = 0.0) -> list[tuple[np.ndarray, np.ndarray]]:
    """Chunky voussoir blocks forming a semicircular or pointed arch in the local XY plane."""
    rot = rot_y_matrix(rot_y)
    c_arr = np.asarray(center, dtype=np.float64)
    rng = np.random.default_rng(seed)

    def pt(t: float):
        if not gothic:
            ang = (1.0 - (t + 1.0) * 0.5) * math.pi
            return radius * math.cos(ang), radius * math.sin(ang)
        s = abs(t)
        off = radius * 0.45
        r_arc = radius + off
        max_ang = math.acos(off / r_arc)
        ang = (1.0 - s) * max_ang
        px = r_arc * math.cos(ang) - off
        py = r_arc * math.sin(ang)
        return (-px if t < 0 else px), py

    blocks = []
    for i in range(segments):
        t0 = -1.0 + 2.0 * i / segments
        t1 = -1.0 + 2.0 * (i + 1) / segments
        x0, y0 = pt(t0)
        x1, y1 = pt(t1)
        xm, ym = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        seg_len = math.hypot(x1 - x0, y1 - y0) * 1.06
        ang_seg = math.atan2(y1 - y0, x1 - x0)
        bv, bf = box((0.0, 0.0, 0.0), (seg_len, thickness, depth))
        cz, sz = math.cos(ang_seg), math.sin(ang_seg)
        rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
        bv = bv @ rz.T
        bv[:, 0] += xm
        bv[:, 1] += ym
        if jitter > 0.0:
            bv += rng.uniform(-jitter, jitter, bv.shape)
        bv = bv @ rot.T + c_arr
        blocks.append((bv, bf))
    return blocks


def moss_height_tint(v: np.ndarray, f: np.ndarray, y0: float, y1: float, seed: float = 0.0,
                     moss=MOSS, strength: float = 0.9) -> np.ndarray:
    """Per-face tint: mossy/damp near y0, clean stone above y1."""
    cen = face_centroids(v, f)
    t = np.clip((y1 - cen[:, 1]) / max(y1 - y0, 1e-3), 0.0, 1.0)
    wn = 0.5 + 0.5 * np.sin(cen[:, 0] * 0.55 + seed * 1.7) * np.cos(cen[:, 2] * 0.63 - seed * 0.9)
    m = np.clip(t * (0.45 + 0.85 * wn), 0.0, 1.0) * strength
    base = 0.90 + 0.10 * np.clip(wn + 0.25 * np.sin(cen[:, 1] * 0.9 + seed), 0.0, 1.0)
    cols = mixc(WHITE[None, :], np.asarray(moss, dtype=np.float32)[None, :], m) * base[:, None]
    return np.clip(cols, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Island heightfield (same layout as the original PBR version)
# ---------------------------------------------------------------------------

def smoothstep(e0: float, e1: float, x):
    t = np.clip((x - e0) / max(e1 - e0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def fbm2(x, z, seed: int = 42):
    acc = np.zeros_like(x, dtype=np.float64)
    amp, freq, ang = 0.55, 0.022, 0.52
    for i in range(5):
        c = math.cos(ang * i + seed * 0.13)
        s = math.sin(ang * i + seed * 0.13)
        xr = x * c - z * s
        zr = x * s + z * c
        n = (np.sin(xr * freq + i * 1.7 + np.cos(zr * freq * 0.8 + i)) *
             np.cos(zr * freq * 1.13 - i * 0.9 + np.sin(xr * freq * 0.7)))
        acc += amp * n
        freq *= 2.07
        amp *= 0.52
    return acc


def terrain_h(x, z):
    """Vectorised island elevation. Sea level Y=0, central plateau Y=30."""
    x = np.asarray(x, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    r = np.sqrt(x * x + z * z)
    ang = np.arctan2(x, z)  # 0 = +Z (south cove)

    warp = (7.5 * np.sin(ang * 3.0 + 0.4) + 4.5 * np.cos(ang * 5.0 - 1.1)
            + 6.0 * fbm2(x * 0.7, z * 0.7, seed=11))
    rw = r + warp
    outer_cliff = 1.0 - smoothstep(82.0, 104.0, rw)
    mid_cliff = 1.0 - smoothstep(54.0, 74.0, rw)
    base_h = -15.0 + outer_cliff * 25.0 + mid_cliff * 20.0
    detail = fbm2(x, z, seed=77) * (6.5 * outer_cliff + 1.5)
    h = base_h + detail

    step = 3.2
    terraced = np.floor(h / step) * step + smoothstep(0.15, 0.85, (h / step) % 1.0) * step
    h = 0.60 * h + 0.40 * terraced

    cove_ang = np.exp(-((ang / 0.36) ** 2))
    cove_rad = smoothstep(54.0, 68.0, r) * (1.0 - smoothstep(98.0, 118.0, r))
    cove_mask = cove_ang * cove_rad
    beach_target = 3.2 - 3.6 * smoothstep(64.0, 96.0, r) + fbm2(x * 1.4, z * 1.4, seed=19) * 0.6
    h = h * (1.0 - cove_mask * 0.92) + beach_target * (cove_mask * 0.92)

    ravine_x = np.exp(-((x / 6.5) ** 2))
    ravine_z = np.exp(-(((z - 46.5) / 4.2) ** 2))
    h -= 9.5 * ravine_x * ravine_z

    plateau_mask = 1.0 - smoothstep(41.5, 51.5, r)
    plateau_with_ravine = plateau_mask * (1.0 - 0.85 * ravine_x * ravine_z)
    h = h * (1.0 - plateau_with_ravine) + 30.0 * plateau_with_ravine

    edge_fade = 1.0 - smoothstep(102.0, 122.0, r)
    h = -15.0 * (1.0 - edge_fade) + h * edge_fade
    return h


EXTENT = 124.0
GRID_N = 48
Y_PLAT = 30.0

# ---------------------------------------------------------------------------
# Castle layout
# ---------------------------------------------------------------------------

def castle_points() -> list[tuple[float, float]]:
    specs = [
        (math.radians(28.0), 38.0),    # 0: SE
        (math.radians(88.0), 40.5),    # 1: E
        (math.radians(146.0), 38.5),   # 2: NE
        (math.radians(208.0), 39.5),   # 3: NW
        (math.radians(270.0), 37.5),   # 4: W
        (math.radians(332.0), 38.0),   # 5: SW
    ]
    return [(r * math.sin(a), r * math.cos(a)) for a, r in specs]


CASTLE_POLY = castle_points()
# gate wall midpoint (between vertex 5 and vertex 0)
GATE_CENTER = np.array([0.0, Y_PLAT, 0.5 * (CASTLE_POLY[5][1] + CASTLE_POLY[0][1])], dtype=np.float64)


def points_in_poly(px, pz, poly) -> np.ndarray:
    inside = np.zeros(px.shape, dtype=bool)
    n = len(poly)
    for i in range(n):
        x1, z1 = poly[i]
        x2, z2 = poly[(i + 1) % n]
        cond = ((z1 > pz) != (z2 > pz)) & (px < (x2 - x1) * (pz - z1) / (z2 - z1 + 1e-12) + x1)
        inside ^= cond
    return inside


def stair_center_x(t):
    """Straight ceremonial axis: gate -> bridge -> stairs -> quay -> pier (x = 0)."""
    return t * 0.0


# ---------------------------------------------------------------------------
# Terrain biome colours (terrain_detail texture is neutral grey, colour comes
# entirely from per-face vertex colours - very PS1 / Spyro-like)
# ---------------------------------------------------------------------------

GRASS = [C(52, 86, 40), C(66, 104, 46), C(82, 122, 52), C(102, 136, 62), C(120, 142, 70)]
SAND = [C(128, 108, 74), C(154, 132, 90), C(178, 156, 108), C(196, 176, 128), C(212, 194, 146)]
ROCK_STRATA = [C(112, 106, 98), C(132, 124, 112), C(96, 94, 98), C(146, 136, 118), C(108, 102, 96), C(124, 114, 100)]
WET_ROCK = [C(46, 58, 64), C(58, 74, 80), C(52, 72, 64), C(66, 86, 82)]
UNDERWATER = [C(34, 66, 74), C(42, 82, 86), C(36, 72, 70), C(52, 92, 88)]
COURT = [C(128, 120, 100), C(146, 136, 114), C(112, 106, 92), C(158, 148, 124)]


def _stops(stops: list[np.ndarray], t: np.ndarray) -> np.ndarray:
    """Piecewise-linear colour ramp lookup for t in [0,1]."""
    pal = np.stack(stops, axis=0)
    x = np.clip(t, 0.0, 1.0) * (len(stops) - 1)
    i0 = np.floor(x).astype(int)
    i1 = np.minimum(i0 + 1, len(stops) - 1)
    f = (x - i0)[:, None]
    return pal[i0] * (1.0 - f) + pal[i1] * f


def terrain_face_colors(kind: str, fc: np.ndarray, fn: np.ndarray) -> np.ndarray:
    F = len(fc)
    x, y, z = fc[:, 0], fc[:, 1], fc[:, 2]
    n1 = fbm2(x * 1.8 + 3.1, z * 1.8 - 1.7, seed=123) * 0.5 + 0.5      # 0..1 medium patches
    n2 = fbm2(x * 0.55 - 7.3, z * 0.55 + 4.9, seed=57) * 0.5 + 0.5      # 0..1 large patches
    n3 = fbm2(x * 4.1 + 11.0, z * 4.1 + 2.0, seed=91) * 0.5 + 0.5
    jit = 0.92 + 0.14 * hash01(np.arange(F, dtype=np.float64) * 1.37 + 5.0)
    slope = np.degrees(np.arccos(np.clip(fn[:, 1], -1.0, 1.0)))
    r = np.sqrt(x * x + z * z)
    fang = np.degrees(np.arctan2(x, z))

    # red-earth road following the staircase corridor + ring road around the plateau
    t_path = (z - 57.5) / 36.0
    path_valid = (t_path > -0.02) & (t_path < 1.12) & (y > 1.2) & (y < 30.5)
    path_dist = np.abs(x - stair_center_x(np.clip(t_path, 0.0, 1.1)))
    ring_mask = (r > 44.4 + 1.2 * (n2 - 0.5)) & (r < 49.8 + 1.2 * (n1 - 0.5)) & (y > 5.0) & (slope < 34.0)
    path_mask = ((path_valid & (path_dist < 3.6 + 1.2 * n1) & (r > 48.0)) | ring_mask)

    if kind == "areia_costa":
        t = np.clip(0.25 + 0.45 * n1 + 0.25 * n2 + 0.12 * (y / 3.0), 0.0, 1.0)
        cols = _stops(SAND, t)
        wet_edge = smoothstep(1.1, -0.4, y) * 0.55
        cols = mixc(cols, cols * C(170, 160, 150) / 1.0 * 0.62, wet_edge)
        cols = mixc(cols, cols * 0.6 + UNDERWATER[2] * 0.4, smoothstep(0.2, -0.8, y))
        cols = mixc(cols, np.tile(DIRT, (F, 1)), path_mask * 0.6)

    elif kind == "rocha_umida":
        t = np.clip(0.2 + 0.5 * n1 + 0.3 * n3, 0.0, 1.0)
        wet = _stops(WET_ROCK, t)
        algae = (n2 > 0.55) & (y > -0.5) & (y < 2.2)
        wet[algae] = mixc(wet[algae], np.tile(C(58, 92, 58), (int(algae.sum()), 1)), 0.5)
        # transition to dry rock near the top of the band
        dry = _stops(ROCK_STRATA, np.clip(0.3 + 0.5 * n1, 0.0, 1.0))
        cols = mixc(wet, dry, smoothstep(1.5, 2.75, y))
        # deep underwater faces
        uw = y < -0.9
        if uw.any():
            deep = _stops(UNDERWATER, np.clip(0.5 + 0.4 * n1 - 0.05 * (y + 4.0), 0.0, 1.0))
            cols[uw] = deep[uw]
        cols = mixc(cols, np.tile(DIRT, (F, 1)) * 0.8, path_mask * 0.45)

    elif kind == "relva_planalto":
        t = np.clip(0.18 + 0.5 * n1 + 0.32 * n2, 0.0, 1.0)
        cols = _stops(GRASS, t)
        # dry / yellow patches
        dry = smoothstep(0.58, 0.82, n2 * 0.6 + n1 * 0.4)
        cols = mixc(cols, np.tile(C(128, 128, 74), (F, 1)), dry * 0.55)
        # rocky transition near slope edges
        rockc = _stops(ROCK_STRATA, np.clip(0.25 + 0.5 * n1, 0.0, 1.0))
        cols = mixc(cols, rockc, smoothstep(19.0, 28.0, slope) * 0.7)
        # dirt path blend
        cols = mixc(cols, np.tile(DIRT, (F, 1)), path_mask * 0.75)
        # castle courtyard = worn cobble / packed earth (checker-ish patches)
        in_court = points_in_poly(x, z, CASTLE_POLY) & (y > 29.0)
        if in_court.any():
            ci = np.floor((x + n1 * 1.3) / 2.6).astype(int) + np.floor((z + n2 * 1.3) / 2.6).astype(int)
            t2 = np.clip(0.35 + 0.25 * n3 + 0.3 * (ci % 2) * 0.7 + 0.12 * (n1 - 0.5), 0.0, 1.0)
            courtc = _stops(COURT, t2)
            cols[in_court] = courtc[in_court]

    else:  # ilha_rocha: cliffs, ledges, slopes, seafloor
        phase = (y + n1 * 2.8) / 3.4
        band = np.floor(phase).astype(int) % len(ROCK_STRATA)
        rockc = np.stack(ROCK_STRATA, axis=0)[band]
        # dark seam at the bottom of each stratum band
        seam = (phase - np.floor(phase)) < 0.18
        rockc = rockc * (1.0 - 0.26 * seam)[:, None]
        rockc = rockc * (0.86 + 0.22 * n3)[:, None]
        # sunlit / mossy ledges on upward faces
        ledge = np.clip((fn[:, 1] - 0.5) / 0.35, 0.0, 1.0) * smoothstep(4.5, 7.5, y)
        ledgec = np.tile(C(92, 122, 62), (F, 1)) * (0.8 + 0.35 * n1)[:, None]
        rockc = mixc(rockc, ledgec, ledge * 0.72)
        # mossy band right above the wet zone
        mossy = smoothstep(2.4, 3.3, y) * smoothstep(6.5, 4.0, y) * (0.35 + 0.65 * n1)
        rockc = mixc(rockc, rockc * np.array([0.72, 0.9, 0.62], dtype=np.float32), np.clip(mossy, 0, 1) * 0.75)
        # dark wet band near the waterline
        wetb = smoothstep(3.4, 1.2, y) * 0.7
        rockc = mixc(rockc, rockc * np.array([0.48, 0.58, 0.66], dtype=np.float32), wetb)
        cols = rockc
        # underwater seafloor
        uw = y < -0.6
        if uw.any():
            deep = _stops(UNDERWATER, np.clip(0.45 + 0.4 * n1 + 0.06 * (y + 10.0), 0.0, 1.0))
            cols[uw] = deep[uw]
        # dirt path
        cols = mixc(cols, np.tile(DIRT, (F, 1)) * 0.85, path_mask * 0.6)

    return np.clip(cols * jit[:, None], 0.0, 1.0)


def build_island(groups: dict[str, Group], grid_n: int = GRID_N, extent: float = EXTENT) -> None:
    n = grid_n
    xs = np.linspace(-extent, extent, n)
    zs = np.linspace(-extent, extent, n)
    gx, gz = np.meshgrid(xs, zs, indexing="xy")
    gy = terrain_h(gx, gz)
    verts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)

    # organic jitter outside the castle plateau
    rr = np.sqrt(verts[:, 0] ** 2 + verts[:, 2] ** 2)
    jmask = smoothstep(44.0, 54.0, rr)
    jv = jitter_verts(verts, amp=0.55, seed=901, freq=0.33)
    verts = verts * (1.0 - jmask[:, None]) + jv * jmask[:, None]

    idx = np.arange(n * n).reshape(n, n)
    i00 = idx[:-1, :-1].ravel()
    i10 = idx[:-1, 1:].ravel()
    i01 = idx[1:, :-1].ravel()
    i11 = idx[1:, 1:].ravel()
    faces = np.vstack([np.stack([i00, i01, i10], axis=-1), np.stack([i10, i01, i11], axis=-1)])

    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn /= (np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12)
    slope = np.degrees(np.arccos(np.clip(fn[:, 1], -1.0, 1.0)))
    fc = (v0 + v1 + v2) / 3.0
    fx, fy, fz = fc[:, 0], fc[:, 1], fc[:, 2]
    fang = np.degrees(np.arctan2(fx, fz))

    in_cove = np.abs(fang) < 31.0
    is_sand = in_cove & (slope < 27.0) & (fy >= -0.9) & (fy < 2.9)
    is_wet = (~is_sand) & (fy > -4.2) & (fy < 2.9)
    is_grass = (~is_sand) & (~is_wet) & (slope < 27.0) & (fy >= 3.2)
    is_rock = ~(is_sand | is_wet | is_grass)

    for gname, kind, mask in (
        ("areia_costa", "areia_costa", is_sand),
        ("rocha_umida", "rocha_umida", is_wet),
        ("relva_planalto", "relva_planalto", is_grass),
        ("ilha_rocha", "ilha_rocha", is_rock),
    ):
        f_sub = faces[mask]
        if len(f_sub) == 0:
            continue
        cols = terrain_face_colors(kind, fc[mask], fn[mask])
        groups[gname].add(verts, f_sub, color=cols)


# ---------------------------------------------------------------------------
# Windows (pane quad + chunky hood / gothic pointed hood)
# ---------------------------------------------------------------------------

def add_window(groups: dict[str, Group], pos, rot_y: float, width: float, height: float,
               gothic: bool = False, lit: bool = True, seed: int = 0) -> None:
    rot = rot_y_matrix(rot_y)
    c = np.asarray(pos, dtype=np.float64)
    w, h = width, height
    z = 0.07

    # emissive (or dark) pane quad
    pv = np.array([[-w / 2, -h / 2, z], [w / 2, -h / 2, z], [w / 2, h / 2, z], [-w / 2, h / 2, z]])
    pf = np.array([[0, 1, 2], [0, 2, 3]])
    puv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    pv = pv @ rot.T + c
    groups["janelas_iluminadas" if lit else "grade_ferro"].add(pv, pf, uv=puv, color=WHITE)

    tint = tint_white(np.random.default_rng(seed + 3), 0.97, 0.03)
    if gothic:
        hw = w / 2 + 0.24
        pts = [(-hw, h / 2 + 0.02, 0.0), (-hw, h / 2 + 0.36, 0.0), (0.0, h / 2 + 0.36 + w * 0.72, 0.0),
               (hw, h / 2 + 0.36, 0.0), (hw, h / 2 + 0.02, 0.0),
               (-hw, h / 2 + 0.02, 0.40), (-hw, h / 2 + 0.36, 0.40), (0.0, h / 2 + 0.36 + w * 0.72, 0.40),
               (hw, h / 2 + 0.36, 0.40), (hw, h / 2 + 0.02, 0.40)]
        hv, hf = hull_mesh(pts)
        groups["detalhes_pedra"].add(hv @ rot.T + c, hf, color=tint)
    else:
        hv, hf = box((0.0, h / 2 + 0.16, 0.16), (w + 0.5, 0.34, 0.42))
        groups["detalhes_pedra"].add(hv @ rot.T + c, hf, color=tint)


# ---------------------------------------------------------------------------
# Curtain walls, merlons, towers, banners
# ---------------------------------------------------------------------------

def add_banner(groups: dict[str, Group], pole_top, length: float, height: float, seed: int) -> None:
    """Low-poly flag (6x2 grid). Alpha channel stores the wave weight (0 at pole -> 1 at tip)."""
    nx, ny = 6, 2
    px, py, pz = pole_top
    ang = 0.5 + seed * 0.17
    ca, sa = math.cos(ang), math.sin(ang)
    verts, uvs, alphas = [], [], []
    for j in range(ny + 1):
        v = j / ny
        for i in range(nx + 1):
            u = i / nx
            taper = 1.0 - 0.5 * u
            ly = -v * height * taper
            lx = u * length
            sag = -0.12 * u * u * height
            verts.append([px + lx * ca, py + ly + sag, pz + lx * sa])
            uvs.append([u, 1.0 - v])
            alphas.append(u)
    faces = []
    for j in range(ny):
        for i in range(nx):
            a = j * (nx + 1) + i
            b = a + 1
            c = (j + 1) * (nx + 1) + i + 1
            d = (j + 1) * (nx + 1) + i
            faces.append([a, b, c])
            faces.append([a, c, d])
    groups["bandeiras"].add(np.array(verts), np.array(faces), uv=np.array(uvs, dtype=np.float32),
                            color=WHITE, alpha=np.array(alphas, dtype=np.float32))


def build_walls_and_towers(groups: dict[str, Group]) -> None:
    rng = np.random.default_rng(11)
    pts = CASTLE_POLY
    n = len(pts)
    wall_h = 10.0
    wall_t = 3.0
    for i in range(n):
        x0, z0 = pts[i]
        x1, z1 = pts[(i + 1) % n]
        dx, dz = x1 - x0, z1 - z0
        seg_len = math.hypot(dx, dz)
        rot_y = math.atan2(-dz, dx)
        rot = rot_y_matrix(rot_y)
        mid = np.array([(x0 + x1) * 0.5, 0.0, (z0 + z1) * 0.5])
        is_gate_wall = (i == 5)

        ts = np.linspace(0.0, 1.0, 8)
        hsamp = terrain_h(x0 + dx * ts, z0 + dz * ts)
        y_bot = float(np.min(hsamp)) - 2.0
        if is_gate_wall:
            y_bot = Y_PLAT - 2.0

        usable_len = seg_len - 8.0
        if is_gate_wall:
            gap = 7.4
            side_len = (seg_len - gap) * 0.5 - 3.2
            spans = [(-1.0, gap * 0.5 + side_len * 0.5, side_len),
                     (1.0, gap * 0.5 + side_len * 0.5, side_len)]
        else:
            spans = [(1.0, 0.0, seg_len - 6.0)]

        for sgn, cx, length in spans:
            # --- core wall (12 tris) ---
            top = Y_PLAT + wall_h
            total_h = top - y_bot
            cv, cf = box((sgn * cx, y_bot + total_h * 0.5, 0.0), (length, total_h, wall_t))
            cv = cv @ rot.T + mid
            ctr = face_centroids(cv, cf)
            ccol = np.ones((len(cf), 3), dtype=np.float32)
            # darker damp tint on faces whose centroid sits low (the long faces average mid-height)
            ccol *= (0.93 + 0.07 * hash01(ctr[:, 1] * 3.1 + ctr[:, 0]))[:, None]
            groups["muralhas"].add(cv, cf, color=ccol)

            # --- mossy plinth at the wall base (12 tris) ---
            pv, pf = box((sgn * cx, Y_PLAT + 1.1, 0.0), (length + 0.1, 2.6, wall_t + 0.42))
            pv = pv @ rot.T + mid
            base_tint = mixc(np.tile(WHITE, (len(pf), 1)), np.tile(MOSS, (len(pf), 1)),
                             np.clip(0.55 + 0.4 * np.sin(face_centroids(pv, pf)[:, 0] * 0.4), 0, 1))
            groups["muralhas"].add(pv, pf, color=base_tint)

            # --- protruding relief blocks: 2 courses (chunky ashlar panels) ---
            n_course = 2
            course_h = 2.7
            b_len = 3.8
            n_b = max(2, int(usable_len / b_len))
            for c in range(n_course):
                cy = Y_PLAT + 4.3 + c * 3.1
                for b in range(n_b):
                    bx = -usable_len * 0.5 + (b + 0.5) * (usable_len / n_b) + ((c % 2) - 0.5) * 0.7
                    if is_gate_wall and abs(bx) < 4.6:
                        continue
                    blk, bf = box((bx, cy, wall_t * 0.5 + 0.07), (b_len * 0.9, course_h, 0.26))
                    tint = tint_white(rng, 0.955, 0.045)
                    groups["muralhas"].add(blk @ rot.T + mid, bf, color=tint)

            # --- inner wall-walk + a few corbels ---
            if not is_gate_wall:
                wv, wf = box((0.0, Y_PLAT + 8.6, -wall_t * 0.5 - 0.85), (usable_len, 0.4, 1.7))
                groups["muralhas"].add(wv @ rot.T + mid, wf, color=tint_white(rng, 0.9, 0.03))
                for k in range(4):
                    kx = -usable_len * 0.5 + (k + 0.5) * (usable_len / 4)
                    cbv, cbf = box((kx, Y_PLAT + 8.1, -wall_t * 0.5 - 0.45), (0.55, 0.6, 0.95))
                    groups["detalhes_pedra"].add(cbv @ rot.T + mid, cbf, color=tint_white(rng, 0.84, 0.04))

            # --- merlons ---
            n_merl = max(3, int(usable_len / 2.5))
            for m_i in range(n_merl):
                mx = -usable_len * 0.5 + (m_i + 0.5) * (usable_len / n_merl)
                if is_gate_wall and abs(mx) < 4.6:
                    continue
                mv, mf = box((mx, Y_PLAT + wall_h + 0.72, wall_t * 0.5 - 0.34), (1.35, 1.45, 0.78))
                groups["muralhas"].add(mv @ rot.T + mid, mf, color=tint_white(rng, 0.97, 0.035))

            # --- arrow slits (dark iron quads) ---
            for s_i in range(2):
                sx = -usable_len * 0.32 + s_i * usable_len * 0.64
                if is_gate_wall and abs(sx) < 4.8:
                    continue
                slv, slf = box((sx, Y_PLAT + 6.4, wall_t * 0.5 + 0.07), (0.42, 1.55, 0.2))
                groups["grade_ferro"].add(slv @ rot.T + mid, slf, color=C(120, 124, 140))

            # --- buttresses (2 boxes each) ---
            n_butt = 2
            for b_i in range(n_butt):
                bx = -usable_len * 0.34 + b_i * usable_len * 0.68
                if is_gate_wall and abs(bx) < 5.0:
                    continue
                b1v, b1f = box((bx, Y_PLAT + 2.8, wall_t * 0.5 + 0.62), (1.5, 6.8, 1.4))
                t1 = mixc(np.tile(WHITE, (len(b1f), 1)), np.tile(MOSS, (len(b1f), 1)), 0.45)
                groups["muralhas"].add(b1v @ rot.T + mid, b1f, color=t1 * tint_white(rng, 0.94, 0.03))
                b2v, b2f = box((bx, Y_PLAT + 8.0, wall_t * 0.5 + 0.34), (1.0, 2.8, 0.85))
                groups["muralhas"].add(b2v @ rot.T + mid, b2f, color=tint_white(rng, 0.96, 0.03))

    # ---------------- 6 corner towers ----------------
    for i, (tx, tz) in enumerate(pts):
        segs = 10 if (i % 2 == 0) else 8
        phase = math.pi / segs
        tw_r = 4.7
        tw_h = 15.0
        yg = float(terrain_h(np.array([tx]), np.array([tz]))[0]) - 1.5
        base_rel = yg - Y_PLAT
        profile = [
            (tw_r + 1.3, base_rel),
            (tw_r + 0.95, 2.2),
            (tw_r, 4.6),
            (tw_r, tw_h - 1.4),
            (tw_r + 0.55, tw_h - 0.55),
            (tw_r + 0.7, tw_h),
            (tw_r - 0.6, tw_h),
        ]
        tv, tf = revolve(profile, segs, center=(tx, Y_PLAT, tz), phase=phase, cap_bottom=False, cap_top=False)
        cols = moss_height_tint(tv, tf, Y_PLAT + 1.0, Y_PLAT + 4.8, seed=i * 3.1)
        groups["torres"].add(tv, tf, color=cols)

        # crown corbel ring (flared band) for silhouette
        cv, cf = revolve([(tw_r - 0.35, tw_h - 0.25), (tw_r + 0.95, tw_h - 0.1), (tw_r + 0.95, tw_h + 0.25)],
                         segs, center=(tx, Y_PLAT, tz), phase=phase, cap_bottom=False, cap_top=False)
        groups["torres"].add(cv, cf, color=tint_white(rng, 0.95, 0.03))

        # merlons around the crown
        n_merl = 8
        for m_i in range(n_merl):
            ang = 2.0 * math.pi * m_i / n_merl + phase
            mv, mf = box((tx + (tw_r + 0.25) * math.sin(ang), Y_PLAT + tw_h + 0.95, tz + (tw_r + 0.25) * math.cos(ang)),
                         (1.3, 1.5, 0.62), rot_y=ang)
            groups["torres"].add(mv, mf, color=tint_white(rng, 0.97, 0.03))

        # conical slate roof
        h_roof = 8.5
        rr = tw_r + 0.95
        rv, rf = revolve([(rr * 0.86, -0.65), (rr, -0.15), (rr * 0.6, h_roof * 0.48), (0.0, h_roof)],
                         segs, center=(tx, Y_PLAT + tw_h + 0.9, tz), phase=phase, cap_bottom=False, cap_top=False)
        groups["telhados"].add(rv, rf, color=np.clip(tint_white(rng, 0.93, 0.04) * 1.0, 0, 1))

        # mast + pennant
        mast_y = Y_PLAT + tw_h + 0.9 + h_roof
        mv, mf = revolve([(0.12, 0.0), (0.05, 4.2)], 4, center=(tx, mast_y - 0.1, tz), phase=0.4, cap_bottom=False, cap_top=False)
        groups["grade_ferro"].add(mv, mf, color=WHITE)
        add_banner(groups, (tx, mast_y + 4.0, tz), length=3.5, height=1.4, seed=i + 1)

        # 3 arched windows facing outward
        out_ang = math.atan2(tx, tz)
        for w_i, (da, dy) in enumerate([(-0.42, 7.2), (0.42, 7.2), (0.0, 11.8)]):
            wa = out_ang + da
            wx = tx + (tw_r - 0.04) * math.sin(wa)
            wz = tz + (tw_r - 0.04) * math.cos(wa)
            add_window(groups, (wx, Y_PLAT + dy, wz), wa, width=1.15, height=2.15, gothic=(w_i == 2),
                       lit=bool(rng.random() < 0.86), seed=i * 10 + w_i)


# ---------------------------------------------------------------------------
# Central keep (Torre de Menagem)
# ---------------------------------------------------------------------------

def build_keep(groups: dict[str, Group]) -> None:
    rng = np.random.default_rng(23)
    kx, ky, kz = 0.0, Y_PLAT, -6.0
    w1, d1, h1 = 18.0, 15.0, 14.0
    w2, d2, h2 = 14.0, 12.0, 10.0
    w3, d3, h3 = 7.0, 7.0, 8.0
    y2, y3 = ky + h1, ky + h1 + h2

    # tiers + plinth
    for (cw, cd, cy, ch, tint_lo, tint_hi, seed) in (
        (w1 + 1.4, d1 + 1.4, ky + 1.3, 2.8, 0.0, 0.0, 1.0),          # mossy plinth
        (w1, d1, ky + h1 * 0.5, h1, 0.0, 0.0, 2.0),
        (w2, d2, y2 + h2 * 0.5, h2, 0.0, 0.0, 3.0),
        (w3, d3, y3 + h3 * 0.5, h3, 0.0, 0.0, 4.0),
    ):
        if seed == 1.0:
            bv, bf = box((kx, cy, kz), (cw, ch, cd))
            cols = mixc(np.tile(WHITE, (len(bf), 1)), np.tile(MOSS, (len(bf), 1)),
                        np.clip(0.45 + 0.45 * np.sin(face_centroids(bv, bf)[:, 0] * 0.5 + 1.0), 0, 1))
            groups["torre_menagem"].add(bv, bf, color=cols)
        else:
            bv, bf = box((kx, cy, kz), (cw, ch, cd))
            cols = moss_height_tint(bv, bf, ky, ky + 4.5, seed=seed) if seed == 2.0 else tint_white(rng, 0.96, 0.03)
            groups["torre_menagem"].add(bv, bf, color=cols)

    # west great-hall wing with gable roof
    wx, wz = kx - w1 * 0.5 - 4.6, kz - 0.5
    ww, wh, wd = 9.2, 8.5, 10.5
    gv, gf = box((wx, ky + wh * 0.5, wz), (ww, wh, wd))
    groups["torre_menagem"].add(gv, gf, color=moss_height_tint(gv, gf, ky, ky + 4.0, seed=7.0))
    roof_pts = [
        (wx - ww * 0.5 - 0.7, ky + wh, wz - wd * 0.5 - 0.6), (wx + ww * 0.5, ky + wh, wz - wd * 0.5 - 0.6),
        (wx - ww * 0.5 - 0.7, ky + wh, wz + wd * 0.5 + 0.6), (wx + ww * 0.5, ky + wh, wz + wd * 0.5 + 0.6),
        (wx, ky + wh + 5.2, wz - wd * 0.5 - 0.6), (wx, ky + wh + 5.2, wz + wd * 0.5 + 0.6),
    ]
    hv, hf = hull_mesh(roof_pts)
    groups["telhados"].add(hv, hf, color=tint_white(rng, 0.94, 0.03))
    add_window(groups, (wx - 1.8, ky + 5.2, wz + wd * 0.5 + 0.03), 0.0, 1.25, 2.5, gothic=True, lit=True, seed=71)
    add_window(groups, (wx + 1.8, ky + 5.2, wz + wd * 0.5 + 0.03), 0.0, 1.25, 2.5, gothic=True, lit=False, seed=72)

    # round stair turret on the NE corner
    ttx, ttz = kx + w1 * 0.5 + 0.6, kz - d1 * 0.5 - 0.2
    tv, tf = revolve([(2.3, ky - 1.5), (2.1, ky + 4.0), (2.1, ky + 21.5), (2.8, ky + 22.3), (2.1, ky + 22.3)],
                     8, center=(ttx, 0.0, ttz), phase=math.pi / 8, cap_bottom=False, cap_top=False)
    groups["torre_menagem"].add(tv, tf, color=moss_height_tint(tv, tf, ky, ky + 5.0, seed=9.0))
    rv, rf = revolve([(2.6, -0.3), (2.95, 0.15), (1.6, 2.6), (0.0, 5.2)], 8,
                     center=(ttx, ky + 22.3, ttz), phase=math.pi / 8, cap_bottom=False, cap_top=False)
    groups["telhados"].add(rv, rf, color=tint_white(rng, 0.92, 0.03))

    # corner quoins (alternating long/short blocks)
    for (cw, cd, y_lo, y_hi, nq) in ((w1, d1, ky + 2.6, y2, 4), (w2, d2, y2 + 0.4, y3, 3), (w3, d3, y3 + 0.4, y3 + h3 - 0.4, 2)):
        step = (y_hi - y_lo) / nq
        for sx in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                for q in range(nq):
                    qy = y_lo + (q + 0.5) * step
                    qx = 1.5 if (q % 2 == 0) else 0.95
                    qz = 0.95 if (q % 2 == 0) else 1.5
                    qv, qf = box((kx + sx * (cw * 0.5 - qx * 0.42), qy, kz + sz * (cd * 0.5 - qz * 0.42)),
                                 (qx, step * 0.88, qz))
                    groups["detalhes_pedra"].add(qv, qf, color=tint_white(rng, 0.96, 0.04))

    # battlements around tier 1 and tier 2 tops
    for (cw, cd, cy) in ((w1, d1, y2), (w2, d2, y3)):
        for s_z in (-1.0, 1.0):
            cnt = int(cw / 2.5)
            for mx in np.linspace(-cw * 0.5 + 1.2, cw * 0.5 - 1.2, cnt):
                mv, mf = box((kx + mx, cy + 0.7, kz + s_z * (cd * 0.5 - 0.36)), (1.35, 1.4, 0.68))
                groups["torre_menagem"].add(mv, mf, color=tint_white(rng, 0.97, 0.03))
        for s_x in (-1.0, 1.0):
            cnt = int(cd / 2.5)
            for mz in np.linspace(-cd * 0.5 + 1.2, cd * 0.5 - 1.2, cnt):
                mv, mf = box((kx + s_x * (cw * 0.5 - 0.36), cy + 0.7, kz + mz), (0.68, 1.4, 1.35))
                groups["torre_menagem"].add(mv, mf, color=tint_white(rng, 0.97, 0.03))

    # slate roofs: hip skirt around tier 3 + steep pyramid
    skirt_pts = [
        (kx - w2 * 0.5 - 0.8, y3, kz - d2 * 0.5 - 0.8), (kx + w2 * 0.5 + 0.8, y3, kz - d2 * 0.5 - 0.8),
        (kx + w2 * 0.5 + 0.8, y3, kz + d2 * 0.5 + 0.8), (kx - w2 * 0.5 - 0.8, y3, kz + d2 * 0.5 + 0.8),
        (kx - w3 * 0.5 - 0.35, y3 + 3.3, kz - d3 * 0.5 - 0.35), (kx + w3 * 0.5 + 0.35, y3 + 3.3, kz - d3 * 0.5 - 0.35),
        (kx + w3 * 0.5 + 0.35, y3 + 3.3, kz + d3 * 0.5 + 0.35), (kx - w3 * 0.5 - 0.35, y3 + 3.3, kz + d3 * 0.5 + 0.35),
    ]
    hv, hf = hull_mesh(skirt_pts)
    groups["telhados"].add(hv, hf, color=tint_white(rng, 0.93, 0.03))
    pyr_pts = [
        (kx - w3 * 0.5 - 0.85, y3 + h3, kz - d3 * 0.5 - 0.85), (kx + w3 * 0.5 + 0.85, y3 + h3, kz - d3 * 0.5 - 0.85),
        (kx + w3 * 0.5 + 0.85, y3 + h3, kz + d3 * 0.5 + 0.85), (kx - w3 * 0.5 - 0.85, y3 + h3, kz + d3 * 0.5 + 0.85),
        (kx, y3 + h3 + 7.6, kz),
    ]
    hv, hf = hull_mesh(pyr_pts)
    groups["telhados"].add(hv, hf, color=tint_white(rng, 0.9, 0.03))
    top_y = y3 + h3 + 7.6
    mv, mf = revolve([(0.14, 0.0), (0.05, 4.8)], 4, center=(kx, top_y - 0.2, kz), phase=0.3, cap_bottom=False, cap_top=False)
    groups["grade_ferro"].add(mv, mf, color=WHITE)
    add_banner(groups, (kx, top_y + 4.4, kz), length=4.6, height=1.9, seed=9)

    # chimneys + caps
    for cx_off, cz_off, ch_y, ch_h in ((-5.6, -4.2, y2, 12.0), (5.6, -4.2, y2, 12.0), (3.2, 3.6, y3, 7.4)):
        cv, cf = box((kx + cx_off, ch_y + ch_h * 0.5, kz + cz_off), (1.25, ch_h, 1.25))
        groups["torre_menagem"].add(cv, cf, color=moss_height_tint(cv, cf, ch_y, ch_y + 4.0, seed=cx_off))
        kv, kf = box((kx + cx_off, ch_y + ch_h + 0.22, kz + cz_off), (1.65, 0.44, 1.65))
        groups["detalhes_pedra"].add(kv, kf, color=tint_white(rng, 0.97, 0.03))

    # stone balconies (south & east faces of tier 2) + braziers on the south one
    for bi, (b_pos, b_rot, bw) in enumerate((((kx, y2 + 2.6, kz + d2 * 0.5), 0.0, 5.8),
                                             ((kx + w2 * 0.5, y2 + 2.6, kz), math.pi * 0.5, 4.8))):
        rot = rot_y_matrix(b_rot)
        bc = np.asarray(b_pos, dtype=np.float64)
        for (c, s_) in (((0.0, 0.0, 0.95), (bw, 0.38, 1.9)),            # slab
                        ((0.0, 1.2, 1.78), (bw, 0.26, 0.34)),          # rail
                        ((-bw * 0.48, 0.78, 1.78), (0.34, 1.1, 0.34)),  # left post
                        ((bw * 0.48, 0.78, 1.78), (0.34, 1.1, 0.34))):  # right post
            bv, bf = box(c, s_)
            groups["detalhes_pedra"].add(bv @ rot.T + bc, bf, color=tint_white(rng, 0.96, 0.03))
        for sx in (-bw * 0.36, 0.0, bw * 0.36):
            bv, bf = box((sx, -0.48, 0.6), (0.5, 0.7, 1.0))
            groups["detalhes_pedra"].add(bv @ rot.T + bc, bf, color=tint_white(rng, 0.86, 0.03))
        if bi == 0:
            for sx in (-2.1, 2.1):
                # iron brazier bowl + flame
                bowl_v, bowl_f = revolve([(0.26, 0.0), (0.5, 0.34), (0.56, 0.5)], 6,
                                         center=(sx, 0.55, 1.15), cap_bottom=True, cap_top=False)
                groups["grade_ferro"].add(bowl_v @ rot.T + bc, bowl_f, color=WHITE)
                fl_v, fl_f = revolve([(0.34, 0.0), (0.0, 1.0)], 5, center=(sx, 1.02, 1.15), cap_bottom=False, cap_top=False)
                groups["tochas"].add(fl_v @ rot.T + bc, fl_f, color=C(255, 214, 120))

    # gothic windows on all keep tiers
    lit_cycle = [True, True, True, False, True, True, True, True]
    wi = 0

    def win(pos, ang, w_, h_, lit_override=None):
        nonlocal wi
        lit = (wi % 5 != 3) if lit_override is None else lit_override
        add_window(groups, pos, ang, w_, h_, gothic=True, lit=lit, seed=100 + wi)
        wi += 1

    for wx_ in (-5.2, 0.0, 5.2):
        win((kx + wx_, ky + 8.8, kz + d1 * 0.5 + 0.02), 0.0, 1.5, 3.2)
        win((kx + wx_, ky + 8.8, kz - d1 * 0.5 - 0.02), math.pi, 1.5, 3.2)
    for wz_ in (-3.6, 3.6):
        win((kx + w1 * 0.5 + 0.02, ky + 8.8, kz + wz_), math.pi * 0.5, 1.5, 3.2)
        win((kx - w1 * 0.5 - 0.02, ky + 8.8, kz + wz_), -math.pi * 0.5, 1.5, 3.2)
    for wx_ in (-3.6, 3.6):
        win((kx + wx_, y2 + 6.0, kz + d2 * 0.5 + 0.02), 0.0, 1.35, 2.9)
        win((kx + wx_, y2 + 6.0, kz - d2 * 0.5 - 0.02), math.pi, 1.35, 2.9)
    win((kx + w2 * 0.5 + 0.02, y2 + 6.0, kz + 2.8), math.pi * 0.5, 1.35, 2.9)
    win((kx - w2 * 0.5 - 0.02, y2 + 6.0, kz), -math.pi * 0.5, 1.35, 2.9)
    for a in (0.0, math.pi * 0.5, math.pi, -math.pi * 0.5):
        rvec = rot_y_matrix(a) @ np.array([0.0, 0.0, d3 * 0.5 + 0.02])
        win((kx + rvec[0], y3 + 4.2, kz + rvec[2]), a, 1.2, 2.5)


# ---------------------------------------------------------------------------
# Gatehouse (arch, doors, portcullis, torches)
# ---------------------------------------------------------------------------

def build_gatehouse(groups: dict[str, Group]) -> None:
    rng = np.random.default_rng(31)
    gc = GATE_CENTER.copy()
    rot_y = 0.0
    rot = rot_y_matrix(rot_y)

    def add_box(group_key, center, size, color=None):
        v, f = box(center, size)
        groups[group_key].add(v @ rot.T + gc, f, color=color if color is not None else tint_white(rng, 0.96, 0.04))

    # twin bastions + merlons + upper bridge-house
    for sgn in (-1.0, 1.0):
        add_box("muralhas", (sgn * 4.5, 6.2, 0.2), (3.6, 13.2, 4.6), color=tint_white(rng, 0.95, 0.03))
        for mz in (-1.4, 0.4, 2.0):
            add_box("muralhas", (sgn * 4.5, 13.45, mz), (0.8, 1.3, 1.0))
    add_box("muralhas", (0.0, 9.3, 0.2), (6.2, 6.2, 4.0))
    for mx in (-2.0, 0.0, 2.0):
        add_box("muralhas", (mx, 13.0, 1.75), (1.2, 1.3, 0.7))

    # mossy plinth under bastions
    for sgn in (-1.0, 1.0):
        pv, pf = box((sgn * 4.5, 1.3, 0.2), (4.0, 2.8, 5.0))
        cols = mixc(np.tile(WHITE, (len(pf), 1)), np.tile(MOSS, (len(pf), 1)),
                    np.clip(0.5 + 0.4 * np.sin(face_centroids(pv, pf)[:, 0] * 0.6), 0, 1))
        groups["muralhas"].add(pv @ rot.T + gc, pf, color=cols)

    # gothic window above the gate arch
    add_window(groups, gc + np.array([0.0, 9.5, 2.22]), 0.0, 1.35, 2.4, gothic=True, lit=True, seed=301)

    # stone arch (7 chunky voussoirs)
    for bv, bf in arch_blocks((0.0, 3.5, 0.2), radius=2.75, thickness=0.68, depth=4.2,
                              segments=7, gothic=False, seed=314, jitter=0.035):
        tint = tint_white(rng, 0.97, 0.035, warm=0.01)
        groups["detalhes_pedra"].add(bv @ rot.T + gc, bf, color=tint)

    # half-open wooden doors
    for sgn in (-1.0, 1.0):
        ang = sgn * math.radians(40.0)
        dw, dh = 2.55, 5.4
        dv, df = box((-sgn * dw * 0.5, 0.0, 0.0), (dw, dh, 0.26))
        dv = dv @ rot_y_matrix(ang).T
        dv += np.array([sgn * 2.55, dh * 0.5, -0.5])
        groups["portao"].add(dv @ rot.T + gc, df, color=tint_white(rng, 0.95, 0.03))

    # raised iron portcullis: 5 vertical bars + 3 horizontal bars
    pc_z = 0.9
    for gx in (-2.15, -1.08, 0.0, 1.08, 2.15):
        bv, bf = box((gx, 4.35, pc_z), (0.16, 3.7, 0.16))
        groups["grade_ferro"].add(bv @ rot.T + gc, bf, color=WHITE)
    for gy in (2.75, 4.3, 5.75):
        bv, bf = box((0.0, gy, pc_z), (4.7, 0.16, 0.18))
        groups["grade_ferro"].add(bv @ rot.T + gc, bf, color=WHITE)

    # 4 torches (sconce + low-poly flame) flanking the gate
    for tx, ty, tz in ((-3.25, 3.5, 2.62), (3.25, 3.5, 2.62), (-3.25, 7.6, 2.62), (3.25, 7.6, 2.62)):
        arm_v, arm_f = box((tx, ty, tz - 0.2), (0.15, 0.15, 0.5))
        groups["grade_ferro"].add(arm_v @ rot.T + gc, arm_f, color=WHITE)
        cup_v, cup_f = box((tx, ty + 0.05, tz), (0.38, 0.3, 0.38))
        groups["grade_ferro"].add(cup_v @ rot.T + gc, cup_f, color=WHITE)
        fl_v, fl_f = revolve([(0.24, 0.0), (0.0, 0.95)], 5, center=(tx, ty + 0.24, tz),
                             phase=0.3, cap_bottom=False, cap_top=False)
        groups["tochas"].add(fl_v @ rot.T + gc, fl_f, color=C(255, 214, 120))


# ---------------------------------------------------------------------------
# Courtyard life, landmarks and Souls-like props
# ---------------------------------------------------------------------------

CHAPEL_CX, CHAPEL_CZ = 18.0, 6.0
WELL_POS = (-7.5, 13.5)
BONFIRE_BEACH = (4.5, 87.0)
BONFIRE_COURT = (-9.5, 24.5)
GRAVEYARD_POS = (-66.0, 15.0)
RUIN_POS = (-55.0, -52.0)
MONOLITH_POS = (68.0, -34.0)


def tilt(v: np.ndarray, rx: float = 0.0, rz: float = 0.0) -> np.ndarray:
    """Rotate vertices around X then Z (for leaning tombstones / branches)."""
    out = v.copy()
    if rx:
        c, s = math.cos(rx), math.sin(rx)
        y = out[:, 1] * c - out[:, 2] * s
        z = out[:, 1] * s + out[:, 2] * c
        out[:, 1], out[:, 2] = y, z
    if rz:
        c, s = math.cos(rz), math.sin(rz)
        x = out[:, 0] * c - out[:, 1] * s
        y = out[:, 0] * s + out[:, 1] * c
        out[:, 0], out[:, 1] = x, y
    return out


def add_static_banner(groups: dict[str, Group], center, w: float, h: float, rot_y: float = 0.0) -> None:
    """Vertical heraldic drape (no wave: alpha weight 0)."""
    hw = w * 0.5
    v = np.array([[-hw, -h * 0.5, 0.0], [hw, -h * 0.5, 0.0], [hw, h * 0.5, 0.0], [-hw, h * 0.5, 0.0]])
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    f = np.array([[0, 1, 2], [0, 2, 3]])
    v = v @ rot_y_matrix(rot_y).T + np.asarray(center, dtype=np.float64)
    groups["bandeiras"].add(v, f, uv=uv, color=WHITE, alpha=np.zeros(4, dtype=np.float32))


def build_chapel(groups: dict[str, Group], rng) -> None:
    """Small stone chapel with a gable slate roof, rose window and bell tower."""
    cx, cz, y0 = CHAPEL_CX, CHAPEL_CZ, Y_PLAT
    w, d, h = 8.0, 11.0, 7.0
    pv, pf = box((cx, y0 + 0.9, cz), (w + 1.0, 2.6, d + 1.0))
    groups["torre_menagem"].add(pv, pf, color=moss_height_tint(pv, pf, y0, y0 + 2.4, seed=5.0))
    nv, nf = box((cx, y0 + h * 0.5, cz), (w, h, d))
    groups["torre_menagem"].add(nv, nf, color=moss_height_tint(nv, nf, y0 + 1.2, y0 + 4.8, seed=6.0))
    roof_pts = [
        (cx - w * 0.5 - 0.7, y0 + h, cz - d * 0.5 - 0.6), (cx + w * 0.5 + 0.7, y0 + h, cz - d * 0.5 - 0.6),
        (cx - w * 0.5 - 0.7, y0 + h, cz + d * 0.5 + 0.6), (cx + w * 0.5 + 0.7, y0 + h, cz + d * 0.5 + 0.6),
        (cx, y0 + h + 4.8, cz - d * 0.5 - 0.6), (cx, y0 + h + 4.8, cz + d * 0.5 + 0.6),
    ]
    hv, hf = hull_mesh(roof_pts)
    groups["telhados"].add(hv, hf, color=tint_white(rng, 0.93, 0.03))
    # portal: wooden door + voussoir arch + rose window
    front_z = cz + d * 0.5
    dv, df = box((cx, y0 + 1.55, front_z + 0.02), (2.0, 3.1, 0.22))
    groups["portao"].add(dv, df, color=tint_white(rng, 0.9, 0.04))
    for bv, bf in arch_blocks((cx, y0 + 3.1, front_z + 0.12), radius=1.08, thickness=0.4, depth=0.42,
                              segments=5, gothic=True, seed=77, jitter=0.0):
        groups["detalhes_pedra"].add(bv, bf, color=tint_white(rng, 0.97, 0.03))
    ry = y0 + 5.75
    r = 0.95
    rv = np.array([[cx, ry - r, front_z + 0.07], [cx + r, ry, front_z + 0.07],
                   [cx, ry + r, front_z + 0.07], [cx - r, ry, front_z + 0.07]])
    ruv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    groups["janelas_iluminadas"].add(rv, np.array([[0, 1, 2], [0, 2, 3]]), uv=ruv, color=WHITE)
    add_window(groups, (cx - 2.7, y0 + 4.1, front_z + 0.03), 0.0, 1.1, 2.5, gothic=True, lit=True, seed=401)
    add_window(groups, (cx + 2.7, y0 + 4.1, front_z + 0.03), 0.0, 1.1, 2.5, gothic=True, lit=False, seed=402)
    add_window(groups, (cx + w * 0.5 + 0.03, y0 + 4.0, cz - 2.6), math.pi * 0.5, 1.1, 2.5, gothic=True, lit=True, seed=403)
    add_window(groups, (cx - w * 0.5 - 0.03, y0 + 4.0, cz + 2.6), -math.pi * 0.5, 1.1, 2.5, gothic=True, lit=False, seed=404)
    # bell tower on the front-west corner
    tx, tz = cx - w * 0.5 - 0.35, front_z - 0.1
    tv, tf = box((tx, y0 + 5.4, tz), (2.3, 13.0, 2.4))
    groups["torre_menagem"].add(tv, tf, color=moss_height_tint(tv, tf, y0, y0 + 5.0, seed=8.0))
    for mx, mz in ((-0.75, -0.8), (0.75, -0.8), (-0.75, 0.8), (0.75, 0.8)):
        mv, mf = box((tx + mx, y0 + 12.6, tz + mz), (0.6, 1.0, 0.6))
        groups["torre_menagem"].add(mv, mf, color=tint_white(rng, 0.96, 0.03))
    bp = [(tx - 1.55, y0 + 11.9, tz - 1.6), (tx + 1.55, y0 + 11.9, tz - 1.6),
          (tx - 1.55, y0 + 11.9, tz + 1.6), (tx + 1.55, y0 + 11.9, tz + 1.6), (tx, y0 + 16.0, tz)]
    hv, hf = hull_mesh(bp)
    groups["telhados"].add(hv, hf, color=tint_white(rng, 0.9, 0.03))
    cv, cf = box((tx, y0 + 16.85, tz), (0.12, 1.7, 0.12))
    groups["grade_ferro"].add(cv, cf, color=WHITE)
    cv, cf = box((tx, y0 + 17.1, tz), (0.8, 0.13, 0.12))
    groups["grade_ferro"].add(cv, cf, color=WHITE)
    # slit windows on the tower
    add_window(groups, (tx, y0 + 9.6, tz + 1.23), 0.0, 0.62, 1.5, gothic=True, lit=True, seed=405)
    # bell hanging from a wooden beam under the tower roof (roda sem ninguém por perto)
    bv, bf = box((tx, y0 + 11.85, tz + 1.34), (2.0, 0.18, 0.24))
    groups["aderecos"].add(bv, bf, color=np.array([0.62, 0.54, 0.44]))
    bell_v, bell_f = revolve([(0.44, 0.0), (0.32, 0.3), (0.21, 0.56), (0.1, 0.8), (0.05, 0.95)], 6,
                             center=(tx, y0 + 10.68, tz + 1.34), phase=0.3, cap_bottom=True, cap_top=True)
    groups["grade_ferro"].add(bell_v, bell_f, color=C(214, 180, 108))
    cl_v, cl_f = box((tx, y0 + 10.62, tz + 1.34), (0.09, 0.2, 0.09))
    groups["grade_ferro"].add(cl_v, cl_f, color=C(120, 110, 96))
    # small hanging banners beside the portal
    add_static_banner(groups, (cx - 1.75, y0 + 2.75, front_z + 0.16), 0.62, 1.7)
    add_static_banner(groups, (cx + 1.75, y0 + 2.75, front_z + 0.16), 0.62, 1.7)


def build_well(groups: dict[str, Group], rng) -> None:
    wx, wz, wy = WELL_POS[0], WELL_POS[1], Y_PLAT
    wv, wf = revolve([(1.45, 0.0), (1.45, 1.25), (1.12, 1.52)], 8, center=(wx, wy, wz),
                     phase=math.pi / 8, cap_bottom=False, cap_top=True)
    fn = face_normals(wv, wf)
    cols = moss_height_tint(wv, wf, wy, wy + 0.9, seed=3.0)
    cols[fn[:, 1] > 0.6] = C(38, 62, 86)
    groups["detalhes_pedra"].add(wv, wf, color=cols)
    for sx in (-1.22, 1.22):
        pv, pf = box((wx + sx, wy + 2.25, wz), (0.17, 2.6, 0.17))
        groups["aderecos"].add(pv, pf, color=tint_white(rng, 0.88, 0.04))
    cv, cf = box((wx, wy + 3.35, wz), (2.9, 0.16, 0.2))
    groups["aderecos"].add(cv, cf, color=tint_white(rng, 0.86, 0.04))
    rp = [(wx - 1.55, wy + 3.4, wz - 0.85), (wx + 1.55, wy + 3.4, wz - 0.85),
          (wx - 1.55, wy + 3.4, wz + 0.85), (wx + 1.55, wy + 3.4, wz + 0.85),
          (wx, wy + 5.0, wz - 0.85), (wx, wy + 5.0, wz + 0.85)]
    hv, hf = hull_mesh(rp)
    groups["telhados"].add(hv, hf, color=tint_white(rng, 0.92, 0.03))
    bv, bf = box((wx + 0.1, wy + 2.55, wz + 0.05), (0.34, 0.4, 0.34))
    groups["aderecos"].add(bv, bf, color=tint_white(rng, 0.8, 0.04))


def add_barrel(groups: dict[str, Group], x: float, y: float, z: float, rng) -> None:
    v, f = revolve([(0.4, 0.0), (0.5, 0.45), (0.42, 0.9)], 6, center=(x, y, z), phase=0.3,
                   cap_bottom=False, cap_top=True)
    groups["aderecos"].add(v, f, color=tint_white(rng, 0.9, 0.06))


def add_crate(groups: dict[str, Group], x: float, y: float, z: float, s: float, rng, rot_y: float = 0.0) -> None:
    v, f = box((x, y + s * 0.5, z), (s, s, s), rot_y=rot_y)
    groups["aderecos"].add(v, f, color=tint_white(rng, 0.9, 0.06))


def build_props(groups: dict[str, Group], rng) -> None:
    """Barrels, crates, training dummy, weapon rack, hanging banners, bridge braziers."""
    y0 = Y_PLAT
    # barrels & crates near the gate (inside) and by the chapel
    add_barrel(groups, 5.6, y0, 28.6, rng)
    add_barrel(groups, 6.5, y0, 29.3, rng)
    add_crate(groups, 5.2, y0, 29.9, 1.0, rng, 0.2)
    add_crate(groups, -5.4, y0, 28.6, 1.15, rng, -0.15)
    add_crate(groups, -5.3, y0 + 1.15, 28.55, 0.7, rng, 0.4)
    add_barrel(groups, 13.1, y0, 10.6, rng)
    add_barrel(groups, 13.0, y0, 9.5, rng)
    add_crate(groups, 12.9, y0, 12.2, 0.95, rng, 0.5)
    add_crate(groups, 12.2, y0, 11.6, 0.7, rng, 0.9)
    # barrels on the quay + beach
    for (bx_, bz_) in ((-2.0, 92.8), (-1.9, 92.0)):
        add_barrel(groups, bx_, 1.32, bz_, rng)
    add_crate(groups, 2.0, 1.32, 92.9, 0.85, rng, 0.3)
    add_crate(groups, 6.2, float(terrain_h(np.array([6.2]), np.array([88.6]))[0]), 88.6, 0.9, rng, -0.3)
    # training dummy (post, crossbar, padded head, plank shield)
    dx, dz = 8.6, 25.4
    dv, df = box((dx, y0 + 0.25, dz), (1.0, 0.5, 1.0))
    groups["aderecos"].add(dv, df, color=tint_white(rng, 0.82, 0.04))
    dv, df = box((dx, y0 + 1.55, dz), (0.26, 2.0, 0.26))
    groups["aderecos"].add(dv, df, color=tint_white(rng, 0.86, 0.05))
    dv, df = box((dx, y0 + 1.95, dz), (1.7, 0.2, 0.22))
    groups["aderecos"].add(dv, df, color=tint_white(rng, 0.84, 0.05))
    dv, df = box((dx, y0 + 2.32, dz), (0.44, 0.44, 0.44), rot_y=0.2)
    groups["aderecos"].add(dv, df, color=C(196, 188, 164))
    dv, df = box((dx - 0.12, y0 + 1.45, dz + 0.2), (0.62, 0.9, 0.1), rot_y=0.1)
    groups["grade_ferro"].add(dv, df, color=C(160, 164, 176))
    # weapon rack: two A-frames + rail + three spears
    rx_, rz_ = 11.4, 26.6
    rot = rot_y_matrix(0.5)
    for s in (-1.3, 1.3):
        pv, pf = box((s, y0 + 0.75, 0.0), (0.16, 1.5, 0.16))
        groups["aderecos"].add(pv @ rot.T + np.array([rx_, 0.0, rz_]), pf, color=tint_white(rng, 0.84, 0.04))
        pv, pf = box((s, y0 + 1.35, 0.0), (0.14, 0.14, 0.9))
        groups["aderecos"].add(pv @ rot.T + np.array([rx_, 0.0, rz_]), pf, color=tint_white(rng, 0.84, 0.04))
    pv, pf = box((0.0, y0 + 1.42, 0.0), (2.8, 0.14, 0.16))
    groups["aderecos"].add(pv @ rot.T + np.array([rx_, 0.0, rz_]), pf, color=tint_white(rng, 0.86, 0.04))
    for k in (-0.75, 0.0, 0.75):
        sv, sf = box((k, y0 + 1.55, 0.16), (0.07, 2.4, 0.07))
        groups["aderecos"].add(sv @ rot.T + np.array([rx_, 0.0, rz_]), sf, color=tint_white(rng, 0.9, 0.04))
        sv, sf = box((k, y0 + 2.86, 0.16), (0.16, 0.34, 0.06))
        groups["grade_ferro"].add(sv @ rot.T + np.array([rx_, 0.0, rz_]), sf, color=C(176, 180, 190))

    # hanging heraldic banners on the gatehouse bastions and on the keep front
    for sgn in (-1.0, 1.0):
        add_static_banner(groups, (GATE_CENTER[0] + sgn * 4.5, GATE_CENTER[1] + 8.2, GATE_CENTER[2] + 0.2 + 2.3 + 0.06),
                          1.35, 3.0)
    add_static_banner(groups, (0.0, Y_PLAT + 4.75, -6.0 + 7.5 + 0.7 + 0.05), 2.3, 3.7)

    # two braziers on the bridge parapets (mid-span)
    for sgn in (-1.0, 1.0):
        px, pz = sgn * 2.42, 46.4
        pv, pf = box((px, 31.85, pz), (0.36, 1.45, 0.36))
        groups["detalhes_pedra"].add(pv, pf, color=tint_white(rng, 0.95, 0.03))
        cv, cf = box((px, 32.66, pz), (0.62, 0.24, 0.62))
        groups["grade_ferro"].add(cv, cf, color=WHITE)
        fv, ff = revolve([(0.3, 0.0), (0.0, 1.05)], 5, center=(px, 32.78, pz), phase=0.4,
                         cap_bottom=False, cap_top=False)
        groups["tochas"].add(fv, ff, color=C(255, 214, 120))


def add_bonfire(groups: dict[str, Group], x: float, z: float, y: float, seed: int) -> None:
    """Souls-like bonfire: ring of stones, charred logs and a coiled sword."""
    rng = np.random.default_rng(seed)
    # stone ring
    for k in range(7):
        a = 2.0 * math.pi * k / 7 + 0.2
        sx, sz = x + 0.95 * math.cos(a), z + 0.95 * math.sin(a)
        sv, sf = box((sx, y + 0.14, sz), (0.42, 0.3, 0.36), rot_y=a + 0.4)
        groups["detalhes_pedra"].add(sv, sf, color=C(120, 118, 112) * rng.uniform(0.55, 0.72))
    # charred logs arranged in a star, plus a small ash bed
    for k in range(5):
        a = math.pi * k / 5 + 0.3
        lv, lf = box((0.0, 0.2 + 0.04 * (k % 2), 0.0), (1.25, 0.17, 0.17), rot_y=a)
        lv = lv + np.array([x, y, z])
        groups["fogueiras"].add(lv, lf, color=np.array([0.42, 0.34, 0.3]) * rng.uniform(0.7, 1.0))
    av, af = box((x, y + 0.05, z), (1.1, 0.1, 1.1), rot_y=0.4)
    groups["fogueiras"].add(av, af, color=np.array([0.5, 0.48, 0.46]))
    # coiled sword stuck in the ashes
    sv, sf = box((x + 0.08, y + 0.92, z - 0.05), (0.09, 1.5, 0.035))
    groups["grade_ferro"].add(sv, sf, color=C(206, 204, 196))
    sv, sf = box((x + 0.08, y + 1.72, z - 0.05), (0.42, 0.08, 0.09))
    groups["grade_ferro"].add(sv, sf, color=C(190, 150, 70))
    sv, sf = box((x + 0.08, y + 1.86, z - 0.05), (0.09, 0.24, 0.09))
    groups["grade_ferro"].add(sv, sf, color=C(70, 52, 40))
    # twin flame cones (outer orange, inner pale)
    f1, ff1 = revolve([(0.42, 0.0), (0.26, 0.55), (0.0, 1.15)], 5, center=(x, y + 0.25, z), phase=0.2,
                      cap_bottom=False, cap_top=False)
    groups["tochas"].add(f1, ff1, color=C(255, 120, 44))
    f2, ff2 = revolve([(0.26, 0.0), (0.14, 0.6), (0.0, 1.45)], 5, center=(x + 0.05, y + 0.3, z - 0.04), phase=1.0,
                      cap_bottom=False, cap_top=False)
    groups["tochas"].add(f2, ff2, color=C(255, 224, 130))


def build_bonfires(groups: dict[str, Group]) -> None:
    yb = float(terrain_h(np.array([BONFIRE_BEACH[0]]), np.array([BONFIRE_BEACH[1]]))[0])
    add_bonfire(groups, BONFIRE_BEACH[0], BONFIRE_BEACH[1], max(yb, 0.25), 11)
    add_bonfire(groups, BONFIRE_COURT[0], BONFIRE_COURT[1], Y_PLAT, 12)


def build_graveyard(groups: dict[str, Group], rng) -> None:
    """Tilted tombstones, crosses and dead trees on the western slope."""
    cx, cz = GRAVEYARD_POS
    n = 14
    for k in range(n):
        ang = 2.0 * math.pi * k / n + float(rng.uniform(-0.18, 0.18))
        rad = float(rng.uniform(2.2, 7.6))
        x, z = cx + math.cos(ang) * rad, cz + math.sin(ang) * rad
        y = float(terrain_h(np.array([x]), np.array([z]))[0])
        if y < 2.0:
            continue
        tone = float(rng.uniform(0.74, 0.96))
        tint = np.clip(np.array([0.92 * tone, 0.94 * tone, 1.0 * tone], dtype=np.float32) * 0.8, 0, 1)
        if k % 4 == 3:
            # crooked cross: half stone, half rotting wood
            wood_cross = ((k // 4) % 2 == 0)
            grp = groups["aderecos"] if wood_cross else groups["detalhes_pedra"]
            cc = np.array([0.5, 0.36, 0.26]) if wood_cross else tint
            cv, cf = box((0.0, 0.65, 0.0), (0.18, 1.3, 0.16))
            cv = tilt(cv, float(rng.uniform(-0.24, 0.24)), float(rng.uniform(-0.22, 0.22))) + np.array([x, y - 0.08, z])
            grp.add(cv, cf, color=cc)
            hv, hf = box((0.0, 0.86, 0.0), (0.66, 0.18, 0.16))
            hv = tilt(hv, float(rng.uniform(-0.24, 0.24)), float(rng.uniform(-0.22, 0.22))) + np.array([x, y - 0.08, z])
            grp.add(hv, hf, color=cc)
        else:
            ry = float(rng.uniform(-0.4, 0.4))
            sv, sf = box((0.0, 0.55, 0.0), (0.62, 1.1, 0.17), rot_y=ry)
            sv = tilt(sv, float(rng.uniform(-0.18, 0.18)), float(rng.uniform(-0.16, 0.16))) + np.array([x, y - 0.06, z])
            cols = np.tile(tint, (len(sf), 1))
            # mossy lower edge
            cen = face_centroids(sv, sf)
            low = np.clip((y + 0.35 - cen[:, 1]) / 0.4, 0.0, 1.0)
            cols = mixc(cols, np.tile(MOSS_DARK * 0.85, (len(sf), 1)), low * 0.55)
            groups["detalhes_pedra"].add(sv, sf, color=cols)
    # dead trees around the graveyard
    for k, (ox, oz) in enumerate(((-4.8, -3.5), (5.6, 4.2), (-3.0, 6.8))):
        x, z = cx + ox, cz + oz
        y = float(terrain_h(np.array([x]), np.array([z]))[0])
        tv, tf = revolve([(0.3, y - 0.6), (0.22, y + 2.4), (0.12, y + 4.4)], 4, center=(x, 0.0, z), phase=0.5,
                         cap_bottom=False, cap_top=True)
        groups["troncos"].add(tv, tf, color=np.array([0.72, 0.68, 0.62]))
        for b in range(3):
            a = b * 2.1 + k
            bv, bf = box((0.0, 0.8, 0.0), (0.1, 1.7, 0.1))
            bv = tilt(bv, 0.0, 1.0) @ rot_y_matrix(a).T + np.array([x, y + 2.6 + b * 0.55, z])
            groups["troncos"].add(bv, bf, color=np.array([0.7, 0.66, 0.6]))


def build_ruin(groups: dict[str, Group], rng) -> None:
    """Broken watchtower stump on the north-west cliffs."""
    x, z = RUIN_POS
    base = float(terrain_h(np.array([x]), np.array([z]))[0]) - 1.6
    h = 8.4
    profile = [(3.2, base), (2.85, base + h * 0.45), (2.55, base + h), (1.3, base + h + 0.9), (0.0, base + h + 1.35)]
    v, f = revolve(profile, 8, center=(x, 0.0, z), phase=math.pi / 8, cap_bottom=False, cap_top=False)
    groups["ruinas"].add(v, f, color=moss_height_tint(v, f, base + 2.0, base + h * 0.75, seed=4.0))
    for k, ang in enumerate((0.2, 2.2, 4.4)):
        px, pz = x + 2.45 * math.sin(ang), z + 2.45 * math.cos(ang)
        mv, mf = box((px, base + h + 0.35, pz), (1.0, 1.1, 0.6), rot_y=ang)
        groups["ruinas"].add(mv, mf, color=tint_white(rng, 0.95, 0.04))
    # fallen blocks at the foot
    for k in range(4):
        a = rng.uniform(0, 6.28)
        rr = rng.uniform(3.4, 4.6)
        bx_, bz_ = x + math.cos(a) * rr, z + math.sin(a) * rr
        by_ = float(terrain_h(np.array([bx_]), np.array([bz_]))[0]) + 0.2
        bv, bf = box((bx_, by_, bz_), (rng.uniform(0.8, 1.4), 0.55, rng.uniform(0.6, 1.0)), rot_y=float(rng.uniform(0, 3.0)))
        groups["ruinas"].add(bv, bf, color=tint_white(rng, 0.9, 0.05) * 0.9)


def build_monoliths(groups: dict[str, Group], rng) -> None:
    """Ring of weathered standing stones on the eastern meadow."""
    cx, cz = MONOLITH_POS
    for k in range(5):
        ang = 2.0 * math.pi * k / 5 + 0.35
        x, z = cx + 4.6 * math.cos(ang), cz + 4.6 * math.sin(ang)
        y = float(terrain_h(np.array([x]), np.array([z]))[0])
        h = float(rng.uniform(3.3, 5.2))
        w = float(rng.uniform(1.05, 1.5))
        d = float(rng.uniform(0.55, 0.8))
        lean_x, lean_z = float(rng.uniform(-0.35, 0.35)), float(rng.uniform(-0.35, 0.35))
        pts = []
        for sx_ in (-1.0, 1.0):
            for sz_ in (-1.0, 1.0):
                pts.append([sx_ * w * 0.5, -0.6, sz_ * d * 0.5])
                pts.append([sx_ * w * 0.3 + lean_x, h, sz_ * d * 0.26 + lean_z])
                pts.append([sx_ * w * 0.42 + lean_x * 0.5, h * 0.5, sz_ * d * 0.42 + lean_z * 0.5])
        pts = np.array(pts) + np.array([x, y, z]) + rng.uniform(-0.09, 0.09, (len(pts), 3))
        hv, hf = hull_mesh(pts)
        groups["rochas_costeiras"].add(hv, hf, color=rock_face_colors(hv, hf, moss=True))


# ---------------------------------------------------------------------------
# PENITÊNCIA set dressing: cane fields, abandoned chapel, altars & candles,
# dead cattle, invading bushes
# ---------------------------------------------------------------------------

CANE_PATCHES = [(33.0, 63.0, 13.0, 8.5), (21.0, 68.0, 7.0, 5.0), (56.0, 26.0, 6.5, 5.5)]
ABANDONED_CHAPEL = (47.0, 57.0)


def _in_cane_zone(x, z, pad: float = 0.0):
    x = np.asarray(x)
    z = np.asarray(z)
    mask = np.zeros(x.shape, dtype=bool)
    for (cx, cz, rx, rz) in CANE_PATCHES:
        mask |= ((x - cx) / (rx + pad)) ** 2 + ((z - cz) / (rz + pad)) ** 2 < 1.0
    return mask


def add_candle(groups: dict[str, Group], x: float, y: float, z: float, rng, tall: float = 0.22) -> None:
    """Wax stub (wood-tinted) + tiny emissive flame cone (goes to the 'velas' node)."""
    wv, wf = box((x, y + tall * 0.5, z), (0.09, tall, 0.09), rot_y=float(rng.uniform(0, 1.2)))
    groups["aderecos"].add(wv, wf, color=C(220, 208, 176) * float(rng.uniform(0.82, 1.0)))
    fv, ff = revolve([(0.055, 0.0), (0.0, 0.16)], 4, center=(x, y + tall, z), phase=0.4,
                     cap_bottom=False, cap_top=False)
    groups["velas"].add(fv, ff, color=C(255, 214, 128))


def build_cane_field(groups: dict[str, Group], rng) -> None:
    tint_opts = [C(238, 250, 214), C(214, 240, 200), C(252, 244, 196), C(204, 232, 214), C(242, 236, 176)]
    for (pcx, pcz, prx, prz) in CANE_PATCHES:
        area = prx * prz
        n_target = int(area * 2.1)
        placed = 0
        tries = 0
        while placed < n_target and tries < n_target * 30:
            tries += 1
            x = pcx + float(rng.uniform(-prx, prx))
            z = pcz + float(rng.uniform(-prz, prz))
            if ((x - pcx) / prx) ** 2 + ((z - pcz) / prz) ** 2 > 0.94:
                continue
            y = float(terrain_h(np.array([x]), np.array([z]))[0])
            if y < 2.2 or y > 26.0:
                continue
            if abs(x) < 8.6 and 32.0 < z < 99.0:
                continue
            if (x - ABANDONED_CHAPEL[0]) ** 2 + (z - ABANDONED_CHAPEL[1]) ** 2 < 6.4 ** 2:
                continue
            e = 0.9
            hx = float(terrain_h(np.array([x + e]), np.array([z]))[0] - terrain_h(np.array([x - e]), np.array([z]))[0])
            hz = float(terrain_h(np.array([x]), np.array([z + e]))[0] - terrain_h(np.array([x]), np.array([z - e]))[0])
            slope = np.degrees(np.arctan(np.hypot(hx, hz) / (2.0 * e)))
            if slope > 33.0:
                continue
            h = float(rng.uniform(1.7, 2.75))
            w = float(rng.uniform(0.6, 0.85))
            y0 = y - 0.12
            tint = tint_opts[int(rng.integers(0, len(tint_opts)))] * float(rng.uniform(0.82, 1.0))
            phase = float(rng.uniform(0.0, 3.14))
            verts, uvs, alphas, faces = [], [], [], []
            for k in range(3):
                a = phase + k * math.pi / 3.0
                dx, dz = math.cos(a) * w * 0.5, math.sin(a) * w * 0.5
                lx, lz = float(rng.uniform(-0.22, 0.22)), float(rng.uniform(-0.22, 0.22))
                b = len(verts)
                verts += [[x - dx, y0, z - dz], [x + dx, y0, z + dz],
                          [x + dx * 0.35 + lx, y0 + h, z + dz * 0.35 + lz],
                          [x - dx * 0.35 + lx, y0 + h, z - dz * 0.35 + lz]]
                uvs += [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
                alphas += [0.0, 0.0, 1.0, 1.0]
                faces += [[b, b + 1, b + 2], [b, b + 2, b + 3]]
            groups["canavial"].add(np.array(verts), np.array(faces), uv=np.array(uvs, dtype=np.float32),
                                   color=tint, alpha=np.array(alphas, dtype=np.float32))
            placed += 1


def build_abandoned_chapel(groups: dict[str, Group], rng) -> None:
    """Half-ruined open chapel in the cane fields (Capela das Sete Dores)."""
    cx, cz = ABANDONED_CHAPEL
    base = float(terrain_h(np.array([cx]), np.array([cz]))[0])
    # mossy slab floor
    sv, sf = box((cx, base + 0.1, cz), (6.6, 0.9, 8.4))
    groups["ruinas"].add(sv, sf, color=mixc(np.tile(WHITE, (len(sf), 1)), np.tile(MOSS, (len(sf), 1)), 0.45) * 0.9)
    # four corner pillars (one broken)
    for k, (ox, oz) in enumerate(((-2.6, -3.6), (2.6, -3.6), (-2.6, 3.6), (2.6, 3.6))):
        ph = 2.1 if k == 3 else 4.2
        pv, pf = box((cx + ox, base + ph * 0.5 + 0.3, cz + oz), (0.72, ph, 0.72))
        cols = moss_height_tint(pv, pf, base, base + 2.2, seed=k * 1.7)
        groups["ruinas"].add(pv, pf, color=cols)
    # crumbling side walls
    wv, wf = box((cx - 2.6, base + 1.5, cz - 0.9), (0.46, 2.6, 4.6))
    groups["ruinas"].add(wv, wf, color=moss_height_tint(wv, wf, base, base + 2.0, seed=2.0))
    wv, wf = box((cx + 2.6, base + 0.95, cz - 1.7), (0.46, 1.5, 3.2))
    groups["ruinas"].add(wv, wf, color=moss_height_tint(wv, wf, base, base + 1.6, seed=3.0))
    wv, wf = box((cx, base + 1.5, cz - 3.6), (5.9, 2.5, 0.46))
    groups["ruinas"].add(wv, wf, color=moss_height_tint(wv, wf, base, base + 2.0, seed=4.0))
    add_window(groups, (cx, base + 1.75, cz - 3.86), math.pi, 0.9, 1.9, gothic=True, lit=False, seed=411)
    # surviving slate roof slope (leaning, half collapsed) + wooden beams
    rv, rf = box((0.0, 0.0, 0.0), (6.4, 0.2, 4.8))
    rv = tilt(rv, 0.52, 0.0) + np.array([cx, base + 4.35, cz - 1.55])
    groups["telhados"].add(rv, rf, color=tint_white(rng, 0.9, 0.04))
    for bz in (-3.0, -0.6):
        bv, bf = box((cx, base + 4.25, cz + bz), (6.0, 0.2, 0.24))
        groups["aderecos"].add(bv, bf, color=np.array([0.5, 0.42, 0.34]) * rng.uniform(0.8, 1.0))
    # stone altar + candles + cloth
    av, af = box((cx, base + 0.95, cz - 2.3), (2.3, 1.0, 0.95))
    groups["ruinas"].add(av, af, color=tint_white(rng, 0.92, 0.04))
    cl, cf = box((cx, base + 1.47, cz - 2.3), (2.4, 0.06, 1.05))
    groups["aderecos"].add(cl, cf, color=C(150, 54, 48))
    for k, (ox, oz) in enumerate(((-0.85, 0.0), (-0.35, 0.18), (0.2, -0.1), (0.72, 0.12), (1.0, -0.15))):
        add_candle(groups, cx + ox, base + 1.5, cz - 2.3 + oz, rng, tall=float(rng.uniform(0.18, 0.36)))
    # crooked wooden cross by the entrance + fallen cross
    cv, cf = box((0.0, 0.0, 0.0), (0.24, 3.4, 0.2))
    cv = tilt(cv, 0.1, 0.16) + np.array([cx + 2.0, base + 1.75, cz + 3.2])
    groups["aderecos"].add(cv, cf, color=np.array([0.5, 0.36, 0.26]))
    hv, hf = box((0.0, 0.65, 0.0), (1.5, 0.24, 0.2))
    hv = tilt(hv, 0.1, 0.16) + np.array([cx + 2.0, base + 1.75, cz + 3.2])
    groups["aderecos"].add(hv, hf, color=np.array([0.5, 0.36, 0.26]))
    # broken pews
    for (px, pz, ang, rx) in ((-0.9, 0.9, 0.15, 0.0), (1.0, -0.2, -0.35, 0.4)):
        pv, pf = box((0.0, 0.0, 0.0), (2.0, 0.16, 0.46), rot_y=ang)
        pv = tilt(pv, rx, 0.0) + np.array([cx + px, base + 0.62, cz + pz])
        groups["aderecos"].add(pv, pf, color=np.array([0.46, 0.36, 0.26]))
    # vegetation invading the ruin
    iv, if_ = get_ico()
    for k, (ox, oz, sr) in enumerate(((-3.2, 2.8, 0.85), (3.1, -2.9, 0.95), (2.9, 3.4, 0.7), (-0.4, -3.4, 0.8), (0.8, 2.4, 0.55))):
        v = iv * np.array([sr * 1.25, sr * 0.8, sr * 1.25])
        v = jitter_verts(v, 0.2 * sr, 4100 + k, 1.3)
        v = v @ rot_y_matrix(rng.uniform(0, 6.28)).T + np.array([cx + ox, base + sr * 0.42 + 0.15, cz + oz])
        tint = [C(190, 214, 176), C(160, 196, 164), C(210, 214, 170)][k % 3]
        groups["vegetacao_arbustos"].add(v, if_, color=tint * 0.85)


def build_altars(groups: dict[str, Group], rng) -> None:
    """Improvised altars with wind-flickering candles."""
    spots = [
        (11.2, 15.2, 30.0, 0.35),                                  # courtyard, by the chapel
        (MONOLITH_POS[0], MONOLITH_POS[1], float(terrain_h(np.array([MONOLITH_POS[0]]), np.array([MONOLITH_POS[1]]))[0]), 0.1),  # monolith ring
        (GRAVEYARD_POS[0] + 1.5, GRAVEYARD_POS[1] - 2.5, float(terrain_h(np.array([GRAVEYARD_POS[0] + 1.5]), np.array([GRAVEYARD_POS[1] - 2.5]))[0]), -0.4),  # graveyard
    ]
    for si, (ax, az, ay, rot_y) in enumerate(spots):
        rot = rot_y_matrix(rot_y)
        c0 = np.array([ax, ay, az])
        for (c, s_, col) in (((0.0, 0.42, 0.0), (1.9, 0.84, 1.0), None),
                             ((0.0, 0.88, 0.0), (2.1, 0.09, 1.16), C(150, 54, 48))):
            v, f = box(c, s_)
            cols = moss_height_tint(v, f, ay - 0.2, ay + 0.6, seed=si * 2.0) if col is None else col
            groups["detalhes_pedra"].add(v @ rot.T + c0, f, color=cols)
        for k, ox in enumerate((-0.72, -0.3, 0.12, 0.5, 0.82)):
            p = rot @ np.array([ox, 0.94, float(rng.uniform(-0.2, 0.2))]) + c0
            add_candle(groups, float(p[0]), float(p[1]), float(p[2]), rng, tall=float(rng.uniform(0.2, 0.42)))
        # crooked little cross
        cv, cf = box((0.0, 0.0, 0.0), (0.12, 1.2, 0.1))
        cv = tilt(cv, 0.08, 0.14) + rot @ np.array([0.0, 1.55, -0.42]) + c0
        groups["aderecos"].add(cv, cf, color=np.array([0.48, 0.36, 0.26]))
        hv, hf = box((0.0, 0.22, 0.0), (0.62, 0.12, 0.1))
        hv = tilt(hv, 0.08, 0.14) + rot @ np.array([0.0, 1.55, -0.42]) + c0
        groups["aderecos"].add(hv, hf, color=np.array([0.48, 0.36, 0.26]))


def build_carcasses(groups: dict[str, Group], rng) -> None:
    """Dead cattle and birds along the red earth road."""
    # dead cow lying near the cane field road
    x, z = 28.5, 56.0
    y = float(terrain_h(np.array([x]), np.array([z]))[0])
    hide = np.array([0.44, 0.32, 0.24])
    bone = np.array([0.86, 0.82, 0.72])
    for (c, s_, col, rx, rz, ry) in (
        ((0.0, 0.36, 0.0), (0.95, 0.66, 1.9), hide, 0.0, 0.22, 0.5),
        ((0.0, 0.3, 1.15), (0.42, 0.42, 0.62), hide * 0.9, 0.15, 0.3, 0.5),
        ((0.36, 0.72, 0.45), (0.72, 0.1, 0.26), bone, 0.0, 0.0, 0.5),
        ((0.36, 0.72, 0.05), (0.72, 0.1, 0.26), bone, 0.0, 0.0, 0.5),
        ((0.36, 0.72, -0.35), (0.72, 0.1, 0.26), bone, 0.0, 0.0, 0.5),
        ((-0.65, 0.14, 0.55), (0.16, 0.6, 0.16), hide * 0.8, 0.9, 0.0, 0.5),
        ((-0.7, 0.14, -0.5), (0.16, 0.6, 0.16), hide * 0.8, -0.9, 0.0, 0.5),
        ((0.72, 0.1, 0.4), (0.16, 0.5, 0.16), hide * 0.8, 0.8, 0.9, 0.5),
        ((0.7, 0.1, -0.45), (0.16, 0.5, 0.16), hide * 0.8, -0.8, 0.9, 0.5),
        ((0.2, 0.55, 1.42), (0.07, 0.34, 0.07), bone, 0.5, 0.35, 0.5),
        ((-0.2, 0.55, 1.42), (0.07, 0.34, 0.07), bone, 0.5, -0.35, 0.5),
    ):
        v, f = box(c, s_, rot_y=ry)
        v = tilt(v, rx, rz) + np.array([x, y, z])
        groups["aderecos"].add(v, f, color=col * float(rng.uniform(0.9, 1.0)))
    # two dead crows (urubus) by the graveyard
    for k, (bx_, bz_) in enumerate(((-61.5, 9.0), (-68.5, 21.5))):
        by_ = float(terrain_h(np.array([bx_]), np.array([bz_]))[0])
        v, f = box((bx_, by_ + 0.12, bz_), (0.34, 0.16, 0.2), rot_y=k * 1.3)
        groups["aderecos"].add(v, f, color=np.array([0.06, 0.06, 0.08]))
        v, f = box((bx_ + 0.28, by_ + 0.14, bz_ + 0.05), (0.2, 0.08, 0.42), rot_y=k * 1.3 + 0.3)
        groups["aderecos"].add(v, f, color=np.array([0.09, 0.09, 0.11]))


def build_invasion(groups: dict[str, Group], rng) -> None:
    """Bushes and weeds crawling over walls, ruins and chapel corners."""
    spots = [(-8.9, 2.9, 0.7), (9.3, 2.6, 0.8), (7.6, 30.6, 0.75), (-8.3, 29.5, 0.8), (13.2, 0.4, 0.85),
             (22.6, 12.1, 0.75), (-18.6, -0.5, 0.7), (6.9, 16.3, 0.55), (-22.0, 30.2, 0.65), (22.5, 30.6, 0.7)]
    iv, if_ = get_ico()
    tint_opts = [C(188, 214, 168), C(160, 198, 160), C(206, 216, 168), C(148, 186, 140)]
    for k, (x, z, sr) in enumerate(spots):
        y = float(terrain_h(np.array([x]), np.array([z]))[0])
        if 15.0 < x < 23.5 and -1.0 < z < 13.0:
            y = 30.0
        v = iv * np.array([sr * 1.3, sr * 0.85, sr * 1.3])
        v = jitter_verts(v, 0.22 * sr, 5200 + k, 1.4)
        v = v @ rot_y_matrix(rng.uniform(0, 6.28)).T + np.array([x, max(y, 0.2) + sr * 0.42, z])
        groups["vegetacao_arbustos"].add(v, if_, color=tint_opts[k % len(tint_opts)] * float(rng.uniform(0.82, 1.0)))


# ---------------------------------------------------------------------------
# Bridge, staircase and wooden pier + rowboat
# ---------------------------------------------------------------------------

def build_bridge_stairs_pier(groups: dict[str, Group]) -> None:
    rng = np.random.default_rng(41)
    gx, gy, gz = GATE_CENTER

    # --- arched stone bridge across the ravine ---
    z_start, z_end = gz + 2.0, 57.5
    z_mid = 0.5 * (z_start + z_end)
    bridge_len = z_end - z_start
    bw = 5.4
    dv, df = box((0.0, 29.75, z_mid), (bw, 0.7, bridge_len))
    groups["ponte"].add(dv, df, color=moss_height_tint(dv, df, 29.0, 31.0, seed=1.0))
    for sgn in (-1.0, 1.0):
        pv, pf = box((sgn * (bw * 0.5 - 0.28), 30.62, z_mid), (0.56, 1.2, bridge_len))
        groups["ponte"].add(pv, pf, color=tint_white(rng, 0.95, 0.04))
    for pz in (z_start + 1.4, z_end - 1.4):
        yh = float(terrain_h(np.array([0.0]), np.array([pz]))[0]) - 2.0
        ph = 29.4 - yh
        pv, pf = box((0.0, yh + ph * 0.5, pz), (bw - 0.3, ph, 2.8))
        groups["ponte"].add(pv, pf, color=moss_height_tint(pv, pf, yh, yh + 6.0, seed=pz))
    # arch (7 voussoirs) + spandrel blocks
    arch_r = 7.2
    arch_y = 21.2
    for bv, bf in arch_blocks((0.0, arch_y, z_mid), radius=arch_r, thickness=1.0, depth=bw - 0.15,
                              segments=7, gothic=False, rot_y=math.pi * 0.5, seed=555, jitter=0.04):
        groups["detalhes_pedra"].add(bv, bf, color=tint_white(rng, 0.95, 0.04, warm=0.01))
    for dz in np.linspace(-arch_r * 0.86, arch_r * 0.86, 4):
        ay = arch_y + math.sqrt(max(0.0, arch_r * arch_r - dz * dz))
        sh = max(0.5, 29.4 - ay)
        sv, sf = box((0.0, ay + sh * 0.5, z_mid + dz), (bw - 0.4, sh, 2.2))
        groups["ponte"].add(sv, sf, color=tint_white(rng, 0.94, 0.03))
    # stone abutment carrying the bridge landing (z = 57.5)
    ya = float(terrain_h(np.array([0.0]), np.array([z_end + 0.4]))[0]) - 2.0
    pha = 29.4 - ya
    av, af = box((0.0, ya + pha * 0.5, z_end + 0.4), (bw, pha, 3.0))
    groups["ponte"].add(av, af, color=moss_height_tint(av, af, ya, ya + 7.0, seed=7.0))

    # --- grand staircase descending from the bridge landing to the cove (40 steps, straight axis) ---
    stair_z0, stair_z1 = 57.6, 90.2
    n_steps = 40
    step_w = 4.0
    step_d = 1.16
    for i in range(n_steps):
        t = (i + 0.5) / n_steps
        sx_i = 0.0
        sz_i = stair_z0 + t * (stair_z1 - stair_z0)
        y_top = 29.8 * (1.0 - t) + 1.35 * t
        y_ground = float(terrain_h(np.array([sx_i]), np.array([sz_i]))[0]) - 1.2
        sh = max(0.9, y_top - y_ground)
        sv, sf = box((sx_i, y_ground + sh * 0.5, sz_i), (step_w, sh, step_d))
        tint = tint_white(rng, 0.93, 0.055)
        if t > 0.84:
            tint = mixc(np.tile(tint, (len(sf), 1)), np.tile(MOSS, (len(sf), 1)), 0.35)
        elif t < 0.1:
            tint = mixc(np.tile(tint, (len(sf), 1)), np.tile(MOSS, (len(sf), 1)), 0.22)
        groups["escadaria"].add(sv, sf, color=tint)
        # low side curbs every 5th step (parapet blocks flanking the stair)
        if i % 5 == 2:
            for sgn in (-1.0, 1.0):
                cv, cf = box((sgn * (step_w * 0.5 - 0.22), y_top + 0.42, sz_i), (0.46, 0.95, 1.3))
                groups["escadaria"].add(cv, cf, color=tint_white(rng, 0.95, 0.03))

    # --- stone quay at the foot of the stairs connecting to the pier ---
    qx = 0.0
    q_ground = float(terrain_h(np.array([qx]), np.array([91.8]))[0]) - 1.6
    qh = 1.32 - q_ground
    qv, qf = box((qx, q_ground + qh * 0.5, 91.8), (4.8, qh, 3.5))
    groups["escadaria"].add(qv, qf, color=mixc(np.tile(WHITE, (len(qf), 1)), np.tile(MOSS, (len(qf), 1)), 0.45) * 0.94)

    # --- wooden pier ---
    pier_x0 = 0.0
    pier_z0 = 93.2
    pier_len = 25.0
    pier_y = 1.30
    pier_w = 3.8
    for sgn in (-1.0, 1.0):
        bv, bf = box((pier_x0 + sgn * 1.35, pier_y - 0.2, pier_z0 + pier_len * 0.5), (0.26, 0.3, pier_len))
        groups["pier"].add(bv, bf, color=tint_white(rng, 0.92, 0.04))
    n_planks = 12
    for p in range(n_planks):
        pz = pier_z0 + (p + 0.5) * (pier_len / n_planks)
        pw = (pier_len / n_planks) * 0.84
        pv, pf = box((pier_x0, pier_y, pz), (pier_w, 0.16, pw))
        groups["pier"].add(pv, pf, color=tint_white(rng, 0.95, 0.06))
    for pz in np.linspace(pier_z0 + 1.6, pier_z0 + pier_len - 1.4, 4):
        for sgn in (-1.0, 1.0):
            px = pier_x0 + sgn * (pier_w * 0.5 - 0.25)
            y_bed = float(terrain_h(np.array([px]), np.array([pz]))[0]) - 1.5
            pile_top = pier_y + 1.0
            pv, pf = revolve([(0.24, y_bed), (0.2, pile_top)], 5, center=(px, 0.0, pz), phase=0.2,
                             cap_bottom=False, cap_top=True)
            cols = mixc(WHITE[None, :], np.array([[0.55, 0.68, 0.62]], dtype=np.float32), np.clip((1.6 - face_centroids(pv, pf)[:, 1]) / 2.5, 0, 0.7))
            groups["pier"].add(pv, pf, color=cols)
    # rope rail posts on the pier (2 bollards)
    for pz in (pier_z0 + 4.0, pier_z0 + pier_len - 3.0):
        bv, bf = box((pier_x0 + pier_w * 0.5 - 0.25, pier_y + 0.45, pz), (0.36, 0.7, 0.36))
        groups["pier"].add(bv, bf, color=tint_white(rng, 0.9, 0.03))

    # --- rowboat (separate node so the viewer can bob it on the waves) ---
    bx, bz = pier_x0 + 3.8, pier_z0 + pier_len - 4.5
    build_boat(groups, bx, bz, -0.25, rng)


def build_boat(groups: dict[str, Group], bx: float, bz: float, rot: float, rng) -> None:
    """Low-poly clinker rowboat: 6 stations, 5-sided hull cross-section."""
    L = 5.2
    stations = np.linspace(-1.0, 1.0, 6)
    width_factor = [0.62, 0.86, 0.98, 1.0, 0.86, 0.34]
    half_w = 0.95
    gun_y, keel_y = 0.42, -0.42
    verts: list[list[float]] = []
    rings: list[tuple[int, int, int, int]] = []  # (gunL, chineL, keel, chineR) + gunR handled via gunL/gunR
    # cross-section per station: gunL, chineL, keel, chineR, gunR
    for s, wf in zip(stations, width_factor):
        z = s * L * 0.5
        w = half_w * wf
        y_lift = 0.22 * (abs(s) ** 2.4)  # sheer curve: bow/stern rise
        i0 = len(verts)
        verts += [
            [-w, gun_y + y_lift, z],          # gunwale left
            [-w * 0.72, -0.12 + y_lift * 0.4, z],  # chine left
            [0.0, keel_y + y_lift * 0.55, z],  # keel
            [w * 0.72, -0.12 + y_lift * 0.4, z],   # chine right
            [w, gun_y + y_lift, z],           # gunwale right
        ]
        rings.append((i0, i0 + 1, i0 + 2, i0 + 3, i0 + 4))
    faces: list[list[int]] = []
    for k in range(len(rings) - 1):
        a, b = rings[k], rings[k + 1]
        for j in range(4):
            p0, p1 = a[j], a[j + 1]
            q0, q1 = b[j], b[j + 1]
            faces.append([p0, q0, q1])
            faces.append([p0, q1, p1])
    # transom (stern) cap
    a = rings[0]
    faces += [[a[0], a[2], a[1]], [a[0], a[4], a[2]], [a[4], a[3], a[2]]]
    b = rings[-1]
    faces += [[b[0], b[1], b[2]], [b[0], b[2], b[4]], [b[4], b[2], b[3]]]

    v = np.array(verts, dtype=np.float64)
    f = np.array(faces, dtype=np.int64)
    # make sure every face points outward from the hull centre line
    cen = face_centroids(v, f)
    nrm = face_normals(v, f)
    ref = cen - np.array([0.0, 0.05, 0.0])
    ref[:, 2] *= 0.15
    flip = np.einsum("ij,ij->i", nrm, ref) < 0
    f[flip] = f[flip][:, ::-1]
    # hull colours: darker keel, lighter gunwales
    side = (cen[:, 1] - keel_y) / (gun_y - keel_y)
    cols = mixc(np.tile(C(150, 128, 112), (len(f), 1)), np.tile(C(232, 220, 198), (len(f), 1)), np.clip(side, 0, 1))
    rotm = rot_y_matrix(rot)
    v = v @ rotm.T + np.array([bx, 0.22, bz])
    groups["barco"].add(v, f, color=cols)
    # two thwarts (benches)
    for s in (-0.12, 0.2):
        bv, bf = box((0.0, 0.08, s * L), (1.25, 0.14, 0.42))
        bv = bv @ rotm.T + np.array([bx, 0.22, bz])
        groups["barco"].add(bv, bf, color=tint_white(rng, 0.86, 0.03))


# ---------------------------------------------------------------------------
# Sea stacks, coastal & slope boulders
# ---------------------------------------------------------------------------

ICO_V, ICO_F = None, None


def get_ico():
    global ICO_V, ICO_F
    if ICO_V is None:
        ico = trimesh.creation.icosphere(subdivisions=0, radius=1.0)  # 20 faces
        ICO_V = np.asarray(ico.vertices, dtype=np.float64)
        ICO_F = np.asarray(ico.faces, dtype=np.int64)
    return ICO_V, ICO_F


def rock_face_colors(v: np.ndarray, f: np.ndarray, moss: bool = True) -> np.ndarray:
    cen = face_centroids(v, f)
    fn = face_normals(v, f)
    y = cen[:, 1]
    cols = np.ones((len(f), 3), dtype=np.float32) * (0.9 + 0.12 * hash01(cen[:, 0] * 1.3 + cen[:, 2] * 2.1))[:, None]
    # wet darkening near the waterline
    wet = np.clip((2.6 - y) / 2.4, 0.0, 1.0) * 0.75
    cols = mixc(cols, cols * np.array([0.5, 0.6, 0.7], dtype=np.float32), wet)
    # submerged part: dark teal
    sub = np.clip((-y) / 1.6, 0.0, 1.0)
    cols = mixc(cols, cols * np.array([0.38, 0.5, 0.56], dtype=np.float32), sub)
    if moss:
        mo = np.clip(fn[:, 1] * 1.5 - 0.15, 0.0, 1.0) * np.clip((y - 1.8) / 2.2, 0.0, 1.0)
        cols = mixc(cols, cols * np.array([0.68, 0.88, 0.56], dtype=np.float32), mo * 0.85)
    return np.clip(cols, 0.0, 1.0)


def add_rock_column(groups: dict[str, Group], x: float, z: float, radius: float, height: float,
                    seed: int, sides: int = 5, rings: int = 4) -> None:
    rng = np.random.default_rng(seed)
    y_base = -8.0
    profile = []
    for i in range(rings + 1):
        t = i / rings
        y = y_base + (height - y_base) * (t ** 0.9)
        r = radius * ((1.0 - t) ** 0.55) * float(rng.uniform(0.82, 1.15))
        if i == rings:
            r = 0.0
        profile.append((max(r, 0.0), y))
    v, f = revolve(profile, sides, center=(0.0, 0.0, 0.0), phase=float(rng.uniform(0, 6.28)),
                   cap_bottom=False, cap_top=False)
    # radial + vertical wobble on non-apex vertices (index < len(v)-1)
    apex = len(v) - 1
    for vi in range(apex):
        v[vi, 0] += float(rng.uniform(-0.28, 0.28)) * radius * 0.35
        v[vi, 2] += float(rng.uniform(-0.28, 0.28)) * radius * 0.35
        v[vi, 1] += float(rng.uniform(-0.05, 0.05)) * height
    v[:, 0] += x
    v[:, 2] += z
    groups["rochas_costeiras"].add(v, f, color=rock_face_colors(v, f, moss=True))


def add_boulder(groups: dict[str, Group], pos, scale, seed: int, moss: bool = True) -> None:
    rng = np.random.default_rng(seed)
    iv, if_ = get_ico()
    v = iv.copy()
    v[:, 0] *= scale[0]
    v[:, 1] *= scale[1]
    v[:, 2] *= scale[2]
    v = jitter_verts(v, amp=0.24 * min(scale), seed=seed, freq=1.1)
    ry = float(rng.uniform(0.0, 6.28))
    v = v @ rot_y_matrix(ry).T + np.asarray(pos, dtype=np.float64)
    groups["rochas_costeiras"].add(v, if_, color=rock_face_colors(v, if_, moss=moss))


SEA_STACKS = [
    (-92.0, 14.0, 8.5, 17.0), (-76.0, 50.0, 5.5, 10.0), (40.0, -98.0, 9.0, 19.0),
    (80.0, -62.0, 6.0, 12.0), (96.0, 28.0, 7.0, 13.0), (72.0, 74.0, 4.5, 7.5),
    (-30.0, -104.0, 6.5, 14.0),
]


def build_rocks(groups: dict[str, Group]) -> None:
    rng = np.random.default_rng(77)
    for k, (x, z, r, h) in enumerate(SEA_STACKS):
        add_rock_column(groups, x, z, r, h, seed=900 + k, sides=5, rings=4)
        # companion boulders at the base
        for j in range(2):
            a = rng.uniform(0, 6.28)
            bx = x + math.cos(a) * (r + rng.uniform(2.5, 5.0))
            bz = z + math.sin(a) * (r + rng.uniform(2.5, 5.0))
            sc = rng.uniform(1.8, 3.2)
            add_boulder(groups, (bx, rng.uniform(-0.6, 0.3), bz), (sc, sc * rng.uniform(0.8, 1.4), sc), seed=950 + k * 5 + j)

    # coastal boulders skipping the cove corridor
    placed = 0
    tries = 0
    while placed < 13 and tries < 200:
        tries += 1
        ang = rng.uniform(0.0, 2.0 * math.pi)
        deg = (math.degrees(ang) + 180.0) % 360.0 - 180.0
        if abs(deg) < 34.0:
            continue
        r = rng.uniform(84.0, 110.0)
        x, z = r * math.sin(ang), r * math.cos(ang)
        if float(terrain_h(np.array([x]), np.array([z]))[0]) > -1.0:
            continue
        sc = rng.uniform(1.5, 3.4)
        add_boulder(groups, (x, rng.uniform(-0.8, 0.45), z), (sc, sc * rng.uniform(0.9, 1.7), sc), seed=1200 + placed)
        placed += 1

    # inland slope boulders
    placed = 0
    tries = 0
    while placed < 9 and tries < 300:
        tries += 1
        ang = rng.uniform(0.0, 2.0 * math.pi)
        r = rng.uniform(48.0, 78.0)
        x, z = r * math.sin(ang), r * math.cos(ang)
        y = float(terrain_h(np.array([x]), np.array([z]))[0])
        if y < 4.0 or y > 26.0:
            continue
        if abs(x) < 7.5 and z > 32.0:
            continue
        sc = rng.uniform(0.8, 1.7)
        add_boulder(groups, (x, y + sc * 0.25, z), (sc * 1.2, sc * 0.85, sc * 1.1), seed=1500 + placed)
        placed += 1


# ---------------------------------------------------------------------------
# Vegetation (low-poly pines + icosahedron bushes)
# ---------------------------------------------------------------------------

def build_vegetation(groups: dict[str, Group]) -> None:
    rng = np.random.default_rng(2026)
    n_pines, n_bushes = 120, 100

    # --- pine candidates ---
    cand = 2600
    cx = rng.uniform(-116.0, 116.0, cand)
    cz = rng.uniform(-116.0, 116.0, cand)
    cy = terrain_h(cx, cz)
    eps = 0.8
    hx = terrain_h(cx + eps, cz) - terrain_h(cx - eps, cz)
    hz = terrain_h(cx, cz + eps) - terrain_h(cx, cz - eps)
    slope = np.degrees(np.arctan(np.sqrt(hx * hx + hz * hz) / (2.0 * eps)))
    r = np.sqrt(cx * cx + cz * cz)
    fang = np.degrees(np.arctan2(cx, cz))
    near_stair = (np.abs(cx) < 8.0) & (cz > 32.0) & (cz < 99.0)
    cove_sand = (np.abs(fang) < 31.0) & (cy < 4.0)
    grove = fbm2(cx * 1.25, cz * 1.25, seed=5) > -0.22
    landmark = (((cx - GRAVEYARD_POS[0]) ** 2 + (cz - GRAVEYARD_POS[1]) ** 2 < 12.0 ** 2) |
                ((cx - RUIN_POS[0]) ** 2 + (cz - RUIN_POS[1]) ** 2 < 8.0 ** 2) |
                ((cx - MONOLITH_POS[0]) ** 2 + (cz - MONOLITH_POS[1]) ** 2 < 9.0 ** 2) |
                ((cx - ABANDONED_CHAPEL[0]) ** 2 + (cz - ABANDONED_CHAPEL[1]) ** 2 < 9.0 ** 2) |
                _in_cane_zone(cx, cz, 1.5))
    valid = (slope < 34.0) & (cy > 3.0) & (cy < 28.4) & (r > 47.0) & (~near_stair) & (~cove_sand) & grove & (~landmark)
    ids = np.where(valid)[0]
    rng.shuffle(ids)
    ids = ids[:n_pines]

    # templates: 4-sided open trunk, 5-sided cone (unit radius/height at y=0)
    trunk_v, trunk_f = revolve([(1.0, 0.0), (0.8, 1.0)], 4, phase=math.pi / 4, cap_bottom=False, cap_top=False)
    cone_v, cone_f = revolve([(1.0, 0.0), (0.0, 1.0)], 5, phase=0.2, cap_bottom=False, cap_top=False)
    cone_bot_v, cone_bot_f = revolve([(1.0, 0.0), (0.0, 1.0)], 5, phase=0.2, cap_bottom=True, cap_top=False)
    foliage_tints = [C(242, 255, 236), C(212, 242, 222), C(255, 240, 206), C(196, 232, 232), C(230, 236, 200)]
    trunk_tint = C(214, 206, 196)

    for k, idx in enumerate(ids):
        x, y, z = float(cx[idx]), float(cy[idx]), float(cz[idx])
        sc = float(rng.uniform(0.9, 1.55))
        ry = float(rng.uniform(0.0, 6.28))
        rot = rot_y_matrix(ry)
        tint = foliage_tints[int(rng.integers(0, len(foliage_tints)))]
        # trunk
        tv = trunk_v * np.array([0.3 * sc, 3.6 * sc, 0.3 * sc])
        tv[:, 1] -= 0.35
        tv = tv @ rot.T + np.array([x, y, z])
        groups["troncos"].add(tv, trunk_f, color=trunk_tint * float(rng.uniform(0.85, 1.0)))
        # lower tier (with base cap; cap faces are the last 5 faces -> darkened)
        r0, h0, y0 = 2.45 * sc, 3.6 * sc, y + 1.35 * sc
        v0 = jitter_verts(cone_bot_v, 0.14, seed=k * 7 + 1, freq=1.4) * np.array([r0, h0, r0])
        v0 = v0 @ rot_y_matrix(ry + 0.3).T + np.array([x, y0, z])
        c0 = np.tile(tint, (len(cone_bot_f), 1)) * 0.9
        c0[-5:] *= 0.5  # dark underside of the skirt
        groups["vegetacao"].add(v0, cone_bot_f, color=np.clip(c0, 0, 1))
        # upper tier (open cone, slightly brighter)
        r1, h1, y1 = 1.6 * sc, 3.1 * sc, y + 3.35 * sc
        v1 = jitter_verts(cone_v, 0.12, seed=k * 7 + 2, freq=1.4) * np.array([r1, h1, r1])
        v1 = v1 @ rot_y_matrix(ry + 1.1).T + np.array([x, y1, z])
        c1 = np.tile(np.clip(tint * 1.06, 0, 1), (len(cone_f), 1))
        groups["vegetacao"].add(v1, cone_f, color=c1)

    # --- bushes ---
    cand_b = 2000
    bx = rng.uniform(-118.0, 118.0, cand_b)
    bz = rng.uniform(-118.0, 118.0, cand_b)
    by = terrain_h(bx, bz)
    hx = terrain_h(bx + eps, bz) - terrain_h(bx - eps, bz)
    hz = terrain_h(bx, bz + eps) - terrain_h(bx, bz - eps)
    bslope = np.degrees(np.arctan(np.sqrt(hx * hx + hz * hz) / (2.0 * eps)))
    br = np.sqrt(bx * bx + bz * bz)
    b_stair = (np.abs(bx) < 6.5) & (bz > 32.0) & (bz < 97.0)
    b_landmark = (((bx - GRAVEYARD_POS[0]) ** 2 + (bz - GRAVEYARD_POS[1]) ** 2 < 11.0 ** 2) |
                  ((bx - RUIN_POS[0]) ** 2 + (bz - RUIN_POS[1]) ** 2 < 8.0 ** 2) |
                  ((bx - MONOLITH_POS[0]) ** 2 + (bz - MONOLITH_POS[1]) ** 2 < 9.0 ** 2) |
                  ((bx - ABANDONED_CHAPEL[0]) ** 2 + (bz - ABANDONED_CHAPEL[1]) ** 2 < 9.5 ** 2) |
                  _in_cane_zone(bx, bz, 1.0))
    bvalid = (bslope < 36.0) & (by > 2.0) & (by < 30.1) & ((br > 43.0) | (by < 29.0)) & (~b_stair) & (~b_landmark)
    bids = np.where(bvalid)[0]
    rng.shuffle(bids)
    bids = bids[:n_bushes]
    iv, if_ = get_ico()
    bush_tints = [C(236, 228, 190), C(204, 232, 204), C(255, 250, 214), C(186, 218, 218), C(232, 220, 180)]
    for k, idx in enumerate(bids):
        x, y, z = float(bx[idx]), float(by[idx]), float(bz[idx])
        sr = float(rng.uniform(0.75, 1.65))
        v = iv * np.array([sr * 1.3, sr * 0.82, sr * 1.3])
        v = jitter_verts(v, amp=0.24 * sr, seed=4000 + k, freq=1.3)
        v = v @ rot_y_matrix(float(rng.uniform(0, 6.28))).T + np.array([x, y + sr * 0.42, z])
        tint = bush_tints[int(rng.integers(0, len(bush_tints)))]
        cen = face_centroids(v, if_)
        hgt = np.clip((cen[:, 1] - (y - sr * 0.4)) / (1.6 * sr), 0.0, 1.0)
        cols = np.tile(tint, (len(if_), 1)) * (0.66 + 0.36 * hgt)[:, None]
        groups["vegetacao_arbustos"].add(v, if_, color=np.clip(cols, 0, 1))


# ---------------------------------------------------------------------------
# Static ocean mesh embedded in the GLB (for standalone completeness)
# ---------------------------------------------------------------------------

def build_ocean_base(groups: dict[str, Group]) -> None:
    n_rings, n_sec = 16, 28
    t = np.linspace(0.0, 1.0, n_rings)
    radii = 4.0 + 696.0 * (t ** 2.0)
    angles = np.linspace(0.0, 2.0 * math.pi, n_sec, endpoint=False)
    rr, aa = np.meshgrid(radii, angles, indexing="ij")
    ox = rr * np.cos(aa)
    oz = rr * np.sin(aa)
    oy = (0.26 * np.sin(ox * 0.06 + oz * 0.025) + 0.16 * np.cos(oz * 0.08 - ox * 0.03)) * np.clip(rr / 40.0, 0.25, 1.0)
    verts = np.stack([ox.ravel(), oy.ravel(), oz.ravel()], axis=-1)
    faces = []
    for r in range(n_rings - 1):
        for s in range(n_sec):
            s2 = (s + 1) % n_sec
            a = r * n_sec + s
            b = r * n_sec + s2
            c = (r + 1) * n_sec + s2
            d = (r + 1) * n_sec + s
            faces.append([a, b, c])
            faces.append([a, c, d])
    f = np.array(faces, dtype=np.int64)
    f = orient_up(verts, f)
    groups["oceano_base"].add(verts, f, color=WHITE)


# ---------------------------------------------------------------------------
# Materials, GLB sampler patch, main
# ---------------------------------------------------------------------------

def make_materials(tex: dict[str, object]) -> dict[str, PBRMaterial]:
    def pbr(name: str, key: str, **kw) -> PBRMaterial:
        return PBRMaterial(name=name, baseColorTexture=tex[key], metallicFactor=0.0,
                           roughnessFactor=1.0, **kw)

    return {
        "stone": pbr("mat_stone", "stone"),
        "slate": pbr("mat_slate", "slate"),
        "rock": pbr("mat_rock", "rock"),
        "wood": pbr("mat_wood", "wood"),
        "iron": pbr("mat_iron", "iron"),
        "pine": pbr("mat_pine", "pine"),
        "bark": pbr("mat_bark", "bark"),
        "terrain": pbr("mat_terrain", "terrain"),
        "banner": pbr("mat_banner", "banner", doubleSided=True),
        "cana": pbr("mat_cana", "cana", doubleSided=True),
        "window": PBRMaterial(name="mat_window", baseColorTexture=tex["window"], metallicFactor=0.0,
                              roughnessFactor=1.0, emissiveFactor=[1.0, 1.0, 1.0],
                              emissiveTexture=tex["window"]),
        "flame": PBRMaterial(name="mat_tochas", baseColorFactor=[1.0, 0.86, 0.72, 1.0], metallicFactor=0.0,
                             roughnessFactor=1.0, emissiveFactor=[1.0, 0.55, 0.18]),
        "ocean": PBRMaterial(name="mat_oceano_base", baseColorFactor=[0.10, 0.33, 0.45, 0.85],
                             metallicFactor=0.0, roughnessFactor=0.2, alphaMode="BLEND", doubleSided=True),
    }


def patch_glb_nearest(path: str) -> None:
    """Rewrite the GLB JSON chunk so every texture uses NEAREST filtering / REPEAT wrap."""
    with open(path, "rb") as fh:
        data = fh.read()
    magic, version, _ = struct.unpack_from("<4sII", data, 0)
    assert magic == b"glTF" and version == 2
    jlen, jtype = struct.unpack_from("<II", data, 12)
    assert jtype == 0x4E4F534A
    js = json.loads(data[20:20 + jlen].decode("utf-8"))
    rest = data[20 + jlen:]
    js["samplers"] = [{"magFilter": 9728, "minFilter": 9728, "wrapS": 10497, "wrapT": 10497}]
    for t in js.get("textures", []):
        t["sampler"] = 0
    js["asset"]["generator"] = "castle-psx procedural generator (trimesh + numpy + Pillow)"
    jb = json.dumps(js, separators=(",", ":")).encode("utf-8")
    jb += b" " * ((4 - len(jb) % 4) % 4)
    total = 12 + 8 + len(jb) + len(rest)
    out = struct.pack("<4sII", b"glTF", 2, total) + struct.pack("<II", len(jb), 0x4E4F534A) + jb + rest
    with open(path, "wb") as fh:
        fh.write(out)


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(2031)
    print("[1/4] Generating PSX 4-bit textures (32x32 / 64x64)...")
    tex = generate_all_textures()
    mats = make_materials(tex)

    groups: dict[str, Group] = {
        # terrain (neutral detail texture, colour from face vertex colours)
        "ilha_rocha": Group("ilha_rocha", mats["terrain"], tile_m=7.0),
        "rocha_umida": Group("rocha_umida", mats["terrain"], tile_m=7.0),
        "areia_costa": Group("areia_costa", mats["terrain"], tile_m=6.0),
        "relva_planalto": Group("relva_planalto", mats["terrain"], tile_m=7.0),
        "rochas_costeiras": Group("rochas_costeiras", mats["rock"], tile_m=4.5),
        # architecture
        "muralhas": Group("muralhas", mats["stone"], tile_m=4.2),
        "torres": Group("torres", mats["stone"], tile_m=4.2),
        "torre_menagem": Group("torre_menagem", mats["stone"], tile_m=4.2),
        "telhados": Group("telhados", mats["slate"], tile_m=3.6),
        "portao": Group("portao", mats["wood"], tile_m=2.8),
        "grade_ferro": Group("grade_ferro", mats["iron"], tile_m=1.8),
        "ponte": Group("ponte", mats["stone"], tile_m=4.0),
        "escadaria": Group("escadaria", mats["stone"], tile_m=3.6),
        "pier": Group("pier", mats["wood"], tile_m=2.4),
        "barco": Group("barco", mats["wood"], tile_m=2.2),
        "fogueiras": Group("fogueiras", mats["wood"], tile_m=1.6),
        "aderecos": Group("aderecos", mats["wood"], tile_m=1.6),
        "ruinas": Group("ruinas", mats["stone"], tile_m=3.6),
        "detalhes_pedra": Group("detalhes_pedra", mats["stone"], tile_m=3.0),
        "janelas_iluminadas": Group("janelas_iluminadas", mats["window"], tile_m=1.0),
        "tochas": Group("tochas", mats["flame"], tile_m=1.0),
        "velas": Group("velas", mats["flame"], tile_m=1.0),
        "canavial": Group("canavial", mats["cana"], tile_m=2.0),
        "bandeiras": Group("bandeiras", mats["banner"], tile_m=1.0),
        # vegetation
        "vegetacao": Group("vegetacao", mats["pine"], tile_m=3.0),
        "troncos": Group("troncos", mats["bark"], tile_m=1.8),
        "vegetacao_arbustos": Group("vegetacao_arbustos", mats["pine"], tile_m=2.4),
        # static ocean mesh inside the GLB
        "oceano_base": Group("oceano_base", mats["ocean"], flat=False, tile_m=40.0, uv_mode="planar_xz"),
    }

    print("[2/4] Building low-poly island, castle, landmarks, props, vegetation and ocean...")
    build_island(groups)
    build_walls_and_towers(groups)
    build_keep(groups)
    build_gatehouse(groups)
    build_chapel(groups, rng)
    build_well(groups, rng)
    build_props(groups, rng)
    build_bridge_stairs_pier(groups)
    build_bonfires(groups)
    build_rocks(groups)
    build_graveyard(groups, rng)
    build_ruin(groups, rng)
    build_monoliths(groups, rng)
    build_cane_field(groups, rng)
    build_abandoned_chapel(groups, rng)
    build_altars(groups, rng)
    build_carcasses(groups, rng)
    build_invasion(groups, rng)
    build_vegetation(groups)
    build_ocean_base(groups)

    print("[3/4] Finalising sub-meshes (flat shading + vertex colours)...")
    scene = trimesh.Scene()
    total_v = total_f = 0
    print(f"{'Sub-mesh':<22} {'Verts':>8} {'Tris':>7}")
    print("-" * 40)
    for name, grp in groups.items():
        if grp.tri_count == 0:
            print(f"{name:<22} {'0':>8} {'0':>7} (EMPTY!)")
            continue
        mesh = finalize(grp)
        scene.add_geometry(mesh, geom_name=name, node_name=name)
        nv, nf = len(mesh.vertices), len(mesh.faces)
        total_v += nv
        total_f += nf
        print(f"{name:<22} {nv:>8,} {nf:>7,}")
    print("-" * 40)
    print(f"{'TOTAL':<22} {total_v:>8,} {total_f:>7,}")

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "castle_island.glb")
    print(f"[4/4] Exporting {out_path} ...")
    scene.export(out_path)
    patch_glb_nearest(out_path)
    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"Done in {time.perf_counter() - t0:.2f}s | triangles: {total_f:,} | file size: {size_mb:.2f} MB")


if __name__ == "__main__":
    main()
