"""PSX-style procedural pixel-art textures - hard 4-bit (<=16 colour) look.

Sizes match real PlayStation 1 texture habits: most maps are 32x32 and the
hero maps are 64x64 (the hardware allowed up to 256x256, but 64x64 / 32x32
with a 16-entry CLUT were the norm).  Every pixel is painted directly on the
pixel grid using a fixed palette (no gradients, no blur, no filtering) so the
result stays crisp when sampled with NEAREST filtering.

Run this module directly to write ``textures_preview.png`` (nearest-neighbour
upscaled contact sheet).
"""

from __future__ import annotations

import time
import numpy as np
from PIL import Image, ImageDraw

PAL = list[tuple[int, int, int]]


def _render(idx: np.ndarray, palette: PAL) -> Image.Image:
    pal = np.asarray(palette, dtype=np.uint8)
    assert len(palette) <= 16, f"PSX 4-bit palette exceeded: {len(palette)}"
    return Image.fromarray(pal[idx], mode="RGB")


def _span(idx: np.ndarray, x0: int, y0: int, w: int, h: int, color: int) -> None:
    """Fill a wrapping rectangle in palette-index space."""
    S = idx.shape[0]
    ys = np.arange(y0, y0 + h) % S
    xs = np.arange(x0, x0 + w) % S
    idx[np.ix_(ys, xs)] = color


def _set(idx: np.ndarray, x: int, y: int, color: int) -> None:
    S = idx.shape[0]
    idx[y % S, x % S] = color


# ---------------------------------------------------------------------------
# 1. Stone masonry (64x64, 16 colours) - chunky blocks, 1px bevel, moss clusters
# ---------------------------------------------------------------------------

def stone_masonry(seed: int = 101) -> Image.Image:
    rng = np.random.default_rng(seed)
    S = 64
    PALETTE: PAL = [
        (40, 38, 48), (64, 60, 74),            # 0 dark mortar, 1 mortar
        (96, 90, 88), (120, 112, 102),         # 2 stone dark, 3 stone
        (140, 130, 116), (160, 150, 132),      # 4 stone mid, 5 stone light
        (184, 172, 150), (108, 106, 112),      # 6 highlight, 7 cool grey
        (152, 130, 104), (58, 52, 54),         # 8 tan, 9 deep shadow
        (48, 82, 48), (70, 106, 56),           # 10 moss dark, 11 moss
        (96, 130, 64), (126, 150, 74),         # 12 moss light, 13 moss hi
        (44, 40, 46), (170, 158, 134),         # 14 chip, 15 cream
    ]
    # (base, highlight, shadow) families
    FAMILIES = [(4, 6, 2), (5, 6, 3), (3, 5, 2), (7, 5, 2), (8, 15, 3),
                (15, 6, 4), (2, 4, 9), (4, 6, 3), (5, 6, 2), (3, 5, 2)]
    ROWS = [
        (0, 0, [24, 20, 20]),
        (16, 12, [20, 24, 20]),
        (32, 4, [18, 22, 24]),
        (48, 14, [22, 20, 22]),
    ]
    idx = np.full((S, S), 1, dtype=int)

    blocks = []  # (x0, y0, w, h)
    for y0, off, widths in ROWS:
        x = off
        for w in widths:
            blocks.append((x, y0, w, 16))
            x += w

    for bi, (x0, y0, w, h) in enumerate(blocks):
        base, hi, lo = FAMILIES[(bi * 3 + 1) % len(FAMILIES)]
        # dark vertical mortar at the block's left edge
        _span(idx, x0, y0 + 1, 1, h - 2, 0)
        # block interior
        _span(idx, x0 + 1, y0 + 1, w - 2, h - 2, base)
        # 1px pixel bevel
        _span(idx, x0 + 1, y0 + 1, w - 2, 1, hi)        # top
        _span(idx, x0 + 1, y0 + 1, 1, h - 2, hi)        # left
        _span(idx, x0 + 1, y0 + h - 2, w - 2, 1, lo)    # bottom
        _span(idx, x0 + w - 2, y0 + 1, 1, h - 2, lo)    # right
        # chips on corners
        if (bi * 7 + 3) % 5 == 0:
            _span(idx, x0 + 1, y0 + 1, 2, 2, 14)
        if (bi * 5 + 1) % 6 == 0:
            _span(idx, x0 + w - 3, y0 + h - 3, 2, 2, 14)
        # occasional crack (2-4 px)
        if (bi * 11) % 7 == 3:
            cx = x0 + w // 2
            for k in range(3):
                _set(idx, cx + (k % 2), y0 + 4 + k * 2, 14)
        # single carved joint mark
        if (bi * 13) % 5 == 2:
            _set(idx, x0 + w - 5, y0 + 5, lo)
            _set(idx, x0 + w - 4, y0 + 6, lo)
        # tan / cream accent pixels
        if (bi * 17) % 4 == 1:
            _set(idx, x0 + 3, y0 + 8, 8)
        if (bi * 19) % 6 == 4:
            _set(idx, x0 + 5, y0 + 11, 15)

    # dark mortar lines at the bottom of each row + mortar shadows
    for y0 in (15, 31, 47, 63):
        _span(idx, 0, y0, S, 1, 0)
    for y0 in (0, 16, 32, 48):
        # top mortar joint is lighter on the left of each block
        _span(idx, 0, y0, S, 1, 1)

    def moss_blob(cx: int, cy: int, w: int, h: int) -> None:
        # hand-shaded chunky moss cluster: hi top-left, dark bottom-right
        for dy in range(h):
            for dx in range(w):
                if dx + dy >= max(w, h) + 1:
                    continue
                c = 11
                if dx == 0 and dy == 0:
                    c = 13
                elif dx + dy <= 1:
                    c = 12
                elif dx + dy >= max(w, h) - 1:
                    c = 10
                _set(idx, cx + dx, cy + dy, c)

    # moss clusters: heavier on the lower rows, hugging joints
    clusters = [
        (2, 26, 4, 3), (21, 29, 3, 2), (44, 27, 5, 3), (60, 30, 3, 2),
        (14, 44, 6, 3), (36, 46, 4, 3), (55, 45, 4, 2), (4, 58, 5, 3),
        (27, 59, 6, 3), (46, 59, 4, 3), (60, 55, 3, 3), (10, 12, 3, 2),
        (50, 9, 3, 2), (33, 34, 2, 2), (6, 34, 2, 2), (57, 19, 2, 2),
    ]
    for (cx, cy, w, h) in clusters:
        moss_blob(cx, cy, w, h)
    # dark damp pixels under the biggest clusters
    for (cx, cy, w, h) in [(2, 26, 4, 6), (14, 44, 6, 3), (27, 59, 6, 3), (44, 27, 5, 3)]:
        for dx in range(w):
            _set(idx, cx + dx, cy + h, 10 if dx % 2 else 9)
    return _render(idx, PALETTE)


# ---------------------------------------------------------------------------
# 2. Slate roof (32x32, 10 colours) - two overlapping rows of scalloped shingles
# ---------------------------------------------------------------------------

def slate_roof(seed: int = 404) -> Image.Image:
    rng = np.random.default_rng(seed)
    S = 32
    PALETTE: PAL = [
        (10, 14, 28), (24, 32, 56), (32, 44, 74), (42, 56, 92),
        (54, 70, 112), (72, 90, 134), (98, 116, 160), (36, 58, 78),
        (52, 48, 74), (128, 144, 178),
    ]
    LADDER = {1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 6, 7: 4, 8: 3}
    idx = np.full((S, S), 0, dtype=int)
    # 3 overlapping rows of scalloped 8px shingles: (y0, offset, body rows)
    ROWS = [(0, 0, 8), (10, 4, 9), (21, 0, 8)]
    tile_bases: dict[tuple[int, int], int] = {}

    def tile_colors(row_i: int, col: int, base: int):
        light = LADDER[base]
        dark = 1
        # scallop rows below body: (row offset, dx start, dx end, color)
        return light, dark

    def draw_tile(x0: int, y0: int, body: int, base: int) -> None:
        light = LADDER[base]
        dark = 1
        # body of the shingle (8 px wide incl. highlight/shadow cols)
        _span(idx, x0, y0, 7, body, base)
        _span(idx, x0, y0, 1, body, light)            # left highlight
        _span(idx, x0 + 6, y0, 2, body, dark)         # right shadow + gap
        _span(idx, x0, y0 + body - 1, 7, 1, dark)     # bottom lip shadow
        # rounded scallop below the lip: 3 rows, narrowing
        sc = [(1, 6, base), (2, 5, base), (3, 4, dark)]
        for k, (dx0, dx1, col) in enumerate(sc):
            for dx in range(dx0, dx1 + 1):
                c = col
                if k == 0 and dx == dx0:
                    c = light
                elif k == 2 and dx in (dx0, dx1):
                    c = 0
                _set(idx, x0 + dx, y0 + body + k, c)
        # occasional glint pixel
        if base in (4, 5) and (x0 + y0) % 3 == 0:
            _set(idx, x0 + 2, y0 + 2, 9)
        elif base == 3 and (x0 + y0) % 5 == 0:
            _set(idx, x0 + 3, y0 + 3, 4)

    # deterministic base tones per tile
    palette_cycle = [2, 3, 4, 5, 7, 8, 3, 4, 5, 3, 2, 4]

    def row_tile_base(row_i: int, col: int) -> int:
        return palette_cycle[(row_i * 5 + col * 3 + 1) % len(palette_cycle)]

    # bottom row first, then middle, then top; finally re-stamp bottom scallops
    # (which wrap below y=31) on top of the top row to keep the texture seamless.
    y0, off, body = ROWS[2]
    for c in range(4):
        draw_tile(c * 8 + off, y0, body, row_tile_base(2, c))
    y0, off, body = ROWS[1]
    for c in range(4):
        draw_tile(c * 8 + off, y0, body, row_tile_base(1, c))
    y0, off, body = ROWS[0]
    for c in range(4):
        draw_tile(c * 8 + off, y0, body, row_tile_base(0, c))
    # a few worn / teal pixels
    for _ in range(4):
        _set(idx, int(rng.integers(0, S)), int(rng.integers(0, S)), 7 if rng.random() < 0.5 else 9)
    return _render(idx, PALETTE)


# ---------------------------------------------------------------------------
# 3. Rock (32x32, 10 colours) - chunky voronoi facets with cracks and moss
# ---------------------------------------------------------------------------

def rock(seed: int = 202) -> Image.Image:
    rng = np.random.default_rng(seed)
    S = 32
    PALETTE: PAL = [
        (34, 34, 42), (66, 68, 76), (86, 86, 90), (102, 98, 94),
        (120, 114, 104), (138, 130, 116), (158, 148, 130), (126, 112, 96),
        (52, 82, 48), (84, 114, 60),
    ]
    n = 6
    sx = np.array([3.0, 15.0, 26.0, 8.0, 21.0, 29.0]) + rng.uniform(-1.5, 1.5, n)
    sy = np.array([4.0, 2.0, 7.0, 17.0, 20.0, 27.0]) + rng.uniform(-1.5, 1.5, n)
    yy, xx = np.meshgrid(np.arange(S), np.arange(S), indexing="ij")
    xx = xx.astype(np.float32) + 0.5
    yy = yy.astype(np.float32) + 0.5
    d1 = np.full((S, S), 1e9, dtype=np.float32)
    d2 = np.full((S, S), 1e9, dtype=np.float32)
    near = np.zeros((S, S), dtype=int)
    offx = np.zeros((S, S), dtype=np.float32)
    offy = np.zeros((S, S), dtype=np.float32)
    for k in range(n):
        for ox in (-S, 0, S):
            for oy in (-S, 0, S):
                dx = xx - (sx[k] + ox)
                dy = yy - (sy[k] + oy)
                d = np.sqrt(dx * dx + dy * dy)
                closer = d < d1
                d2 = np.where(closer, d1, np.minimum(d2, d))
                near = np.where(closer, k, near)
                offx = np.where(closer, dx, offx)
                offy = np.where(closer, dy, offy)
                d1 = np.where(closer, d, d1)
    edge = d2 - d1
    facet_tones = [3, 4, 5, 6, 2, 4]
    tones = np.array(facet_tones)
    base = tones[near].astype(int)
    idx = base.copy()
    diag = offx + offy  # negative = upper-left (lit side)
    idx = np.where((edge > 2.0) & (diag < -3.5) & (base >= 3) & (base <= 5), base + 1, idx)
    idx = np.where((edge > 2.0) & (diag > 3.5) & (base >= 4), base - 1, idx)
    # horizontal strata bands across facets
    band = ((yy.astype(int) + near * 5) // 4) % 2 == 0
    idx = np.where((edge > 2.2) & band & (base >= 3) & (base <= 4), base + 1, idx)
    idx = np.where((edge > 2.2) & (~band) & (base == 5), base - 1, idx)
    # cracks on cell borders
    idx = np.where(edge < 1.3, 0, idx)
    # moss: only along cracks in the lower-left quadrant (sparse, broken up)
    hashp = ((np.arange(S)[None, :] * 7 + np.arange(S)[:, None] * 13 + near * 5) % 5) == 0
    ms = (edge >= 1.3) & (edge < 2.8) & (yy > 15) & hashp & ((yy > 22) | (xx < 12))
    idx = np.where(ms, 8, idx)
    ms2 = ms & (((np.arange(S)[None, :] + np.arange(S)[:, None]) % 3) == 0)
    idx = np.where(ms2, 9, idx)
    return _render(idx, PALETTE)


# ---------------------------------------------------------------------------
# 4. Wood planks (32x32, 6 colours) - four chunky boards with grain & nails
# ---------------------------------------------------------------------------

def wood_planks(seed: int = 505) -> Image.Image:
    S = 32
    PALETTE: PAL = [
        (40, 26, 18), (64, 42, 26), (88, 58, 36),
        (108, 74, 46), (130, 94, 58), (152, 158, 170),
    ]
    idx = np.full((S, S), 0, dtype=int)
    bases = [2, 3, 3, 2]
    joints = [10, 22, 6, 18]
    for p in range(4):
        x0 = p * 8
        b = bases[p]
        _span(idx, x0 + 1, 0, 6, S, b)
        _span(idx, x0 + 1, 0, 1, S, min(4, b + 1))      # left highlight edge
        _span(idx, x0 + 6, 0, 1, S, 1)                  # right shadow edge
        # meandering grain lines
        for g, tone in ((0, 1), (1, 4)):
            base_x = x0 + 3 + g * 2
            for y in range(S):
                gx = base_x + int(round(1.15 * np.sin(y * 0.42 + p * 1.9 + g * 2.2)))
                gx = min(x0 + 5, max(x0 + 2, gx))
                if (y + g * 2 + p) % 6 != 5:
                    _set(idx, gx, y, tone)
        # horizontal butt joint
        jy = joints[p]
        _span(idx, x0 + 1, jy, 6, 1, 0)
        _span(idx, x0 + 1, jy + 1, 6, 1, 4 if p % 2 else min(4, b + 1))
        # nails
        _set(idx, x0 + 2, 3, 5)
        _set(idx, x0 + 2, 4, 0)
        _set(idx, x0 + 2, 27, 5)
        _set(idx, x0 + 2, 28, 0)
        # knot
        if p in (1, 3):
            ky = 12 if p == 1 else 15
            _span(idx, x0 + 3, ky, 2, 2, 1)
            _set(idx, x0 + 4, ky + 1, 0)
            _set(idx, x0 + 2, ky, 4)
    return _render(idx, PALETTE)


# ---------------------------------------------------------------------------
# 5. Dark iron (32x32, 8 colours) - plates, rivets, rust
# ---------------------------------------------------------------------------

def dark_iron(seed: int = 606) -> Image.Image:
    S = 32
    PALETTE: PAL = [
        (22, 24, 32), (40, 44, 58), (60, 66, 84), (86, 94, 116),
        (128, 138, 162), (112, 64, 36), (76, 46, 30), (158, 98, 52),
    ]
    idx = np.full((S, S), 1, dtype=int)
    # dithered sheen patches
    yy, xx = np.meshgrid(np.arange(S), np.arange(S), indexing="ij")
    idx = np.where(((xx + yy * 2) % 16 < 3) & (yy < 14), 2, idx)
    # plate borders
    for o in (0, 16):
        _span(idx, o, 0, 16, 1, 2)
        _span(idx, 0, o, 1, 16, 2)
        _span(idx, o, 15 + (16 if o else 0), 16 if o else 16, 1, 0)
        _span(idx, 15 + (16 if o else 0), o, 1, 16, 0)
    _span(idx, 15, 0, 1, S, 0)
    _span(idx, 16, 0, 1, S, 2)
    # rivets 2x2 at four spots per plate
    for py in (4, 20):
        for px in (4, 20):
            for ox in (0, 8):
                for oy in (0, 8):
                    rx, ry = px + ox, py + oy
                    _span(idx, rx, ry, 2, 2, 3)
                    _set(idx, rx, ry, 4)
                    _set(idx, rx + 2, ry + 2, 0)
                    _set(idx, rx + 2, ry + 1, 2)
    # rust blotches
    for (rx, ry, w, h) in [(19, 22, 7, 5), (3, 18, 5, 4), (26, 5, 4, 3)]:
        for dy in range(h):
            for dx in range(w):
                if dx + dy > w + h - 5:
                    continue
                c = 6 if (dx + dy) % 2 == 0 else 5
                if dx == 0 and dy == 0:
                    c = 7
                if dx == w - 1 and dy == h - 1:
                    c = 0
                _set(idx, rx + dx, ry + dy, c)
    return _render(idx, PALETTE)


# ---------------------------------------------------------------------------
# 6. Pine foliage (32x32, 6 colours) - two 8x8 needle motifs tiled in checker
# ---------------------------------------------------------------------------

_PINE_A = [
    "44033044",
    "04222240",
    "03211230",
    "32100123",
    "21000012",
    "10011001",
    "00122100",
    "01233210",
]
_PINE_B = [
    "44300344",
    "03211330",
    "03211230",
    "42010124",
    "21000012",
    "10011001",
    "00122100",
    "01233210",
]


def pine_foliage(seed: int = 909) -> Image.Image:
    PALETTE: PAL = [
        (8, 30, 28), (14, 44, 36), (22, 60, 46),
        (36, 82, 56), (54, 104, 66), (80, 128, 78),
    ]
    S = 32
    idx = np.zeros((S, S), dtype=int)
    for cy in range(4):
        for cx in range(4):
            motif = _PINE_A if (cx + cy) % 2 == 0 else _PINE_B
            for y in range(8):
                row = motif[y if cy % 2 == 0 else 7 - y]
                if cx % 2 == 1:
                    row = row[::-1]
                for x in range(8):
                    idx[cy * 8 + y, cx * 8 + x] = int(row[x])
    return _render(idx, PALETTE)


# ---------------------------------------------------------------------------
# 7. Bark (32x32, 5 colours) - meandering vertical ridges
# ---------------------------------------------------------------------------

def bark(seed: int = 1010) -> Image.Image:
    S = 32
    PALETTE: PAL = [
        (36, 24, 16), (56, 38, 24), (78, 54, 34), (100, 72, 44), (124, 92, 56),
    ]
    idx = np.zeros((S, S), dtype=int)
    for y in range(S):
        for k in range(4):
            c = k * 8 + 4 + int(round(2.0 * np.sin(y * 0.42 + k * 1.9)))
            for dx, col in ((-1, 4), (0, 3), (1, 2), (2, 2), (3, 1), (-2, 1), (-3, 0), (4, 0)):
                _set(idx, c + dx, y, col)
            # alternate ridges slightly darker
            if k % 2 == 1:
                for dx in (-1, 0):
                    x = (c + dx) % S
                    idx[y, x] = max(0, idx[y, x] - 1)
    return _render(idx, PALETTE)


# ---------------------------------------------------------------------------
# 8. Terrain detail (32x32, 5 neutral tones) - multiplied by vertex colours
# ---------------------------------------------------------------------------

def terrain_detail(seed: int = 707) -> Image.Image:
    rng = np.random.default_rng(seed)
    S = 32
    PALETTE: PAL = [
        (150, 148, 142), (168, 166, 158), (186, 184, 176),
        (202, 200, 192), (216, 214, 206),
    ]
    idx = np.full((S, S), 2, dtype=int)
    # dithered organic patches
    for _ in range(9):
        cx, cy = int(rng.integers(0, S)), int(rng.integers(0, S))
        tone = int(rng.choice([1, 3, 1, 3, 0]))
        for _ in range(int(rng.integers(4, 9))):
            _set(idx, cx + int(rng.integers(-2, 3)), cy + int(rng.integers(-1, 2)), tone)
    # pebbles: 2x2 bright block + shadow row
    for _ in range(5):
        px, py = int(rng.integers(0, S)), int(rng.integers(0, S))
        _span(idx, px, py, 2, 2, 4)
        _set(idx, px, py, 3)
        _span(idx, px, py + 2, 2, 1, 1)
    # dark specks
    for _ in range(12):
        _set(idx, int(rng.integers(0, S)), int(rng.integers(0, S)), 0)
    return _render(idx, PALETTE)


# ---------------------------------------------------------------------------
# 9. Banner (32x32, 14 colours) - crimson cloth, folds, gold tower heraldry
# ---------------------------------------------------------------------------

def banner_fabric(seed: int = 1212) -> Image.Image:
    S = 32
    PALETTE: PAL = [
        (52, 12, 18),    # 0 edge dark
        (88, 18, 24),    # 1 deep
        (116, 24, 30),   # 2 red low
        (144, 32, 34),   # 3 red mid
        (172, 42, 38),   # 4 red hi
        (200, 58, 44),   # 5 red glow
        (40, 10, 16),    # 6 outline
        (122, 84, 28),   # 7 gold dark
        (170, 122, 38),  # 8 gold
        (208, 160, 52),  # 9 gold light
        (242, 208, 98),  # 10 gold hi
        (96, 24, 26),    # 11 emblem shadow
        (230, 196, 120), # 12 pale gold
        (72, 14, 22),    # 13 crimson deep
    ]
    idx = np.zeros((S, S), dtype=int)
    # folds: 4px vertical bands with a light crest every 8px
    fold_cols = [2, 2, 3, 4, 5, 4, 3, 2, 1, 2, 3, 4, 5, 4, 3, 2]
    for y in range(S):
        for x in range(S):
            idx[y, x] = fold_cols[(x + (y // 8)) % 16]
    # outer dark border + gold dotted trim
    for i in range(S):
        idx[0, i] = idx[S - 1, i] = idx[i, 0] = idx[i, S - 1] = 0
        if i % 2 == 0 and 1 < i < S - 2:
            idx[1, i] = idx[S - 2, i] = idx[i, 1] = idx[i, S - 2] = 9
        elif 1 < i < S - 2:
            idx[1, i] = idx[i, 1] = 8
            idx[S - 2, i] = idx[i, S - 2] = 7
    # heraldic tower emblem (boolean masks)
    emblem = np.zeros((S, S), dtype=bool)
    emblem[6:10, 10:13] = True
    emblem[6:10, 15:18] = True
    emblem[6:10, 20:23] = True
    emblem[10:25, 11:22] = True
    emblem[23:25, 10:23] = True
    gate = np.zeros((S, S), dtype=bool)
    gate[19:25, 14:18] = True
    gate[18:19, 15:17] = True
    gate[17:18, 15:16] = True
    dil = emblem.copy()
    for sy in (-1, 0, 1):
        for sx in (-1, 0, 1):
            dil |= np.roll(emblem, (sy, sx), axis=(0, 1))
    outline = dil & ~emblem
    idx[outline] = 6
    # gold fill shaded from left(light) to right(dark) with dither
    for y in range(S):
        for x in range(S):
            if emblem[y, x]:
                t = (x - 10) / 12.0
                if x <= 13:
                    c = 10 if (x + y) % 2 == 0 else 9
                elif x <= 16:
                    c = 9 if (x + y) % 2 == 0 else 8
                elif x <= 19:
                    c = 8 if (x + y) % 2 == 0 else 7
                else:
                    c = 7
                if y in (11, 12):
                    c = 9 if x <= 16 else 8
                idx[y, x] = c
    # gate opening
    for y in range(S):
        for x in range(S):
            if gate[y, x]:
                idx[y, x] = 13 if (y > 21 and x > 15) else 1
    gdil = gate.copy()
    for sy, sx in ((-1, 0), (0, -1), (0, 1)):
        gdil |= np.roll(gate, (sy, sx), axis=(0, 1))
    idx[gdil & ~gate & emblem] = 6
    # bottom gold stripe
    _span(idx, 4, 26, 24, 2, 8)
    _span(idx, 4, 26, 24, 1, 9)
    for x in range(5, 28, 3):
        _set(idx, x, 27, 7)
    # tattered shadow along the bottom
    _span(idx, 1, 29, 30, 1, 0)
    return _render(idx, PALETTE)


# ---------------------------------------------------------------------------
# 10. Window glow (32x32, 8 colours) - amber diamond lattice, emissive
# ---------------------------------------------------------------------------

def window_glow(seed: int = 1111) -> Image.Image:
    S = 32
    PALETTE: PAL = [
        (40, 24, 12),    # 0 lead
        (96, 58, 26),    # 1 lead highlight
        (206, 88, 26),   # 2 amber deep
        (238, 116, 32),  # 3 amber
        (252, 146, 44),  # 4 amber mid
        (255, 176, 68),  # 5 amber light
        (255, 206, 112), # 6 amber hi
        (255, 234, 170), # 7 pale
    ]
    idx = np.zeros((S, S), dtype=int)
    for y in range(S):
        for x in range(S):
            a = (x + y) % 8
            b = (x - y) % 8
            ca = (x + y) // 8
            cb = (x - y) // 8
            h = (ca * 37 + cb * 91 + 13) % 11
            tone = [3, 4, 5, 4, 3, 6, 4, 5, 2, 4, 5][h]
            # tiny vertical gradient inside each pane: upper-left brighter
            if a == 2 and b == 2:
                tone = min(6, tone + 1)
            if a == 6 and b == 6:
                tone = max(2, tone - 1)
            # brighter towards the centre of the pane
            if a == 4 and b == 4 and h % 3 == 0:
                tone = 7
            if a == 0 or b == 0:
                idx[y, x] = 0
            elif a == 1 or b == 1:
                idx[y, x] = 1
            else:
                idx[y, x] = tone
    # central iron bar
    _span(idx, 15, 0, 2, S, 0)
    _span(idx, 14, 0, 1, S, 1)
    return _render(idx, PALETTE)


# ---------------------------------------------------------------------------
# 11. Sugarcane blades (32x32, 8 colours) - vertical stalks for the cane field
# ---------------------------------------------------------------------------

def cane_blades(seed: int = 1313) -> Image.Image:
    PALETTE: PAL = [
        (34, 60, 32), (52, 88, 38), (74, 114, 42), (98, 138, 50),
        (128, 158, 62), (160, 172, 78), (190, 184, 100), (212, 200, 128),
    ]
    idx = np.zeros((32, 32), dtype=int)
    for y in range(32):
        for x in range(32):
            # staggered diagonal stalks with bright leaf edges and dark gaps
            sx = (x + (y // 6) * 2) % 8
            if sx == 0:
                c = 0
            elif sx in (1, 2):
                c = 2 if (y + x) % 7 else 3
            elif sx == 3:
                c = 5 if y % 5 < 3 else 4
            elif sx == 4:
                c = 1
            elif sx == 5:
                c = 3 if y % 4 else 4
            elif sx == 6:
                c = 2
            else:
                c = 0 if y % 3 else 1
            if y < 5:
                c = min(6, c + 2)      # dry sunlit tips
            elif y > 27:
                c = max(0, c - 1)      # shaded base
            idx[y, x] = c
    return _render(idx, PALETTE)


# ---------------------------------------------------------------------------
# Registry & preview
# ---------------------------------------------------------------------------

TEXTURE_GENERATORS = {
    "stone": stone_masonry,
    "slate": slate_roof,
    "rock": rock,
    "wood": wood_planks,
    "iron": dark_iron,
    "pine": pine_foliage,
    "bark": bark,
    "terrain": terrain_detail,
    "banner": banner_fabric,
    "window": window_glow,
    "cana": cane_blades,
}


def generate_all_textures() -> dict[str, Image.Image]:
    return {name: fn() for name, fn in TEXTURE_GENERATORS.items()}


def build_preview(textures: dict[str, Image.Image], zoom: int = 5) -> Image.Image:
    names = list(textures.keys())
    cols = 6
    rows = (len(names) + cols - 1) // cols
    cell = 64 * zoom + 16
    W = cols * cell + 16
    H = rows * (cell + 4) + 16
    sheet = Image.new("RGB", (W, H), (12, 14, 26))
    draw = ImageDraw.Draw(sheet)
    for i, name in enumerate(names):
        im = textures[name]
        r, c = divmod(i, cols)
        x = 16 + c * cell
        y = 16 + r * (cell + 4)
        scale = (64 * zoom) // im.width
        big = im.resize((im.width * scale, im.height * scale), Image.Resampling.NEAREST)
        sheet.paste(big, (x + (64 * zoom - big.width) // 2, y + (64 * zoom - big.height) // 2))
        draw.text((x + 2, y + 64 * zoom + 2), f"{name} {im.width}x{im.height}", fill=(226, 214, 170))
    return sheet


if __name__ == "__main__":
    import os
    t0 = time.perf_counter()
    tex = generate_all_textures()
    dt = time.perf_counter() - t0
    print(f"Generated {len(tex)} PSX textures (<=16 colours each) in {dt:.2f}s")
    for k, v in tex.items():
        arr = np.asarray(v)
        print(f"  {k:<8} {v.size[0]}x{v.size[1]}  unique_colors={len(np.unique(arr.reshape(-1, 3), axis=0))}")
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "textures_preview.png")
    build_preview(tex).save(out)
    print("Preview written to", out)
