# Little Sparrow pixel sparrow

The red sparrow as a 16 × 16 mosaic of patches. At its standard 224-pixel input, BioCLIP 2's ViT-L/14 cuts every image into a 16 × 16 grid of patches before it sees anything. This script does the same to the Fourier sparrow: it draws the smooth bird, averages its color inside each patch, and lays the patches out as tiles. The bird is identical in the light and dark versions; only the background changes.

`pixel-sparrow-preview.png` shows the light version, the dark version, and the dark version with the optional eye glint, each with its favicons at true size.

## Setup

You need Python 3.9 or newer with NumPy and Pillow. The script stands on its own and doesn't need any files from the earlier brand images.

```bash
pip install numpy pillow
```

Save the code below as `pixel_sparrow.py` and run it from your repository root so the images land in `media/brand/`. It finishes in under a second.

```bash
python pixel_sparrow.py
```

| File | What it is |
|---|---|
| `pixel-sparrow-light.png` | 1024 px, on ivory |
| `pixel-sparrow-dark.png` | 1024 px, the same bird on woodland green |
| `pixel-sparrow.png` | 1024 px, transparent, for either background |
| `pixel-sparrow.svg` | Crisp vector tiles, transparent |
| `pixel-sparrow-16.png` | True pixel art, one patch per pixel, for a favicon |
| `pixel-sparrow-32.png` | Two pixels per patch, for a favicon |

## How it works

The script works in three steps. First it draws the Fourier sparrow: the outline rebuilt from its first 16 harmonics, a wing from 6, and an eye, filled with the same reds as the rest of the brand. Next it lays a 16 × 16 grid of 48-unit patches over the drawing and measures, for each patch, how much of it the bird covers and the bird's average color there. Finally it keeps every patch at least 45 percent covered, makes the eye one ink patch and the bill one gold patch, and draws each patch as a rounded tile.

Because the colors come from averaging the gradient-filled bird, the mosaic keeps its shading without any colors chosen by hand: the wing darkens toward the tail, and the breast glows.

## The dark version

The reds hold up well on woodland green, but the eye patch is nearly the color of the background, so on dark it reads as a gap. Set `EYE_GLINT = True` near the top of the script to add a small cream catchlight to the eye. The glint goes into every version, light and dark, so the bird stays identical across backgrounds, and the 32-pixel favicon gets a one-pixel glint too.

## The code

Save this as `pixel_sparrow.py`.

```python
"""
pixel_sparrow.py — the Little Sparrow as a 16 x 16 patch mosaic.

At its standard 224-pixel input, BioCLIP 2's ViT-L/14 cuts every image
into a 16 x 16 grid of patches before it sees anything. This script does
the same to the Fourier sparrow: it draws the smooth bird from 16
harmonics, averages its color inside each patch, and lays the patches out
as tiles. The bird's colors are identical in every version; only the
background changes.

    pip install numpy pillow
    python pixel_sparrow.py

Writes to media/brand/:
  pixel-sparrow-light.png   1024 px, on ivory
  pixel-sparrow-dark.png    1024 px, the same bird on woodland green
  pixel-sparrow.png         1024 px, transparent: works on either background
  pixel-sparrow.svg         crisp vector tiles, transparent
  pixel-sparrow-16.png      true pixel art, one patch per pixel (favicon)
  pixel-sparrow-32.png      two pixels per patch (favicon)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

OUT = Path("media/brand")

# ── Colors ──────────────────────────────────────────────────────────────
IVORY, WOODLAND = "#F8F6EF", "#13241F"          # light and dark backgrounds
GARNET, CRIMSON, SCARLET = "#6B0A24", "#A5132F", "#D4243A"
VERMILION, FLAME, CREAM = "#EE4639", "#FF8B5E", "#FFF3E3"
INK, GOLD = "#16231E", "#F6C430"

# The eye patch is nearly the color of the dark background, so on woodland
# green it reads as a gap. True adds a small cream catchlight to the eye in
# every version, so the bird stays identical across backgrounds.
EYE_GLINT = False


def hex_rgb(color):
    c = color.lstrip("#")
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


# ── Smooth shapes, drawn with anti-aliasing ─────────────────────────────
@dataclass
class Shape:
    """Closed Bézier paths: [start, (c1, c2, end), ...]."""
    paths: list

    def polygons(self, xf, steps=28):
        polys = []
        for path in self.paths:
            pts = [xf(*path[0])]
            p0 = np.array(path[0], float)
            for c1, c2, p3 in path[1:]:
                c1, c2, p3 = (np.array(v, float) for v in (c1, c2, p3))
                t = np.linspace(0, 1, steps)[1:, None]
                curve = ((1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * c1
                         + 3 * (1 - t) * t ** 2 * c2 + t ** 3 * p3)
                pts.extend(xf(x, y) for x, y in curve)
                p0 = p3
            polys.append(pts)
        return polys


def smooth(points, corners=(), tension=0.38):
    """A smooth closed Bézier path through `points`; `corners` stay sharp."""
    P = [np.array(p, float) for p in points]
    n = len(P)
    tangents = []
    for i in range(n):
        d = P[(i + 1) % n] - P[i - 1]
        tangents.append(None if i in corners else d / np.hypot(*d))
    path = [tuple(P[0])]
    for i in range(n):
        a, b = P[i], P[(i + 1) % n]
        chord = np.hypot(*(b - a))
        ta = tangents[i] if tangents[i] is not None else (b - a) / chord
        tb = tangents[(i + 1) % n]
        tb = tb if tb is not None else (b - a) / chord
        path.append((tuple(a + ta * chord * tension),
                     tuple(b - tb * chord * tension), tuple(b)))
    return path


def blob(points, corners=(), tension=0.38):
    return Shape([smooth(points, corners, tension)])


def polygon(points):
    pts = [(float(x), float(y)) for x, y in points]
    return Shape([[pts[0], *[(a, b, b) for a, b in zip(pts, pts[1:] + pts[:1])]]])


def ellipse(cx, cy, rx, ry=None, angle=0.0):
    ry = rx if ry is None else ry
    k = 0.5523
    local = [(rx, 0), (rx, k * ry), (k * rx, ry), (0, ry), (-k * rx, ry),
             (-rx, k * ry), (-rx, 0), (-rx, -k * ry), (-k * rx, -ry),
             (0, -ry), (k * rx, -ry), (rx, -k * ry), (rx, 0)]
    ca, sa = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    pts = [(cx + x * ca - y * sa, cy + x * sa + y * ca) for x, y in local]
    return Shape([[pts[0]] + [tuple(pts[i:i + 3]) for i in range(1, 13, 3)]])


def rounded_square(x, y, size, r):
    x0, y0, x1, y1, k = x, y, x + size, y + size, 0.5523 * r
    segs = [((x0 + r, y0), (x1 - r, y0), (x1 - r, y0)),
            ((x1 - r + k, y0), (x1, y0 + r - k), (x1, y0 + r)),
            ((x1, y0 + r), (x1, y1 - r), (x1, y1 - r)),
            ((x1, y1 - r + k), (x1 - r + k, y1), (x1 - r, y1)),
            ((x1 - r, y1), (x0 + r, y1), (x0 + r, y1)),
            ((x0 + r - k, y1), (x0, y1 - r + k), (x0, y1 - r)),
            ((x0, y1 - r), (x0, y0 + r), (x0, y0 + r)),
            ((x0, y0 + r - k), (x0 + r - k, y0), (x0 + r, y0))]
    return Shape([[(x0 + r, y0), *segs]])


@dataclass
class Xf:
    """Scale and shift from design units to canvas pixels."""
    s: float = 1.0
    dx: float = 0.0
    dy: float = 0.0

    def __call__(self, x, y):
        return self.s * x + self.dx, self.s * y + self.dy


@dataclass
class Solid:
    color: str
    alpha: float = 1.0


@dataclass
class Linear:
    p1: tuple
    p2: tuple
    stops: list  # [(offset, color) or (offset, color, alpha), ...]


@dataclass
class Radial:
    c: tuple
    r: float
    stops: list


@dataclass
class Layer:
    shape: Shape
    paint: object
    opacity: float = 1.0


def _stops(stops):
    off = np.array([s[0] for s in stops], float)
    col = np.array([hex_rgb(s[1]) for s in stops], float)
    alp = np.array([s[2] if len(s) > 2 else 1.0 for s in stops], float)
    return off, col, alp


SS = 4  # supersampling for smooth edges


def _mask(polys, box):
    x0, y0, x1, y1 = box
    m = Image.new("L", ((x1 - x0) * SS, (y1 - y0) * SS), 0)
    d = ImageDraw.Draw(m)
    for poly in polys:
        d.polygon([((x - x0) * SS, (y - y0) * SS) for x, y in poly], fill=255)
    return np.asarray(m.reduce(SS), np.float32) / 255.0


def _paint(paint, xf, box):
    x0, y0, x1, y1 = box
    if isinstance(paint, Solid):
        rgb = np.empty((y1 - y0, x1 - x0, 3), np.float32)
        rgb[:] = hex_rgb(paint.color)
        return rgb, paint.alpha
    ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float32) + 0.5
    if isinstance(paint, Linear):
        (ax, ay), (bx, by) = xf(*paint.p1), xf(*paint.p2)
        dx, dy = bx - ax, by - ay
        t = ((xs - ax) * dx + (ys - ay) * dy) / (dx * dx + dy * dy)
    else:
        cx, cy = xf(*paint.c)
        t = np.hypot(xs - cx, ys - cy) / (paint.r * xf.s)
    t = np.clip(t, 0, 1)
    off, col, alp = _stops(paint.stops)
    rgb = np.dstack([np.interp(t, off, col[:, k]) for k in range(3)])
    return rgb.astype(np.float32), np.interp(t, off, alp).astype(np.float32)


def _box(polys, size):
    xs = [x for p in polys for x, _ in p]
    ys = [y for p in polys for _, y in p]
    W, H = size
    box = (max(0, math.floor(min(xs)) - 1), max(0, math.floor(min(ys)) - 1),
           min(W, math.ceil(max(xs)) + 2), min(H, math.ceil(max(ys)) + 2))
    return box if box[2] > box[0] and box[3] > box[1] else None


def draw(canvas, layers, xf=Xf()):
    """Composite layers onto an RGBA canvas (in place) and return it."""
    for layer in layers:
        polys = layer.shape.polygons(xf)
        box = _box(polys, canvas.size)
        if box is None:
            continue
        alpha = _mask(polys, box)
        rgb, paint_alpha = _paint(layer.paint, xf, box)
        alpha = alpha * paint_alpha * layer.opacity
        tile = np.clip(np.rint(np.dstack([rgb, alpha * 255.0])), 0, 255)
        canvas.alpha_composite(Image.fromarray(tile.astype(np.uint8), "RGBA"),
                               dest=box[:2])
    return canvas


# ── The Fourier sparrow ─────────────────────────────────────────────────
# The sparrow's outline and folded wing, in a 1000 x 1000 design space.
OUTLINE = [(884, 300), (808, 258), (790, 210), (722, 180), (648, 190), (596, 226),
           (517, 299), (448, 378), (388, 466), (336, 552), (262, 650), (196, 728),
           (226, 738), (214, 774), (290, 712), (366, 660), (428, 698), (536, 728),
           (652, 706), (756, 636), (814, 542), (834, 452), (828, 378), (818, 338)]
OUTLINE_CORNERS = {0, 1, 11, 12, 13, 23}     # bill tip and tail tips stay sharp
WING = [(588, 300), (510, 336), (432, 410), (364, 500), (300, 600),
        (252, 676), (330, 652), (436, 626), (540, 584), (622, 520),
        (664, 440), (668, 360)]
EYE = (746, 292)


def spectrum(points, corners, n=1024):
    """Fourier coefficients of a closed outline, sampled evenly along it."""
    P = np.array(blob(points, corners=corners).polygons(Xf())[0])
    keep = np.r_[True, np.hypot(*np.diff(P, axis=0).T) > 1e-9]
    P = P[keep]
    if np.allclose(P[0], P[-1]):
        P = P[:-1]
    Q = np.vstack([P, P[:1]])
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(Q, axis=0).T))]
    t = np.linspace(0, s[-1], n, endpoint=False)
    z = np.interp(t, s, Q[:, 0]) + 1j * np.interp(t, s, Q[:, 1])
    return np.fft.fft(z) / n


def harmonics(coef, K):
    """The outline rebuilt from its first K harmonics, Lanczos-smoothed."""
    n = len(coef)
    k = np.fft.fftfreq(n, 1 / n)
    c = np.where(np.abs(k) <= K, coef * np.sinc(k / (K + 1)), 0)
    z = np.fft.ifft(c * n)
    return list(zip(z.real, z.imag))


def fourier_sparrow(K=16, wing_K=6):
    """The smooth sparrow: silhouette from K harmonics, wing from wing_K."""
    body = polygon(harmonics(spectrum(OUTLINE, OUTLINE_CORNERS), K))
    wing = polygon(harmonics(spectrum(WING, {5}), wing_K))
    ex, ey = EYE
    return [Layer(body, Linear((380, 690), (800, 260),
                               [(0, CRIMSON), (0.55, SCARLET), (1, VERMILION)])),
            Layer(body, Radial((735, 500), 280,
                               [(0, FLAME, 0.75), (0.5, VERMILION, 0.35),
                                (1, VERMILION, 0)])),
            Layer(wing, Linear((640, 330), (270, 660),
                               [(0, SCARLET), (0.35, CRIMSON), (1, GARNET)])),
            Layer(ellipse(ex, ey, 30), Solid(CREAM)),
            Layer(ellipse(ex, ey, 21), Solid(INK))]


# ── Patches: the sparrow as a ViT-L/14 sees it ──────────────────────────
N, CELL = 16, 48          # a 16 x 16 grid of 48-unit patches
GX, GY = 156, 93          # where the grid sits over the drawing


def patchify(layers, k=24):
    """How much of each patch the drawing covers, and its average color."""
    size = N * k
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    s = k / CELL
    draw(img, layers, Xf(s, -GX * s, -GY * s))
    a = np.asarray(img, np.float32) / 255
    a = a.reshape(N, k, N, k, 4).transpose(0, 2, 1, 3, 4).reshape(N, N, k * k, 4)
    alpha = a[..., 3]
    rgb = (a[..., :3] * alpha[..., None]).sum(2) / np.maximum(alpha.sum(-1), 1e-6)[..., None]
    return alpha.mean(-1), rgb * 255


def pixel_sparrow(threshold=0.45):
    """The sprite: {(row, col): color} for every patch the bird fills."""
    cover, rgb = patchify(fourier_sparrow())
    eye = (int((EYE[1] - GY) // CELL), int((EYE[0] - GX) // CELL))
    sprite = {}
    for r in range(N):
        for c in range(N):
            if (r, c) == eye:
                sprite[r, c] = INK                    # the eye: one dark patch
            elif cover[r, c] < threshold:
                continue                              # mostly empty: leave it out
            elif r == eye[0] and c >= eye[1] + 2:
                sprite[r, c] = GOLD                   # the bill
            else:
                sprite[r, c] = "#%02X%02X%02X" % tuple(int(round(v)) for v in rgb[r, c])
    return sprite


# ── Output ──────────────────────────────────────────────────────────────
def tiles(sprite, gap=5, radius=9, glint=EYE_GLINT):
    """One rounded square per patch, in design units."""
    out = []
    for (r, c), color in sprite.items():
        x, y = GX + c * CELL + gap / 2, GY + r * CELL + gap / 2
        out.append(Layer(rounded_square(x, y, CELL - gap, radius), Solid(color)))
        if glint and color == INK:
            out.append(Layer(rounded_square(x + 9, y + 9, 11, 3), Solid(CREAM)))
    return out


def frame(sprite, gap=5, pad=0.08):
    """A square around the tiles, nudged slightly toward the head so the
    bird looks centered."""
    rows, cols = [r for r, _ in sprite], [c for _, c in sprite]
    x0, x1 = GX + min(cols) * CELL + gap / 2, GX + (max(cols) + 1) * CELL - gap / 2
    y0, y1 = GY + min(rows) * CELL + gap / 2, GY + (max(rows) + 1) * CELL - gap / 2
    side = max(x1 - x0, y1 - y0) * (1 + 2 * pad)
    cx, cy = (x0 + x1) / 2 + 0.02 * (x1 - x0), (y0 + y1) / 2
    return cx - side / 2, cy - side / 2, side


def mosaic(sprite, size=1024, background=None, gap=5, radius=9, glint=EYE_GLINT):
    """The tiles as an image; background=None leaves it transparent."""
    x, y, side = frame(sprite, gap)
    s = size / side
    fill = hex_rgb(background) + (255,) if background else (0, 0, 0, 0)
    img = Image.new("RGBA", (size, size), fill)
    return draw(img, tiles(sprite, gap, radius, glint), Xf(s, -x * s, -y * s))


def svg(sprite, gap=5, radius=9, glint=EYE_GLINT):
    x, y, side = frame(sprite, gap)
    rects = []
    for (r, c), color in sprite.items():
        tx, ty = GX + c * CELL + gap / 2, GY + r * CELL + gap / 2
        rects.append(f'<rect x="{tx:g}" y="{ty:g}" width="{CELL - gap:g}" '
                     f'height="{CELL - gap:g}" rx="{radius:g}" fill="{color}"/>')
        if glint and color == INK:
            rects.append(f'<rect x="{tx + 9:g}" y="{ty + 9:g}" width="11" '
                         f'height="11" rx="3" fill="{CREAM}"/>')
    rects = "".join(rects)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'viewBox="{x:.1f} {y:.1f} {side:.1f} {side:.1f}" role="img" '
            f'aria-label="Little Sparrow"><title>Little Sparrow</title>{rects}</svg>')


def pixels(sprite, scale=1, glint=EYE_GLINT):
    """True pixel art: one pixel per patch, enlarged without blurring."""
    img = Image.new("RGBA", (N, N), (0, 0, 0, 0))
    for (r, c), color in sprite.items():
        img.putpixel((c, r), hex_rgb(color) + (255,))
    img = img.resize((N * scale, N * scale), Image.NEAREST)
    if glint and scale > 1:  # at 2 px per patch and up, the eye gets a glint
        for (r, c), color in sprite.items():
            if color == INK:
                img.putpixel((c * scale, r * scale), hex_rgb(CREAM) + (255,))
    return img


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    sprite = pixel_sparrow()
    mosaic(sprite, background=IVORY).save(OUT / "pixel-sparrow-light.png")
    mosaic(sprite, background=WOODLAND).save(OUT / "pixel-sparrow-dark.png")
    mosaic(sprite).save(OUT / "pixel-sparrow.png")
    (OUT / "pixel-sparrow.svg").write_text(svg(sprite))
    pixels(sprite).save(OUT / "pixel-sparrow-16.png")
    pixels(sprite, 2).save(OUT / "pixel-sparrow-32.png")
    print(f"{len(sprite)} patches; images written to {OUT}/")
```

## Using it on your site

Because the bird doesn't change between themes, one transparent file works in both, with no theme swap needed. In the header, replace the inline SVG inside `.brand` with:

```html
<img src="media/brand/pixel-sparrow.svg" alt="" width="43" height="43">
```

For the favicon, the true pixel-art PNGs stay crisp in a browser tab:

```html
<link rel="icon" href="media/brand/pixel-sparrow-32.png" sizes="32x32">
<link rel="icon" href="media/brand/pixel-sparrow-16.png" sizes="16x16">
```

If you show one of the small PNGs at a larger size anywhere, add `image-rendering: pixelated;` to its CSS so the browser enlarges it without blurring.

## Customizing

`mosaic()` and `svg()` take `gap` and `radius` in design units, where each patch is 48 units across. The defaults of 5 and 9 give rounded tiles, and `gap=0, radius=0` gives classic hard-edged pixel art. `pixel_sparrow(threshold=0.45)` sets how much of a patch the bird must cover to earn a tile; lower values fill out the silhouette, and higher values pare it down. Moving the grid with `GX` and `GY` shifts where the patch boundaries fall and changes the pixelation, which is worth trying if you'd like a different tail or crown.
