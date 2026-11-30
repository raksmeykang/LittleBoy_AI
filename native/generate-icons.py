"""Generate the favicon and PWA icons from native/littleboy.svg.

Run from anywhere:  python3 native/generate-icons.py
Requires Pillow and PyGObject (GdkPixbuf SVG loader).
"""

from __future__ import annotations

from pathlib import Path

import gi
from PIL import Image, ImageDraw

gi.require_version("GdkPixbuf", "2.0")
from gi.repository import GdkPixbuf  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SOURCE = Path(__file__).resolve().parent / "littleboy.svg"
OUT = ROOT / "littlebit_launcher" / "static"


def render_svg(target_height: int) -> Image.Image:
    """Render the source SVG at a target height, preserving its aspect ratio."""
    pixbuf = GdkPixbuf.Pixbuf.new_from_file_at_size(str(SOURCE), -1, target_height)
    width, height = pixbuf.get_width(), pixbuf.get_height()
    rowstride, channels = pixbuf.get_rowstride(), pixbuf.get_n_channels()
    pixels = pixbuf.get_pixels()

    rows = []
    for y in range(height):
        start = y * rowstride
        row = bytes(pixels[start : start + width * channels])
        if channels == 3:
            row = b"".join(row[i : i + 3] + b"\xff" for i in range(0, len(row), 3))
        rows.append(row)
    return Image.frombytes("RGBA", (width, height), b"".join(rows))


def gradient(size: int, radius: int) -> Image.Image:
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    for x in range(size):
        t = x / max(1, size - 1)
        color = (
            int(124 + (70 - 124) * t),
            int(140 + (214 - 140) * t),
            int(255 + (176 - 255) * t),
            255,
        )
        draw.line((x, 0, x, size), fill=color)
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, size - 1, size - 1), radius=radius, fill=255)
    image.putalpha(mask)
    return image


def make_icon(size: int, maskable: bool = False) -> Image.Image:
    canvas = gradient(size, radius=max(8, size // 5))
    art_height = int(size * (0.62 if maskable else 0.74))
    art = render_svg(art_height)
    x = (size - art.width) // 2
    y = (size - art.height) // 2
    canvas.paste(art, (x, y), art)
    return canvas


def make_favicon() -> str:
    """Square favicon that wraps the tall source SVG on a themed background."""
    source = SOURCE.read_text(encoding="utf-8")
    inner = source[source.index("<svg") :]
    inner = inner[inner.index(">") + 1 : inner.rindex("</svg>")]
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop stop-color="#7c8cff"/><stop offset="1" stop-color="#46d6b0"/>
    </linearGradient>
  </defs>
  <rect width="64" height="64" rx="14" fill="url(#bg)"/>
  <g transform="translate(23.2 7) scale(0.147)">
    <svg xmlns="http://www.w3.org/2000/svg" width="120" height="340" viewBox="0 0 120 340">{inner}</svg>
  </g>
</svg>
"""


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "favicon.svg").write_text(make_favicon(), encoding="utf-8")
    print(OUT / "favicon.svg")

    for name, size, maskable in (
        ("icon-192.png", 192, False),
        ("icon-512.png", 512, False),
        ("icon-maskable-512.png", 512, True),
    ):
        path = OUT / name
        make_icon(size, maskable).save(path, format="PNG", optimize=True)
        print(path)


if __name__ == "__main__":
    main()
