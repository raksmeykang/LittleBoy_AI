"""Generate the favicon and PWA icons from native/littleboy.svg.

The supplied artwork is recoloured to a white silhouette on a red background;
its dark detail lines become red cut-outs so the face stays visible.

Run from anywhere:  python3 native/generate-icons.py
Requires Pillow and PyGObject (GdkPixbuf SVG loader).
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import gi
from PIL import Image, ImageDraw

gi.require_version("GdkPixbuf", "2.0")
from gi.repository import GdkPixbuf  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SOURCE = Path(__file__).resolve().parent / "littleboy.svg"
OUT = ROOT / "littlebit_launcher" / "static"
RED = "#dc2626"


def white_svg() -> str:
    """Turn the dark artwork into a white icon with background-coloured details."""
    svg = SOURCE.read_text(encoding="utf-8")
    for color in ("#1e1e1e", "#080808", "#2b2b2b"):
        svg = svg.replace(f'fill="{color}"', 'fill="#ffffff"')
    svg = svg.replace('fill="#050505"', f'fill="{RED}"')
    return svg


def render_svg(target_height: int) -> Image.Image:
    """Render the recoloured SVG at a target height, preserving its aspect ratio."""
    with tempfile.NamedTemporaryFile(
        "w", suffix=".svg", delete=False, encoding="utf-8"
    ) as handle:
        handle.write(white_svg())
        temp_path = handle.name

    try:
        pixbuf = GdkPixbuf.Pixbuf.new_from_file_at_size(temp_path, -1, target_height)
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
    finally:
        Path(temp_path).unlink(missing_ok=True)


def background(size: int, radius: int = 0) -> Image.Image:
    """Solid red canvas, with rounded corners unless it is a maskable icon."""
    image = Image.new("RGBA", (size, size), (220, 38, 38, 255))
    if radius:
        mask = Image.new("L", (size, size), 0)
        ImageDraw.Draw(mask).rounded_rectangle(
            (0, 0, size - 1, size - 1), radius=radius, fill=255
        )
        image.putalpha(mask)
    return image


def make_icon(size: int, maskable: bool = False) -> Image.Image:
    canvas = background(size, radius=0 if maskable else max(8, size // 5))
    art_height = int(size * (0.62 if maskable else 0.74))
    art = render_svg(art_height)
    x = (size - art.width) // 2
    y = (size - art.height) // 2
    canvas.paste(art, (x, y), art)
    return canvas


def make_favicon() -> str:
    """Square favicon that wraps the recoloured artwork on a red background."""
    source = white_svg()
    inner = source[source.index("<svg") :]
    inner = inner[inner.index(">") + 1 : inner.rindex("</svg>")]
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
  <rect width="64" height="64" rx="14" fill="{RED}"/>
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
