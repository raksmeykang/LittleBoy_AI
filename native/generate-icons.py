"""Generate the PWA icons from a single description (no image files as source).

Run from anywhere:  python3 native/generate-icons.py
Requires Pillow:    pip install pillow
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "littlebit_launcher" / "static"
FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
)


def font(size: int):
    for candidate in FONT_CANDIDATES:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default(size=size)


def make(size: int, maskable: bool = False) -> Image.Image:
    scale = size / 512
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)

    # Maskable icons keep content inside the safe zone (80% of the canvas).
    inset = int(52 * scale) if maskable else 0
    box = (inset, inset, size - inset, size - inset)
    radius = int(112 * scale)
    draw.rounded_rectangle(box, radius=radius, fill=(26, 29, 48, 255))

    # Gradient accent stripe, drawn as stacked horizontal bands.
    for x in range(box[0], box[2]):
        t = (x - box[0]) / max(1, box[2] - box[0])
        color = (
            int(124 + (70 - 124) * t),
            int(140 + (214 - 140) * t),
            int(255 + (176 - 255) * t),
            255,
        )
        draw.line((x, box[1], x, box[3]), fill=color)

    label = "LB"
    fnt = font(int(200 * scale))
    bbox = draw.textbbox((0, 0), label, font=fnt)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (size - tw) / 2 - bbox[0]
    y = (size - th) / 2 - bbox[1] + int(8 * scale)
    draw.text((x, y), label, font=fnt, fill=(255, 255, 255, 255))
    return image


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, size, maskable in (
        ("icon-192.png", 192, False),
        ("icon-512.png", 512, False),
        ("icon-maskable-512.png", 512, True),
    ):
        path = OUT / name
        make(size, maskable).save(path, format="PNG", optimize=True)
        print(path)


if __name__ == "__main__":
    main()
