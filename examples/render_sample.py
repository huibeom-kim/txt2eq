"""Render a few sample character images for testing txt2eq."""

import os

from PIL import Image, ImageDraw, ImageFont


HERE = os.path.dirname(os.path.abspath(__file__))


def find_serif_font():
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
        "/usr/share/fonts/TTF/DejaVuSerif.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


def render_char(ch: str, out_path: str, size: int = 480, font_size: int = 360):
    img = Image.new("L", (size, size), color=255)  # white bg
    draw = ImageDraw.Draw(img)
    font_path = find_serif_font()
    font = ImageFont.truetype(font_path, font_size) if font_path else ImageFont.load_default()

    bbox = draw.textbbox((0, 0), ch, font=font)
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    x = (size - w) // 2 - bbox[0]
    y = (size - h) // 2 - bbox[1]
    draw.text((x, y), ch, fill=0, font=font)
    img.save(out_path)
    return out_path


def main():
    targets = [
        ("pi.png", "π"),     # π
        ("digit5.png", "5"),
        ("letterA.png", "A"),
    ]
    for name, ch in targets:
        path = os.path.join(HERE, name)
        render_char(ch, path)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
