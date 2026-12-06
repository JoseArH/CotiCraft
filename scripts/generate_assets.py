"""Genera los iconos PNG e ICO oficiales de CotiCraft en assets/."""
from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "assets"


def _draw_coticraft_icon(size: int = 256, stop_variant: bool = False) -> Image.Image:
    scale = 4
    s = size * scale
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    bg_color = (200, 30, 30, 255) if stop_variant else (27, 102, 225, 255)
    pad = int(s * 0.06)
    radius = int(s * 0.22)
    draw.rounded_rectangle(
        [pad, pad, s - pad, s - pad],
        radius=radius,
        fill=bg_color,
    )

    # Sutil borde interior luminoso
    border_pad = int(s * 0.08)
    draw.rounded_rectangle(
        [border_pad, border_pad, s - border_pad, s - border_pad],
        radius=int(radius * 0.9),
        outline=(255, 255, 255, 45),
        width=max(2, int(s * 0.012)),
    )

    cx, cy = s / 2, s / 2
    if stop_variant:
        sq = int(s * 0.23)
        draw.rounded_rectangle(
            [cx - sq, cy - sq, cx + sq, cy + sq],
            radius=int(s * 0.05),
            fill=(255, 255, 255, 255),
        )
    else:
        # Cubo isométrico 3D wireframe + nodo acento esmeralda (#0D9468)
        r = s * 0.30
        dx = r * 0.866
        dy = r * 0.50
        top = (cx, cy - r)
        tr = (cx + dx, cy - dy)
        br = (cx + dx, cy + dy)
        bot = (cx, cy + r)
        bl = (cx - dx, cy + dy)
        tl = (cx - dx, cy - dy)
        center = (cx, cy)

        lw = max(3, int(s * 0.055))
        # Caras sutiles traslúcidas para dar volumen CAD
        draw.polygon([top, tr, center, tl], fill=(255, 255, 255, 36))
        draw.polygon([tl, center, bot, bl], fill=(255, 255, 255, 20))

        # Contorno hexagonal
        hex_pts = [top, tr, br, bot, bl, tl, top]
        draw.line(hex_pts, fill=(255, 255, 255, 255), width=lw, joint="curve")
        # Aristas internas hacia el centro
        for pt in (tl, tr, bot):
            draw.line([center, pt], fill=(255, 255, 255, 235), width=max(2, int(lw * 0.85)))

        # Vértice acento esmeralda (#0D9468) en el nodo superior-derecho y centro
        nr = int(s * 0.055)
        draw.ellipse(
            [cx - nr, cy - nr, cx + nr, cy + nr],
            fill=(13, 148, 104, 255),
            outline=(255, 255, 255, 255),
            width=max(2, int(s * 0.018)),
        )
        nr2 = int(s * 0.042)
        draw.ellipse(
            [tr[0] - nr2, tr[1] - nr2, tr[0] + nr2, tr[1] + nr2],
            fill=(13, 148, 104, 255),
            outline=(255, 255, 255, 255),
            width=max(2, int(s * 0.015)),
        )

    return img.resize((size, size), Image.Resampling.LANCZOS)


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    main_img = _draw_coticraft_icon(256, stop_variant=False)
    main_png = ASSETS_DIR / "coticraft.png"
    main_ico = ASSETS_DIR / "coticraft.ico"
    main_img.save(main_png, format="PNG")
    main_img.save(
        main_ico,
        format="ICO",
        sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )

    stop_img = _draw_coticraft_icon(256, stop_variant=True)
    stop_ico = ASSETS_DIR / "coticraft_stop.ico"
    stop_img.save(
        stop_ico,
        format="ICO",
        sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )
    print(f"Generated assets: {main_png}, {main_ico}, {stop_ico}")


if __name__ == "__main__":
    main()
