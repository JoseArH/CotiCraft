from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from ..models.evidencia import (
    DeteccionIsometrica,
    EvidenciaResult,
    LineaEvidencia,
    Punto3D,
    ReconstruccionTopologica3D,
    ResumenCuantitativo,
    TextoEvidencia,
    VistaVectorialPDF,
)


class OCRExtractor:
    """
    Extractor visual neutral por Visión por Computador para imágenes rasterizadas y páginas escaneadas.
    - Corrige orientación EXIF automáticamente.
    - Clasifica la imagen en 'imagen_plano_2d' (fondo uniforme claro u oscuro con trazos nítidos)
      o 'imagen_foto_o_render' (foto real, croquis sombreado o render 3D único).
    - Para planos 2D multi-vista segmenta vistas ortogonales/isométricas y genera recortes con zoom
      + siluetas limpias sin sesgos ni heurísticas específicas de piezas pasadas.
    - Para fotos/renders/vista única conserva la imagen completa optimizada sin fragmentarla.
    """

    def __init__(self, file_path: str | Path, job_id: str = "ocr_job"):
        self.file_path = Path(file_path)
        self.job_id = job_id

    @staticmethod
    def _compute_foreground_masks(
        rgb_arr: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, bool, bool]:
        """
        Calcula máscaras de primer plano (trazos) agnósticas al color de fondo (claro u oscuro) y color de trazo.
        Retorna: (fg_structural, fg_render, is_uniform_sheet_bg, has_chromatic_separation).
        """
        arr = rgb_arr.astype(np.float32)
        lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        sat = arr.max(axis=2) - arr.min(axis=2)

        frac_light = float((lum > 215.0).mean())
        frac_dark = float((lum < 60.0).mean())
        is_light_bg = frac_light >= frac_dark

        if is_light_bg:
            bg_pixels = arr[lum > 200.0]
            bg_lum = lum[lum > 200.0]
        else:
            bg_pixels = arr[lum < 75.0]
            bg_lum = lum[lum < 75.0]

        bg_std = float(bg_lum.std()) if bg_lum.size > 16 else 999.0
        bg_med = np.median(bg_pixels, axis=0) if bg_pixels.size > 0 else np.median(arr.reshape(-1, 3), axis=0)
        is_uniform_bg = (max(frac_light, frac_dark) > 0.62) and (bg_std < 28.0)

        dist_bg = np.linalg.norm(arr - bg_med, axis=2)

        if is_light_bg:
            # Trazos oscuros neutros prioritarios; si casi no hay, incluir cualquier trazo visible de color
            fg_neutral = (lum < 145.0) & (sat < 48.0)
            if float(fg_neutral.mean()) < 0.0025:
                fg_neutral = (lum < 178.0) & (sat < 55.0)
            if float(fg_neutral.mean()) < 0.0025:
                fg_neutral = dist_bg > 42.0
            fg_render = (dist_bg > 38.0) & ((sat < 62.0) | (lum < 135.0))
            if float(fg_render.mean()) < float(fg_neutral.mean()):
                fg_render = fg_neutral
            colored_dim_cnt = int(((lum < 215.0) & (sat >= 42.0)).sum())
            has_chromatic = (colored_dim_cnt / max(1, int(fg_neutral.sum()))) >= 0.04
        else:
            # Fondo oscuro CAD (ej. AutoCAD negro/gris oscuro con líneas claras o de color)
            fg_neutral = dist_bg > 48.0
            fg_render = dist_bg > 38.0
            has_chromatic = False

        return fg_neutral, fg_render, is_uniform_bg, has_chromatic

    @staticmethod
    def _connected_components(mask: np.ndarray, step: int) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """Encuentra componentes conectados 8-vecinos sobre una grilla submuestreada `step x step`."""
        h_img, w_img = mask.shape
        bh, bw = h_img // step, w_img // step
        if bh <= 4 or bw <= 4:
            return np.zeros((1, 1), dtype=np.int32), []

        m2 = mask[: bh * step, : bw * step].reshape(bh, step, bw, step).any(axis=(1, 3))
        vis = np.zeros_like(m2, dtype=bool)
        comp_grid = np.zeros_like(m2, dtype=np.int32)
        comps: List[Dict[str, Any]] = []
        cid = 0

        ys_all, xs_all = np.where(m2)
        for y0, x0 in zip(ys_all.tolist(), xs_all.tolist()):
            if vis[y0, x0]:
                continue
            cid += 1
            q = deque([(y0, x0)])
            vis[y0, x0] = True
            comp_grid[y0, x0] = cid
            miny = maxy = y0
            minx = maxx = x0
            cnt = 0
            while q:
                y, x = q.popleft()
                cnt += 1
                if y < miny:
                    miny = y
                if y > maxy:
                    maxy = y
                if x < minx:
                    minx = x
                if x > maxx:
                    maxx = x
                for dy in (-1, 0, 1):
                    ny = y + dy
                    if 0 <= ny < bh:
                        for dx in (-1, 0, 1):
                            nx = x + dx
                            if 0 <= nx < bw and m2[ny, nx] and not vis[ny, nx]:
                                vis[ny, nx] = True
                                comp_grid[ny, nx] = cid
                                q.append((ny, nx))

            x0_px, y0_px = minx * step, miny * step
            x1_px = min(w_img, (maxx + 1) * step)
            y1_px = min(h_img, (maxy + 1) * step)
            comps.append({
                "id": cid,
                "cnt": cnt,
                "x0": x0_px,
                "y0": y0_px,
                "x1": x1_px,
                "y1": y1_px,
                "w": x1_px - x0_px,
                "h": y1_px - y0_px,
            })
        return comp_grid, comps

    @staticmethod
    def _diagonal_fraction(mask_sub: np.ndarray) -> float:
        if mask_sub.shape[0] < 6 or mask_sub.shape[1] < 6:
            return 0.0
        sub = mask_sub.astype(np.float32)
        gx = sub[1:-1, 2:] - sub[1:-1, :-2]
        gy = sub[2:, 1:-1] - sub[:-2, 1:-1]
        mag = np.hypot(gx, gy)
        valid = mag > 0.5
        if int(valid.sum()) < 20:
            return 0.0
        ang = np.degrees(np.arctan2(gy[valid], gx[valid])) % 90.0
        return float(((ang > 14.0) & (ang < 76.0)).mean())

    @staticmethod
    def _iou_1d(a0: float, a1: float, b0: float, b1: float) -> float:
        inter = max(0.0, min(a1, b1) - max(a0, b0))
        union = max(a1, b1) - min(a0, b0)
        return (inter / union) if union > 0 else 0.0

    @staticmethod
    def _render_clean_and_rectified(
        sub_mask: np.ndarray,
        k_yx: float,
        sil_path: Path,
        rect_path: Optional[Path] = None,
        pad_out: int = 24,
    ) -> None:
        """
        Exporta la silueta limpia en negro sobre fondo blanco (para inspect.compare_picture)
        y, si se solicita rectificación anisotrópica, su versión des-estirada.
        """
        mask_u8 = np.where(sub_mask, 0, 255).astype(np.uint8)
        pil_orig = Image.fromarray(mask_u8, mode="L")

        pad_c = 14
        work = Image.new("L", (pil_orig.width + 2 * pad_c, pil_orig.height + 2 * pad_c), 255)
        work.paste(pil_orig, (pad_c, pad_c))
        closed = work.filter(ImageFilter.MinFilter(9)).filter(ImageFilter.MaxFilter(7))

        c_arr = np.asarray(closed)
        ys_i, xs_i = np.where(c_arr < 128)
        if ys_i.size == 0 or xs_i.size == 0:
            return
        tight = closed.crop((int(xs_i.min()), int(ys_i.min()), int(xs_i.max()) + 1, int(ys_i.max()) + 1))

        sil_bin = Image.fromarray(np.where(np.asarray(tight) < 200, 0, 255).astype(np.uint8), mode="L")
        sil_padded = Image.new("RGB", (tight.width + 2 * pad_out, tight.height + 2 * pad_out), (255, 255, 255))
        sil_padded.paste(sil_bin.convert("RGB"), (pad_out, pad_out))
        sil_padded.save(sil_path, format="PNG")

        if rect_path is not None:
            w_t, h_t = tight.width, tight.height
            if k_yx >= 1.0:
                base_w = float(w_t) * k_yx
                base_h = float(h_t)
            else:
                base_w = float(w_t)
                base_h = float(h_t) / max(0.25, k_yx)

            max_side = max(base_w, base_h, 1.0)
            zoom = 560.0 / max_side if max_side < 360.0 else (720.0 / max_side if max_side > 760.0 else 1.0)
            tw = max(48, int(round(base_w * zoom)))
            th = max(48, int(round(base_h * zoom)))

            rect_res = tight.resize((tw, th), Image.Resampling.BILINEAR)
            rect_bin = np.where(np.asarray(rect_res) < 205, 0, 255).astype(np.uint8)
            rect_solid = Image.fromarray(rect_bin, mode="L").filter(ImageFilter.MinFilter(3)).convert("RGB")
            rect_padded = Image.new("RGB", (tw + 2 * pad_out, th + 2 * pad_out), (255, 255, 255))
            rect_padded.paste(rect_solid, (pad_out, pad_out))
            rect_padded.save(rect_path, format="PNG")

    @staticmethod
    def _save_optimized_full_image(img_rgb: Image.Image, out_path: Path, max_side: int = 2048) -> str:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        w, h = img_rgb.size
        if max(w, h) > max_side:
            scale = max_side / float(max(w, h))
            resized = img_rgb.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)
            resized.save(out_path, format="PNG")
        else:
            img_rgb.save(out_path, format="PNG")
        return str(out_path)

    def analyze_pil_image(
        self,
        img_rgb: Image.Image,
        output_dir: Optional[Path] = None,
        page_num: int = 1,
        save_optimized_page: bool = True,
    ) -> Tuple[List[VistaVectorialPDF], str, Optional[str], List[str]]:
        """
        Analiza una imagen PIL RGB (imagen subida o página renderizada de PDF escaneado).
        Retorna: (vistas_detectadas, subtipo_entrada, ruta_pagina_optimizada, advertencias).
        """
        advertencias: List[str] = []
        arr = np.asarray(img_rgb, dtype=np.uint8)
        H, W = arr.shape[:2]

        optimized_path: Optional[str] = None
        if save_optimized_page and output_dir is not None:
            optimized_path = self._save_optimized_full_image(
                img_rgb,
                output_dir / f"page_{page_num}_optimized.png",
            )

        if H < 64 or W < 64:
            return [], "imagen_foto_o_render", optimized_path, advertencias

        fg_mask, fg_render, is_uniform_bg, has_chromatic = self._compute_foreground_masks(arr)
        if not is_uniform_bg:
            advertencias.append(
                "Imagen clasificada como fotografía, croquis sombreado o render 3D; se envía íntegra al diseñador visual."
            )
            return [], "imagen_foto_o_render", optimized_path, advertencias

        step = 2 if max(H, W) <= 2000 else 3
        comp_grid, comps = self._connected_components(fg_mask, step=step)
        if not comps:
            return [], "imagen_foto_o_render", optimized_path, advertencias

        # Excluir marco perimetral exterior si existe
        frame_comps = [c for c in comps if c["w"] > 0.58 * W and c["h"] > 0.58 * H]
        frame_ids = {c["id"] for c in frame_comps}
        frame_aspect = None
        if frame_comps:
            biggest_f = max(frame_comps, key=lambda c: c["cnt"])
            frame_aspect = biggest_f["w"] / max(1, biggest_f["h"])

        raw_cands = [
            c for c in comps
            if c["id"] not in frame_ids
            and c["w"] >= 0.04 * W
            and c["h"] >= 0.04 * H
            and c["cnt"] >= 70
            # Excluir cajetines rectangulares / tablas inferiores derechas cuando el marco del plano es tenue
            and not (c["y0"] >= 0.72 * H and c["x1"] >= 0.78 * W and c["w"] >= 0.25 * W and c["h"] <= 0.26 * H)
            # Excluir icono pequeño ISO/bloque notas en esquina inferior derecha
            and not (c["x0"] > 0.48 * W and c["y0"] > 0.70 * H and c["w"] < 0.14 * W and c["h"] < 0.10 * H)
        ]
        if not raw_cands:
            return [], "imagen_foto_o_render", optimized_path, advertencias

        raw_cands.sort(key=lambda c: -c["cnt"])
        groups: List[Dict[str, Any]] = []
        for c in raw_cands:
            area_c = max(1, c["w"] * c["h"])
            dens_c = (c["cnt"] * step * step) / area_c

            # Descartar bloques de notas técnicas dispersas en zona inferior derecha
            if c["y0"] >= 0.65 * H and c["x0"] >= 0.45 * W and dens_c < 0.04:
                continue

            absorbed = False
            skip_as_dim = False
            for g in groups:
                ix0, iy0 = max(c["x0"], g["x0"]), max(c["y0"], g["y0"])
                ix1, iy1 = min(c["x1"], g["x1"]), min(c["y1"], g["y1"])
                if ix1 > ix0 and iy1 > iy0:
                    inter_area = (ix1 - ix0) * (iy1 - iy0)
                    if (inter_area / area_c) >= 0.72:
                        g["comp_ids"].add(c["id"])
                        absorbed = True
                        break
                    if dens_c < 0.032 and c["cnt"] < 0.35 * g["cnt"] and min(c["w"], c["h"]) < 0.16 * min(W, H):
                        skip_as_dim = True
                        break
            if absorbed or skip_as_dim:
                continue

            if c["x0"] > 0.55 * W and c["y0"] > 0.72 * H and dens_c < 0.035:
                continue

            groups.append({
                "x0": c["x0"],
                "y0": c["y0"],
                "x1": c["x1"],
                "y1": c["y1"],
                "w": c["w"],
                "h": c["h"],
                "cnt": c["cnt"],
                "comp_ids": {c["id"]},
            })

        # Segmentar planos 2D con 2..10 grupos bien definidos; si hay >6, conservar las 6 vistas principales
        if len(groups) < 2 or len(groups) > 10:
            return [], "imagen_foto_o_render", optimized_path, advertencias
        if len(groups) > 6:
            groups = sorted(groups, key=lambda g: -g["cnt"])[:6]

        labels = ["desconocida"] * len(groups)
        diags = [self._diagonal_fraction(fg_mask[g["y0"]:g["y1"], g["x0"]:g["x1"]]) for g in groups]
        for idx, df in enumerate(diags):
            if df >= 0.30:
                labels[idx] = "isometrica"

        ortho_idxs = [i for i, lbl in enumerate(labels) if lbl == "desconocida"]
        best_pivot = best_vert = best_horiz = None
        best_score = -1.0

        for i in ortho_idxs:
            gi = groups[i]
            v_cands = [
                (j, self._iou_1d(gi["x0"], gi["x1"], groups[j]["x0"], groups[j]["x1"]))
                for j in ortho_idxs if j != i
            ]
            v_best = max(v_cands, key=lambda t: t[1], default=(None, 0.0))
            h_cands = [
                (k, self._iou_1d(gi["y0"], gi["y1"], groups[k]["y0"], groups[k]["y1"]))
                for k in ortho_idxs if k != i and k != v_best[0]
            ]
            h_best = max(h_cands, key=lambda t: t[1], default=(None, 0.0))
            if v_best[0] is not None and h_best[0] is not None and v_best[1] >= 0.72 and h_best[1] >= 0.72:
                sc = v_best[1] + h_best[1]
                if sc > best_score:
                    best_score = sc
                    best_pivot, best_vert, best_horiz = i, v_best[0], h_best[0]

        if best_pivot is not None and best_vert is not None and best_horiz is not None:
            labels[best_pivot] = "alzado"
            labels[best_vert] = "planta"
            labels[best_horiz] = "lateral"
        else:
            for a_pos, i in enumerate(ortho_idxs):
                for j in ortho_idxs[a_pos + 1:]:
                    if self._iou_1d(groups[i]["x0"], groups[i]["x1"], groups[j]["x0"], groups[j]["x1"]) >= 0.72:
                        if groups[i]["y0"] < groups[j]["y0"]:
                            labels[i], labels[j] = "planta", "alzado"
                        else:
                            labels[j], labels[i] = "planta", "alzado"
                        break
                if "alzado" in labels:
                    break
            if "alzado" in labels:
                ai = labels.index("alzado")
                for k in ortho_idxs:
                    if labels[k] == "desconocida" and self._iou_1d(groups[ai]["y0"], groups[ai]["y1"], groups[k]["y0"], groups[k]["y1"]) >= 0.72:
                        labels[k] = "lateral"

        if "alzado" in labels or "planta" in labels:
            rem = [i for i, lbl in enumerate(labels) if lbl == "desconocida"]
            if rem:
                biggest_rem = max(rem, key=lambda idx: groups[idx]["w"] * groups[idx]["h"])
                labels[biggest_rem] = "desarrollo_plano"

        # Estimar estiramiento anisotrópico puramente geométrico (solo por correspondencia ortogonal)
        k_yx = 1.0
        aspect_src = "isotropica"
        sheet_ratio = W / max(1, H)
        is_standard_iso_sheet = (1.35 <= sheet_ratio <= 1.48) or (
            1.35 <= (1.0 / sheet_ratio) <= 1.48 and not (frame_aspect is not None and frame_aspect < 1.05)
        )
        by_lbl = {labels[i]: groups[i] for i in range(len(groups)) if labels[i] != "desconocida"}
        if "planta" in by_lbl and "alzado" in by_lbl and "lateral" in by_lbl:
            gp, ga, gl = by_lbl["planta"], by_lbl["alzado"], by_lbl["lateral"]
            h_ratio = ga["h"] / max(1, gl["h"])
            w_ratio = gp["w"] / max(1, ga["w"])
            if 0.80 <= h_ratio <= 1.25 and 0.80 <= w_ratio <= 1.25 and gl["w"] > 10:
                k_ortho = gp["h"] / float(gl["w"])
                if 0.35 <= k_ortho <= 3.0 and abs(k_ortho - 1.0) > 0.14:
                    k_yx = round(k_ortho, 4)
                    aspect_src = "correspondencia_ortogonal_planta_lateral"
        if aspect_src == "isotropica" and not is_standard_iso_sheet and frame_aspect is not None and W < H and frame_aspect < 1.05:
            k_frame = 1.4142 / max(0.35, frame_aspect)
            if 1.15 <= k_frame <= 3.0:
                k_yx = round(k_frame, 4)
                aspect_src = "marco_iso_apaisado"

        is_stretched = abs(k_yx - 1.0) > 0.12
        if is_stretched:
            advertencias.append(
                f"Deformación anisotrópica detectada ({aspect_src}): factor sy/sx={k_yx:.3f}. "
                f"Las siluetas de vista fueron rectificadas geométricamente."
            )

        bh, bw = comp_grid.shape
        vistas_dir = (output_dir / "vistas") if output_dir else None
        if vistas_dir:
            vistas_dir.mkdir(parents=True, exist_ok=True)

        vistas_out: List[VistaVectorialPDF] = []
        used_names: Dict[str, int] = defaultdict(int)
        page_prefix = f"p{page_num}_" if page_num > 1 else ""

        for idx, g in enumerate(groups):
            tipo = labels[idx]
            used_names[tipo] += 1
            vid_base = f"vista_{tipo}" if used_names[tipo] == 1 else f"vista_{tipo}_{used_names[tipo]}"
            vid = f"{page_prefix}{vid_base}"

            x0, y0, x1, y1 = g["x0"], g["y0"], g["x1"], g["y1"]
            other_ids = [
                og_id
                for o_idx, og in enumerate(groups)
                if o_idx != idx
                for og_id in og["comp_ids"]
            ] + list(frame_ids)
            bx0, by0 = max(0, x0 // step), max(0, y0 // step)
            bx1, by1 = min(bw, (x1 + step - 1) // step), min(bh, (y1 + step - 1) // step)
            grid_slice = comp_grid[by0:by1, bx0:bx1]
            foreign_mask_grid = np.isin(grid_slice, other_ids) if other_ids else np.zeros_like(grid_slice, dtype=bool)
            up_foreign = np.repeat(np.repeat(foreign_mask_grid, step, axis=0), step, axis=1)
            local_render = fg_render[y0:y1, x0:x1]
            uh = min(local_render.shape[0], up_foreign.shape[0])
            uw = min(local_render.shape[1], up_foreign.shape[1])
            clean_sub = local_render[:uh, :uw] & (~up_foreign[:uh, :uw])
            if int(clean_sub.sum()) < 40:
                clean_sub = fg_mask[y0:y1, x0:x1]

            crop_full_path_str: Optional[str] = None
            crop_sil_path_str: Optional[str] = None
            crop_rect_path_str: Optional[str] = None

            if vistas_dir is not None:
                pad_x = max(32, int(0.26 * max(g["w"], 80)))
                pad_y = max(32, int(0.24 * max(g["h"], 80)))
                cx0, cy0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
                cx1, cy1 = min(W, x1 + pad_x), min(H, y1 + pad_y)
                full_crop_p = vistas_dir / f"{vid}.png"
                if cx1 > cx0 + 10 and cy1 > cy0 + 10:
                    img_rgb.crop((cx0, cy0, cx1, cy1)).save(full_crop_p, format="PNG")
                    crop_full_path_str = str(full_crop_p)

                sil_p = vistas_dir / f"{vid}_silueta.png"
                rect_p = (vistas_dir / f"{vid}_silueta_rect.png") if is_stretched else None
                self._render_clean_and_rectified(clean_sub, k_yx=k_yx, sil_path=sil_p, rect_path=rect_p)
                if sil_p.exists():
                    crop_sil_path_str = str(sil_p)
                if rect_p is not None and rect_p.exists():
                    crop_rect_path_str = str(rect_p)

            rect_aspect = round((g["w"] * k_yx) / max(1, g["h"]), 3)
            resumen_g = f"Vista {tipo} (pág. {page_num}, raster {g['w']}×{g['h']} px, relación ancho/alto={rect_aspect:.2f}:1)"

            vistas_out.append(VistaVectorialPDF(
                id=vid,
                tipo_sugerido=tipo,
                pagina=page_num,
                bbox_mm=[],
                bbox_normalizado=[
                    round(y0 / H, 4),
                    round(x0 / W, 4),
                    round(y1 / H, 4),
                    round(x1 / W, 4),
                ],
                ancho_mm=0.0,
                alto_mm=0.0,
                total_trazos_solidos=int(g["cnt"]),
                total_trazos_ocultos=0,
                tiene_lineas_inclinadas=(diags[idx] >= 0.18),
                ruta_crop_completo=crop_full_path_str,
                ruta_crop_silueta=crop_sil_path_str,
                ruta_crop_silueta_rectificada=crop_rect_path_str,
                es_raster_sin_escala=True,
                bbox_px=[x0, y0, x1, y1],
                ancho_px=g["w"],
                alto_px=g["h"],
                factor_rectificacion_yx=k_yx,
                apto_compare_picture=has_chromatic,
                ratios_invariantes={"rectified_aspect_w_over_h": rect_aspect},
                resumen_geometrico=resumen_g,
            ))

        return vistas_out, "imagen_plano_2d", optimized_path, advertencias

    def extract(self, output_dir: Optional[Path] = None) -> EvidenciaResult:
        with Image.open(self.file_path) as raw_img:
            format_name = raw_img.format or self.file_path.suffix.upper().lstrip(".") or "PNG"
            img = ImageOps.exif_transpose(raw_img).convert("RGB")
            width, height = img.size

        vistas_out, subtipo_entrada, optimized_path, adv_seg = self.analyze_pil_image(
            img,
            output_dir=output_dir,
            page_num=1,
            save_optimized_page=True,
        )

        textos: List[TextoEvidencia] = []
        lineas: List[LineaEvidencia] = []
        paginas_rend = [optimized_path] if optimized_path else []

        resumen = ResumenCuantitativo(
            total_lineas=0,
            total_arcos=0,
            total_circulos=0,
            total_polilineas=0,
            total_textos=0,
            bounding_box_min=Punto3D(x=0.0, y=0.0, z=0.0),
            bounding_box_max=Punto3D(x=float(width), y=float(height), z=0.0),
            dimensiones_caja=Punto3D(x=float(width), y=float(height), z=0.0),
            agujeros_estimados_conteo=0,
            espesores_detectados_aristas=[],
        )

        advertencias = [
            f"Imagen {format_name} de {width}x{height} px clasificada como '{subtipo_entrada}' "
            f"({len(vistas_out)} vistas segmentadas)."
        ] + adv_seg

        return EvidenciaResult(
            job_id=self.job_id,
            archivo_origen=self.file_path.name,
            tipo_archivo="raster_ocr",
            subtipo_entrada=subtipo_entrada,
            total_paginas=1,
            paginas_renderizadas=paginas_rend,
            unidades="px",
            capas_encontradas=["IMAGE_RASTER", subtipo_entrada.upper()],
            lineas=lineas,
            arcos=[],
            polilineas=[],
            textos=textos,
            deteccion_isometrica=DeteccionIsometrica(
                es_isometrica=any(v.tipo_sugerido == "isometrica" for v in vistas_out),
                confianza=0.80 if any(v.tipo_sugerido == "isometrica" for v in vistas_out) else 0.0,
            ),
            reconstruccion_topologica=ReconstruccionTopologica3D(detectada=False),
            vistas_pdf=vistas_out,
            resumen=resumen,
            advertencias_extraccion=advertencias,
        )
