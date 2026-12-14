from __future__ import annotations

from io import BytesIO
from pathlib import Path
import fitz
import pytest
from PIL import Image, ImageDraw
from fastapi.testclient import TestClient

from src.agents.critico_agent import CriticoAgent
from src.agents.modelador_agent import ModeladorAgent
from src.agents.orquestador_agent import OrquestadorAgent
from src.config import settings
from src.extractors import OCRExtractor, PDFExtractor
from src.models.cad_ir import CadProgram, CadStep, EdgeSelector, ExpectedVerification
from src.models.model_spec import (
    EspecificacionMaterial,
    EstrategiaConstruccion,
    ModelSpec,
    OrigenDato,
    ParametroNombrado,
)


def _write_spec(job_dir: Path, spec: ModelSpec) -> Path:
    job_dir.mkdir(parents=True, exist_ok=True)
    sp = job_dir / "model_spec.json"
    sp.write_text(spec.model_dump_json(indent=2), encoding="utf-8")
    return sp


def test_multibend_sheet_metal_tray_with_edge_selector_then_unfold(tmp_path: Path):
    """1. Bandeja compleja de 6 pliegues con EdgeSelector + then + sheet_unfold_cut_refold + flat_pattern."""
    job_dir = tmp_path / "tray_6bends"
    spec = ModelSpec(
        job_id="tray_6bends",
        nombre_pieza="Bandeja 6 pliegues universal",
        unidades="mm",
        estrategia=EstrategiaConstruccion(
            que_estoy_viendo="Bandeja de chapa con 4 pestañas, 2 retornos encadenados y taladro central.",
            familia_pieza="chapa_metalica",
            subtipo_pieza="bandeja_multiplegado",
            enfoque_modelado="ir_composicional_universal",
        ),
        material=EspecificacionMaterial(tipo="chapa_metalica", nombre="Acero CR", espesor="T"),
        parametros={
            "L": ParametroNombrado(nombre="L", valor=120.0, unidad="mm", origen=OrigenDato.VISION, confianza=0.95),
            "W": ParametroNombrado(nombre="W", valor=100.0, unidad="mm", origen=OrigenDato.VISION, confianza=0.95),
            "H": ParametroNombrado(nombre="H", valor=30.0, unidad="mm", origen=OrigenDato.VISION, confianza=0.95),
            "H2": ParametroNombrado(nombre="H2", valor=18.0, unidad="mm", origen=OrigenDato.VISION, confianza=0.95),
            "T": ParametroNombrado(nombre="T", valor=2.0, unidad="mm", origen=OrigenDato.VISION, confianza=0.95),
        },
        cad_program=CadProgram(steps=[
            CadStep(id="s1", op="sheet_rules", params={"thickness": "T", "k_factor": 0.44, "bend_radius": 1.5}),
            CadStep(id="s2", op="sheet_base", params={"plane": "XY", "rect": {"p0": ["-L/2", "-W/2"], "p1": ["L/2", "W/2"]}}),
            CadStep(
                id="s3",
                op="sheet_edge_flange",
                params={
                    "edge_selector": [
                        EdgeSelector(axis="Y", at_x="min", at_z="max").model_dump(),
                        EdgeSelector(axis="Y", at_x="max", at_z="max").model_dump(),
                    ],
                    "height": "H",
                    "angle": 90.0,
                    "position": "outside",
                    "then": [{"angle": 90.0, "height": "H2"}],
                },
            ),
            CadStep(
                id="s4",
                op="sheet_edge_flange",
                params={
                    "edge_selector": [
                        EdgeSelector(axis="X", at_y="min", min_length=80.0).model_dump(),
                        EdgeSelector(axis="X", at_y="max", min_length=80.0).model_dump(),
                    ],
                    "height": "H",
                    "angle": 90.0,
                    "position": "inside",
                },
            ),
            CadStep(
                id="s5",
                op="sheet_unfold_cut_refold",
                params={"cut_plane": "XY", "circles": [{"center": [0.0, 0.0], "diameter": 12.0}]},
            ),
            CadStep(id="s6", op="sheet_flat_pattern", params={}),
        ]),
        verificacion_esperada=ExpectedVerification(
            bbox_mm=[127.0, 100.0, 61.5],
            is_sheet_metal=True,
            expected_holes_count=1,
        ),
        origen_interpretacion="ia_multimodal",
    )
    _write_spec(job_dir, spec)

    comp = ModeladorAgent(work_base=str(tmp_path)).run("tray_6bends")
    assert comp.success, f"Falló bandeja 6 pliegues: {comp.errores}"
    body = comp.medidas["bodies"][0]
    assert body["sheet_metal"] is True
    assert body["closed"] is True
    assert body["face_types"].get("cylinder", 0) >= 1
    bends_raw = comp.flat_pattern_info.get("bends") or comp.flat_pattern_info.get("bend_lines") or []
    bends_n = len(bends_raw) if isinstance(bends_raw, list) else int(bends_raw)
    assert bends_n == 6


def test_sheet_contour_outer_auto_compensation(tmp_path: Path):
    """2. Escuadra L por sheet_contour con dimension_reference='outer' auto-compensada a cotas exactas."""
    job_dir = tmp_path / "contour_outer_l"
    spec = ModelSpec(
        job_id="contour_outer_l",
        nombre_pieza="Escuadra L exterior exacta",
        unidades="mm",
        estrategia=EstrategiaConstruccion(
            que_estoy_viendo="Escuadra en L con dimensiones exteriores exactas",
            familia_pieza="chapa_metalica",
            subtipo_pieza="escuadra_l",
            enfoque_modelado="ir_composicional_universal",
        ),
        material=EspecificacionMaterial(tipo="chapa_metalica", nombre="Acero", espesor="T"),
        parametros={
            "L": ParametroNombrado(nombre="L", valor=100.0, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95),
            "W": ParametroNombrado(nombre="W", valor=60.0, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95),
            "H": ParametroNombrado(nombre="H", valor=50.0, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95),
            "T": ParametroNombrado(nombre="T", valor=4.0, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95),
        },
        cad_program=CadProgram(steps=[
            CadStep(id="s1", op="sheet_rules", params={"thickness": "T", "k_factor": 0.44, "bend_radius": 2.0}),
            CadStep(
                id="s2",
                op="sheet_contour",
                params={
                    "plane": "YZ",
                    "points": [[0.0, "H"], [0.0, 0.0], ["W", 0.0]],
                    "distance": "L",
                    "dimension_reference": "outer",
                    "flip": False,
                },
            ),
            CadStep(id="s3", op="sheet_flat_pattern", params={}),
        ]),
        verificacion_esperada=ExpectedVerification(bbox_mm=[100.0, 60.0, 50.0], is_sheet_metal=True),
        origen_interpretacion="ia_multimodal",
    )
    _write_spec(job_dir, spec)

    comp = ModeladorAgent(work_base=str(tmp_path)).run("contour_outer_l")
    assert comp.success, f"Error en sheet_contour: {comp.errores}"
    body = comp.medidas["bodies"][0]
    assert body["sheet_metal"] is True
    bb = comp.medidas["bounding_box"]
    assert sorted([bb["width"], bb["length"], bb["height"]]) == pytest.approx([50.0, 60.0, 100.0], abs=0.25)


def test_sheet_fold_opposing_up_down_bends(tmp_path: Path):
    """3. Pliegues opuestos UP/DOWN sobre chapa plana mediante sheet_fold."""
    job_dir = tmp_path / "fold_up_down"
    spec = ModelSpec(
        job_id="fold_up_down",
        nombre_pieza="Pletina con pliegues opuestos",
        unidades="mm",
        estrategia=EstrategiaConstruccion(
            que_estoy_viendo="Chapa con doblez ascendente en un extremo y descendente en el opuesto",
            familia_pieza="chapa_metalica",
            subtipo_pieza="pletina_z",
            enfoque_modelado="ir_composicional_universal",
        ),
        material=EspecificacionMaterial(tipo="chapa_metalica", nombre="Acero", espesor="T"),
        parametros={
            "T": ParametroNombrado(nombre="T", valor=2.0, unidad="mm", origen=OrigenDato.VISION, confianza=0.95),
        },
        cad_program=CadProgram(steps=[
            CadStep(id="s1", op="sheet_rules", params={"thickness": "T", "k_factor": 0.44, "bend_radius": 1.5}),
            CadStep(id="s2", op="sheet_base", params={"plane": "XY", "rect": {"p0": [-80.0, -30.0], "p1": [80.0, 30.0]}}),
            CadStep(id="s3", op="sheet_fold", params={"points": [[-40.0, -30.0], [-40.0, 30.0]], "angle": 90.0, "flip": False, "fixed": [0.0, 0.0]}),
            CadStep(id="s4", op="sheet_fold", params={"points": [[40.0, -30.0], [40.0, 30.0]], "angle": 90.0, "flip": True, "fixed": [0.0, 0.0]}),
        ]),
        origen_interpretacion="ia_multimodal",
    )
    _write_spec(job_dir, spec)

    comp = ModeladorAgent(work_base=str(tmp_path)).run("fold_up_down")
    assert comp.success, f"Error en sheet_fold UP/DOWN: {comp.errores}"
    body = comp.medidas["bodies"][0]
    assert body["sheet_metal"] is True
    assert body["closed"] is True
    assert comp.medidas["bounding_box"]["height"] > 10.0


def test_vector_pdf_scale_1_to_2_bezier_and_svg_extrude(tmp_path: Path):
    """4. PDF vectorial escala 1:2 con círculos Bézier -> detección escala + SVG limpio -> insert_pdf_svg."""
    mm_to_pt = 72.0 / 25.4
    pdf_path = tmp_path / "placa_escala_1_2.pdf"
    doc = fitz.open()
    page = doc.new_page(width=595, height=420)
    # Rectángulo dibujado a escala 1:2 (60x40 mm en papel -> 120x80 mm reales)
    x0, y0 = 80.0 * mm_to_pt, 40.0 * mm_to_pt
    x1, y1 = 140.0 * mm_to_pt, 80.0 * mm_to_pt
    shape = page.new_shape()
    shape.draw_rect(fitz.Rect(x0, y0, x1, y1))
    shape.draw_circle(fitz.Point(95.0 * mm_to_pt, 60.0 * mm_to_pt), 5.0 * mm_to_pt)
    shape.draw_circle(fitz.Point(125.0 * mm_to_pt, 60.0 * mm_to_pt), 5.0 * mm_to_pt)
    shape.finish(color=(0, 0, 0), width=1.2)
    shape.commit()
    page.insert_text(fitz.Point(20.0 * mm_to_pt, 120.0 * mm_to_pt), "ESCALA 1:2", fontsize=12)
    doc.save(str(pdf_path))
    doc.close()

    job_dir = tmp_path / "job_svg"
    job_dir.mkdir(parents=True, exist_ok=True)
    ev, _ = PDFExtractor(pdf_path, job_id="job_svg").extract(output_dir=job_dir)
    (job_dir / "evidencia.json").write_text(ev.model_dump_json(indent=2), encoding="utf-8")

    assert ev.subtipo_entrada == "pdf_vectorial"
    assert ev.escala_detectada == "1:2"
    assert ev.factor_escala_dibujo == pytest.approx(2.0, abs=0.05)
    assert ev.resumen.total_arcos >= 2
    svg_views = [v for v in ev.vistas_pdf if v.ruta_svg_limpio and Path(v.ruta_svg_limpio).exists()]
    assert len(svg_views) >= 1

    spec = ModelSpec(
        job_id="job_svg",
        nombre_pieza="Placa perforada por SVG 1:2",
        unidades="mm",
        estrategia=EstrategiaConstruccion(
            que_estoy_viendo="Placa rectangular con dos taladros pasantes en escala 1:2",
            familia_pieza="chapa_metalica",
            subtipo_pieza="placa_perforada_svg",
            enfoque_modelado="ir_composicional_universal",
        ),
        material=EspecificacionMaterial(tipo="chapa_metalica", nombre="Acero", espesor=4.0),
        parametros={
            "L": ParametroNombrado(nombre="L", valor=120.0, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95),
            "T": ParametroNombrado(nombre="T", valor=4.0, unidad="mm", origen=OrigenDato.SUPUESTO, confianza=0.8),
        },
        cad_program=CadProgram(steps=[
            CadStep(
                id="s1",
                op="insert_pdf_svg",
                params={
                    "view_id": svg_views[0].id,
                    "plane": "XY",
                    "target_width_mm": "L",
                    "distance": "T",
                    "as_sheet_metal": True,
                },
            ),
        ]),
        verificacion_esperada=ExpectedVerification(bbox_mm=[120.0, 80.0, 4.0], is_sheet_metal=True, expected_holes_count=2),
        origen_interpretacion="ia_multimodal",
    )
    _write_spec(job_dir, spec)

    comp = ModeladorAgent(work_base=str(tmp_path)).run("job_svg")
    assert comp.success, f"Error compilando SVG escala 1:2: {comp.errores}"
    body = comp.medidas["bodies"][0]
    assert body["sheet_metal"] is True
    assert body["face_types"].get("cylinder", 0) >= 2
    assert max(comp.medidas["bounding_box"]["width"], comp.medidas["bounding_box"]["length"]) == pytest.approx(120.0, abs=1.5)


def test_scanned_pdf_routing(tmp_path: Path):
    """5. PDF escaneado (solo imagen embebida) -> clasifica 'pdf_escaneado' y segmenta vistas raster."""
    img = Image.new("RGB", (600, 400), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([70, 80, 260, 220], outline=(15, 15, 15), width=4)
    draw.rectangle([330, 80, 520, 260], outline=(15, 15, 15), width=4)
    buf = BytesIO()
    img.save(buf, format="PNG")

    pdf_path = tmp_path / "escaneado.pdf"
    doc = fitz.open()
    page = doc.new_page(width=600, height=400)
    page.insert_image(fitz.Rect(0, 0, 600, 400), stream=buf.getvalue())
    doc.save(str(pdf_path))
    doc.close()

    ev, rendered = PDFExtractor(pdf_path, job_id="scan_test").extract(output_dir=tmp_path)
    assert ev.subtipo_entrada == "pdf_escaneado"
    assert len(ev.paginas_renderizadas) == 1
    assert Path(ev.paginas_renderizadas[0]).exists()
    assert rendered is not None and rendered.exists()
    assert len(ev.vistas_pdf) >= 2


def test_ocr_extractor_plan_vs_photo_classification(tmp_path: Path):
    """6. OCRExtractor distingue plano CAD 2D neutro vs fotografía/render 3D coloreado."""
    # Imagen A: plano técnico 2D blanco/negro sin heurísticas específicas
    plan_img = Image.new("RGB", (640, 420), (255, 255, 255))
    d_plan = ImageDraw.Draw(plan_img)
    d_plan.rectangle([60, 60, 280, 200], outline=(0, 0, 0), width=3)
    d_plan.line([60, 130, 280, 130], fill=(0, 0, 0), width=2)
    d_plan.rectangle([360, 60, 560, 320], outline=(0, 0, 0), width=3)
    plan_path = tmp_path / "plano_2d.png"
    plan_img.save(plan_path)

    ev_plan = OCRExtractor(plan_path, job_id="cls_plan").extract(output_dir=tmp_path / "out_plan")
    assert ev_plan.subtipo_entrada == "imagen_plano_2d"
    assert ev_plan.reconstruccion_topologica.detectada is False
    assert len(ev_plan.vistas_pdf) >= 2

    # Imagen B: foto/render sintético con gradiente saturado continuo (sin papel técnico B/N)
    photo_img = Image.new("RGB", (320, 240))
    px = photo_img.load()
    for y in range(240):
        for x in range(320):
            px[x, y] = (int(40 + 180 * x / 320), int(70 + 140 * y / 240), int(190 - 110 * x / 320))
    d_ph = ImageDraw.Draw(photo_img)
    d_ph.ellipse([90, 60, 230, 180], fill=(210, 120, 45), outline=(90, 45, 20), width=3)
    photo_path = tmp_path / "foto_pieza.png"
    photo_img.save(photo_path)

    ev_photo = OCRExtractor(photo_path, job_id="cls_photo").extract(output_dir=tmp_path / "out_photo")
    assert ev_photo.subtipo_entrada == "imagen_foto_o_render"


def test_parametric_ui_edit_recompiles_3d_bbox(tmp_path: Path):
    """7. Editar un parámetro desde la API web (/approve) recompila el 3D con la nueva cota real."""
    import src.web.app as web_app

    job_dir = tmp_path / "ui_edit_job"
    spec = ModelSpec(
        job_id="ui_edit_job",
        nombre_pieza="Canal L editable",
        unidades="mm",
        estrategia=EstrategiaConstruccion(
            que_estoy_viendo="Chapa en L editable por UI",
            familia_pieza="chapa_metalica",
            subtipo_pieza="canal_l",
            enfoque_modelado="ir_composicional_universal",
        ),
        material=EspecificacionMaterial(tipo="chapa_metalica", nombre="Acero", espesor="T"),
        parametros={
            "L": ParametroNombrado(nombre="L", valor=100.0, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95),
            "W": ParametroNombrado(nombre="W", valor=60.0, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95),
            "H": ParametroNombrado(nombre="H", valor=25.0, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95),
            "T": ParametroNombrado(nombre="T", valor=2.0, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95),
        },
        cad_program=CadProgram(steps=[
            CadStep(id="s1", op="sheet_rules", params={"thickness": "T", "k_factor": 0.44, "bend_radius": 1.5}),
            CadStep(id="s2", op="sheet_base", params={"plane": "XY", "rect": {"p0": ["-L/2", "-W/2"], "p1": ["L/2", "W/2"]}}),
            CadStep(
                id="s3",
                op="sheet_edge_flange",
                params={
                    "edge_selector": EdgeSelector(axis="X", at_y="min", at_z="max").model_dump(),
                    "height": "H",
                    "angle": 90.0,
                    "position": "inside",
                },
            ),
        ]),
        verificacion_esperada=ExpectedVerification(bbox_mm=[100.0, 60.0, 25.0], is_sheet_metal=True),
        origen_interpretacion="ia_multimodal",
    )
    _write_spec(job_dir, spec)

    orig_work = web_app.WORK_DIR
    try:
        web_app.WORK_DIR = tmp_path
        client = TestClient(web_app.app)
        resp = client.post("/api/jobs/ui_edit_job/approve", json={"L": {"valor": 160.0}})
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["estado"] == "aprobado", payload
        bb = payload["medidas"]["bounding_box"]
        assert max(bb["width"], bb["length"]) == pytest.approx(160.0, abs=0.5)
    finally:
        web_app.WORK_DIR = orig_work


def test_critico_universal_metrology_and_compare_picture_overlay(tmp_path: Path, monkeypatch):
    """8. Crítico genera overlays reales con SolidCraft 0.46.2 y detecta desviaciones universales."""
    monkeypatch.setattr(settings, "active_model_choice", "deterministic:local")

    # Crear plano PDF vectorial limpio de bloque 80x50x30 (3 vistas ortogonales sin acotaciones pegadas)
    mm_to_pt = 72.0 / 25.4
    pdf_path = tmp_path / "bloque_ortogonal.pdf"
    doc = fitz.open()
    page = doc.new_page(width=595, height=420)
    sh = page.new_shape()
    # Planta (top): 80 x 50
    sh.draw_rect(fitz.Rect(20 * mm_to_pt, 20 * mm_to_pt, 100 * mm_to_pt, 70 * mm_to_pt))
    # Alzado (front): 80 x 30
    sh.draw_rect(fitz.Rect(20 * mm_to_pt, 90 * mm_to_pt, 100 * mm_to_pt, 120 * mm_to_pt))
    # Lateral (right): 50 x 30
    sh.draw_rect(fitz.Rect(120 * mm_to_pt, 90 * mm_to_pt, 170 * mm_to_pt, 120 * mm_to_pt))
    sh.finish(color=(0, 0, 0), width=1.4)
    sh.commit()
    doc.save(str(pdf_path))
    doc.close()

    job_dir = tmp_path / "crit_overlay_job"
    job_dir.mkdir(parents=True, exist_ok=True)
    ev, _ = PDFExtractor(pdf_path, job_id="crit_overlay_job").extract(output_dir=job_dir)
    (job_dir / "evidencia.json").write_text(ev.model_dump_json(indent=2), encoding="utf-8")

    spec = ModelSpec(
        job_id="crit_overlay_job",
        nombre_pieza="Bloque ortogonal 80x50x30",
        unidades="mm",
        estrategia=EstrategiaConstruccion(
            que_estoy_viendo="Bloque prismático macizo de 80x50x30 mm",
            familia_pieza="solido_mecanizado",
            subtipo_pieza="bloque_mecanizado",
            enfoque_modelado="ir_composicional_universal",
        ),
        material=EspecificacionMaterial(tipo="solido_mecanizado", nombre="Aluminio", espesor=30.0),
        parametros={},
        cad_program=CadProgram(steps=[
            CadStep(
                id="s1",
                op="extrude",
                params={"plane": "XY", "rectangles": [{"p0": [-40.0, -25.0], "p1": [40.0, 25.0]}], "distance": 30.0},
            ),
        ]),
        verificacion_esperada=ExpectedVerification(bbox_mm=[80.0, 50.0, 30.0], is_sheet_metal=False, expected_holes_count=0),
        origen_interpretacion="ia_multimodal",
    )
    _write_spec(job_dir, spec)

    comp = ModeladorAgent(work_base=str(tmp_path), engine="solidcraft").run("crit_overlay_job")
    assert comp.success, f"Error compilando bloque: {comp.errores}"

    critico = CriticoAgent(work_base=str(tmp_path))
    inf_ok = critico.run("crit_overlay_job", iteration=1)
    assert inf_ok["aprobado"] is True, f"Discrepancias inesperadas: {inf_ok['discrepancias']}"
    cmps = inf_ok.get("comparaciones_vistas", [])
    assert len(cmps) >= 2
    for cv in cmps:
        assert cv["ruta_overlay"] and Path(cv["ruta_overlay"]).exists()
        assert cv["similitud_estimada"] >= 0.85

    # Verificar detección de errores metrológicos: bbox errado + agujeros esperados + sheet_metal=True
    spec.verificacion_esperada = ExpectedVerification(bbox_mm=[200.0, 50.0, 30.0], is_sheet_metal=True, expected_holes_count=2)
    _write_spec(job_dir, spec)
    inf_fail = critico.run("crit_overlay_job", iteration=2)
    assert inf_fail["aprobado"] is False
    disc_types = {d["tipo"] for d in inf_fail["discrepancias"]}
    assert "dimension" in disc_types
    assert "topologia_incompleta" in disc_types
    assert "contexto_tecnologico" in disc_types


def test_zero_hardcoded_fallback_on_novel_png_and_pdf(tmp_path: Path, monkeypatch):
    """9. Sin IA conectada, un PNG/PDF inédito nunca cae a plantillas previas ni genera un 3D falso."""
    import src.web.app as web_app
    from src.ai.quota_tracker import quota_tracker

    monkeypatch.setattr(settings, "active_model_choice", "deterministic:local")
    monkeypatch.setattr(quota_tracker, "sync_active_model", lambda **kw: None)

    png_path = tmp_path / "pieza_inedita.png"
    im = Image.new("RGB", (400, 300), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    dr.polygon([(50, 220), (50, 60), (260, 60), (340, 140), (260, 220)], outline=(0, 0, 0), width=4)
    im.save(png_path)

    pdf_path = tmp_path / "pieza_inedita.pdf"
    doc = fitz.open()
    page = doc.new_page(width=400, height=300)
    sh = page.new_shape()
    sh.draw_polyline([(60, 60), (260, 60), (320, 180), (60, 180), (60, 60)])
    sh.finish(color=(0, 0, 0), width=1.5)
    sh.commit()
    page.insert_text(fitz.Point(80, 240), "SOPORTE INEDITO 99x44", fontsize=11)
    doc.save(str(pdf_path))
    doc.close()

    orq = OrquestadorAgent(work_base_dir=tmp_path)
    modelador = ModeladorAgent(work_base=str(tmp_path))

    for jid, fp in [("inedito_png", png_path), ("inedito_pdf", pdf_path)]:
        res = orq.process_file(fp, job_id=jid)
        assert res.model_spec.origen_interpretacion == "error_sin_ia"
        assert bool(res.model_spec.error_interpretacion)
        assert res.model_spec.parametros == {}
        assert res.model_spec.cad_program is None
        comp = modelador.run(jid)
        assert comp.success is False
        assert comp.errores

    # Verificar estado honesto en /api/process
    orig_work = web_app.WORK_DIR
    try:
        web_app.WORK_DIR = tmp_path
        client = TestClient(web_app.app)
        with png_path.open("rb") as f:
            r = client.post("/api/process", files={"file": ("pieza_inedita.png", f, "image/png")})
        assert r.status_code == 200
        body = r.json()
        assert body["estado"] == "sin_ia_disponible"
        assert body["origen_interpretacion"] == "error_sin_ia"
        assert body["parametros"] == {}
    finally:
        web_app.WORK_DIR = orig_work


def test_critico_skips_vlm_audit_by_default_and_limits_repairs(tmp_path: Path, monkeypatch):
    """10. CriticoAgent no gasta IA en auditoría VLM automática y /approve limita reparaciones a 1."""
    import src.web.app as web_app
    from src.agents.visual_cad_designer import VisualAuditResult, VisualCadDesignerAgent

    monkeypatch.setattr(settings, "active_model_choice", "gemini:gemini-3.5-flash-lite")
    monkeypatch.setattr(settings, "hybrid_local_enabled", False)

    job_dir = tmp_path / "quota_save_job"
    inputs_dir = job_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (200, 200), (255, 255, 255)).save(inputs_dir / "ref.png")

    spec = ModelSpec(
        job_id="quota_save_job",
        nombre_pieza="Bloque ahorro cuota",
        unidades="mm",
        estrategia=EstrategiaConstruccion(
            que_estoy_viendo="Bloque 50x40x20",
            familia_pieza="solido_mecanizado",
            subtipo_pieza="bloque",
            enfoque_modelado="ir_composicional_universal",
        ),
        material=EspecificacionMaterial(tipo="solido_mecanizado", nombre="Acero", espesor=20.0),
        parametros={},
        cad_program=CadProgram(steps=[
            CadStep(id="s1", op="extrude", params={"plane": "XY", "rectangles": [{"p0": [-25.0, -20.0], "p1": [25.0, 20.0]}], "distance": 20.0}),
        ]),
        verificacion_esperada=ExpectedVerification(bbox_mm=[50.0, 40.0, 20.0], is_sheet_metal=False),
        origen_interpretacion="ia_multimodal",
    )
    _write_spec(job_dir, spec)

    audit_calls = []
    repair_calls = []
    monkeypatch.setattr(
        VisualCadDesignerAgent,
        "visual_audit",
        lambda self, **kw: audit_calls.append(1) or VisualAuditResult(aprobado=True, confianza=0.95),
    )
    monkeypatch.setattr(
        VisualCadDesignerAgent,
        "repair_program",
        lambda self, **kw: repair_calls.append(1) or spec,
    )
    # Simular que existiera un collage 2x2 previo para asegurar que igual no dispara visual_audit automático
    cad_dir = job_dir / "cad"
    cad_dir.mkdir(parents=True, exist_ok=True)
    for vk in ("isometric", "front", "top", "right"):
        Image.new("RGB", (100, 100), (255, 255, 255)).save(cad_dir / f"render_{vk}.png")

    orig_work = web_app.WORK_DIR
    try:
        web_app.WORK_DIR = tmp_path
        client = TestClient(web_app.app)

        # Aprobar un diseño válido: 0 llamadas VLM en Critico y 0 reparaciones
        r_ok = client.post("/api/jobs/quota_save_job/approve")
        assert r_ok.status_code == 200
        assert r_ok.json()["estado"] == "aprobado"
        assert len(audit_calls) == 0
        assert len(repair_calls) == 0

        # Auditoría visual bajo demanda sí invoca visual_audit exactamente 1 vez
        r_aud = client.post("/api/jobs/quota_save_job/audit-visual")
        assert r_aud.status_code == 200
        assert r_aud.json()["auditoria_visual_vlm"]["aprobado"] is True
        assert len(audit_calls) == 1

        # Si hay discrepancia persistente, /approve repara como máximo 1 vez (sin bucle infinito)
        spec.verificacion_esperada = ExpectedVerification(bbox_mm=[999.0, 40.0, 20.0], is_sheet_metal=False)
        _write_spec(job_dir, spec)
        r_lim = client.post("/api/jobs/quota_save_job/approve")
        assert r_lim.status_code == 200
        assert len(repair_calls) == 1
        assert len(audit_calls) == 1
    finally:
        web_app.WORK_DIR = orig_work


def test_universal_ocr_titleblock_filter_pdf_scale_and_edge_segments(tmp_path: Path):
    """11. OCRExtractor ignora cajetín inferior derecho, PDFExtractor detecta escala dividida y sheet_edge_flange con segments/hem compila."""
    # A) Imagen sintética con 5 vistas separadas + cajetín rectangular en esquina inferior derecha
    im = Image.new("RGB", (800, 600), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    for box in ([60, 50, 220, 170], [260, 50, 420, 170], [60, 210, 220, 310], [260, 210, 420, 310], [60, 360, 240, 510]):
        dr.rectangle(box, outline=(0, 0, 0), width=3)
    dr.rectangle([420, 450, 770, 575], outline=(0, 0, 0), width=3)
    dr.line([420, 500, 770, 500], fill=(0, 0, 0), width=2)
    img_p = tmp_path / "plano_con_cajetin.png"
    im.save(img_p)

    ev_img = OCRExtractor(img_p, job_id="ocr_tb").extract(output_dir=tmp_path / "ocr_tb")
    assert ev_img.subtipo_entrada == "imagen_plano_2d"
    assert 4 <= len(ev_img.vistas_pdf) <= 6

    # B) Escala dividida en celdas de cajetín ('SCALE' arriba y '1 : 2' debajo)
    lbl, fac = PDFExtractor._detect_scale_from_words([
        (200.0, 250.0, 212.0, 253.0, "SCALE"),
        (215.0, 257.0, 218.0, 260.0, "1"),
        (219.0, 257.0, 220.0, 260.0, ":"),
        (221.0, 257.0, 224.0, 260.0, "2"),
    ])
    assert lbl == "1:2"
    assert fac == pytest.approx(2.0)

    # C) SolidCraft 0.46.2: sheet_rules (relief_width/depth) + sheet_edge_flange (segments anidados en edge) + sheet_hem
    job_dir = tmp_path / "seg_hem_job"
    spec = ModelSpec(
        job_id="seg_hem_job",
        nombre_pieza="Chapa con segmentos y dobladillo",
        unidades="mm",
        estrategia=EstrategiaConstruccion(familia_pieza="chapa_metalica"),
        material=EspecificacionMaterial(tipo="chapa_metalica", nombre="Acero", espesor="T"),
        parametros={
            "T": ParametroNombrado(nombre="T", valor=1.5, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95),
        },
        cad_program=CadProgram(steps=[
            CadStep(
                id="s1",
                op="sheet_rules",
                params={"thickness": "T", "k_factor": 0.44, "bend_radius": 2.0, "relief_width": 1.0, "relief_depth": 1.0},
            ),
            CadStep(id="s2", op="sheet_base", params={"plane": "XY", "rect": {"p0": [-40.0, -25.0], "p1": [40.0, 25.0]}}),
            CadStep(
                id="s3",
                op="sheet_edge_flange",
                params={
                    "edge_selector": EdgeSelector(axis="X", at_y="max", at_z="max").model_dump(),
                    "height": "20mm",
                    "angle": "90deg",
                    "position": "inside",
                    "segments": [
                        {"from": 0.0, "to": 0.35, "height": 12.0, "angle": 90.0},
                        {"from": 0.35, "to": 0.65, "height": 24.0, "angle": 90.0},
                        {"from": 0.65, "to": 1.0, "height": 12.0, "angle": 90.0},
                    ],
                },
            ),
            CadStep(
                id="s4",
                op="sheet_hem",
                params={
                    "edge_selector": EdgeSelector(axis="X", at_y="min", at_z="max").model_dump(),
                    "length": 6.0,
                    "gap": 1.5,
                    "flip": True,
                },
            ),
        ]),
        verificacion_esperada=ExpectedVerification(bbox_mm=[80.0, 52.0, 24.0], is_sheet_metal=True),
        origen_interpretacion="ia_multimodal",
    )
    _write_spec(job_dir, spec)
    comp = ModeladorAgent(work_base=str(tmp_path)).run("seg_hem_job")
    assert comp.success, f"Error en segmentos/hem: {comp.errores}"
    body = comp.medidas["bodies"][0]
    assert body["closed"] is True
    assert body["sheet_metal"] is True


def test_solidcraft_0491_ir_parameters_and_frame_profile_normalization(tmp_path: Path):
    """12. Verifica parámetros SolidCraft 0.49.1 en CompositionalIRCompiler (through_all, fillet 0.49.1, hole head/modeled y frame_member)."""
    from src.compiler.ir_compiler import CompositionalIRCompiler
    from src.compiler.solidcraft_catalog import SOLIDCRAFT_CLI_PATH

    spec_dict = {
        "parametros": {"L": {"valor": 120.0}, "W": {"valor": 40.0}, "WALL": {"valor": 3.0}},
        "cad_program": {
            "steps": [
                {
                    "id": "s_ext",
                    "op": "extrude",
                    "params": {
                        "plane": "XY",
                        "rect": {"p0": [0, 0], "p1": ["L", "W"]},
                        "distance": 12.0,
                        "start_offset": 1.0,
                        "corner": "round",
                    },
                },
                {
                    "id": "s_cut",
                    "op": "extrude",
                    "params": {
                        "plane": "XY",
                        "circles": [{"center": [60, 20], "diameter": 8.0}],
                        "operation": "cut",
                        "through_all": True,
                    },
                },
                {
                    "id": "s_fillet",
                    "op": "fillet",
                    "params": {
                        "edges": [[60, 0, 13]],
                        "radius": 2.0,
                        "type": "constant",
                        "corner": "rolling",
                        "turn": "mitre",
                        "fit": "reduce",
                    },
                },
                {
                    "id": "s_hole",
                    "op": "hole",
                    "params": {
                        "plane": "XY",
                        "offset": 13.0,
                        "centers": [[20, 20]],
                        "clearance": "M6",
                        "fit": "normal",
                        "head": "ISO 4762",
                    },
                },
                {
                    "id": "s_frame",
                    "op": "frame_member",
                    "params": {
                        "plane": "XY",
                        "points": [[0, 60], ["L", 60]],
                        "profile": {"kind": "rect_tube", "height": 30, "width": 30, "thickness": "WALL"},
                        "angle": 15,
                        "corner": "mitre",
                        "coped": True,
                    },
                },
            ]
        },
    }
    ir = CompositionalIRCompiler(work_dir=tmp_path)
    cmds, warns = ir.compile_program(spec_dict)
    assert not any("no se encontraron" in w.lower() for w in warns)

    ext_cmds = [c for c in cmds if c["command"] == "solid.extrude"]
    assert ext_cmds[0]["params"]["start_offset"] == pytest.approx(1.0)
    assert ext_cmds[0]["params"]["corner"] == "round"
    assert ext_cmds[1]["params"].get("through_all") is True
    assert "distance" not in ext_cmds[1]["params"]

    fil_cmd = next(c for c in cmds if c["command"] == "solid.fillet")
    assert fil_cmd["params"]["type"] == "constant"
    assert fil_cmd["params"]["corner"] == "rolling"
    assert fil_cmd["params"]["turn"] == "mitre"

    hole_cmd = next(c for c in cmds if c["command"] == "solid.hole")
    assert hole_cmd["params"]["clearance"] == "M6"
    assert hole_cmd["params"]["head"] == "ISO 4762"
    assert hole_cmd["params"]["fit"] == "normal"

    fm_cmd = next(c for c in cmds if c["command"] == "frame.member")
    assert fm_cmd["params"]["profile"]["wall"] == pytest.approx(3.0)
    assert "thickness" not in fm_cmd["params"]["profile"]
    assert fm_cmd["params"]["angle"] == pytest.approx(15.0)
    assert fm_cmd["params"]["corner"] == "mitre"
    assert fm_cmd["params"]["coped"] is True

    if SOLIDCRAFT_CLI_PATH.exists():
        job_dir = tmp_path / "live_0491_frame"
        spec = ModelSpec(
            job_id="live_0491_frame",
            nombre_pieza="Marco 0.49.1 rect_tube rotado",
            unidades="mm",
            estrategia=EstrategiaConstruccion(familia_pieza="perfil_estructural"),
            material=EspecificacionMaterial(tipo="perfil_estructural", nombre="Acero", espesor="WALL"),
            parametros={
                "WALL": ParametroNombrado(nombre="WALL", valor=2.5, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95),
            },
            cad_program=CadProgram(steps=[
                CadStep(
                    id="fm1",
                    op="frame_member",
                    params={
                        "plane": "XY",
                        "points": [[0, 0], [100, 0], [100, 80]],
                        "profile": {"kind": "rect_tube", "height": 25, "width": 25, "thickness": "WALL"},
                        "angle": 15,
                        "corner": "mitre",
                        "coped": True,
                    },
                )
            ]),
            verificacion_esperada=ExpectedVerification(bbox_mm=[115.0, 95.0, 35.0], is_sheet_metal=False),
            origen_interpretacion="ia_multimodal",
        )
        _write_spec(job_dir, spec)
        comp = ModeladorAgent(work_base=str(tmp_path)).run("live_0491_frame")
        assert comp.success, f"Falló frame_member 0.49.1: {comp.errores}"
        assert len(comp.medidas.get("bodies") or []) == 2


def test_solidcraft_0601_ir_compiler_new_parameters(tmp_path: Path):
    """13. Verifica forwarding de parámetros SolidCraft 0.60.1 en CompositionalIRCompiler."""
    from src.compiler.ir_compiler import CompositionalIRCompiler

    spec_dict = {
        "parametros": {"L": {"valor": 80.0}},
        "cad_program": {
            "steps": [
                {
                    "id": "sc_contour",
                    "op": "sheet_contour",
                    "params": {
                        "plane": "YZ",
                        "points": [[0, 0], [0, 20], [30, 20]],
                        "distance": "L",
                        "orientation": "center",
                        "symmetric": True,
                        "radius": 2.0,
                    },
                },
                {
                    "id": "sc_edge",
                    "op": "sheet_edge_flange",
                    "params": {
                        "edges": [[0, 0, 10]],
                        "height": 15.0,
                        "offset": 1.5,
                        "start_extension": 2.0,
                        "end_extension": 2.0,
                    },
                },
                {
                    "id": "sc_ext",
                    "op": "extrude",
                    "params": {
                        "plane": "XY",
                        "rect": {"p0": [0, 0], "p1": [20, 20]},
                        "to_next": True,
                        "operation": "cut",
                        "keep_removed": True,
                        "whole_curves": True,
                    },
                },
                {
                    "id": "sc_fm",
                    "op": "frame_member",
                    "params": {
                        "plane": "XY",
                        "points": [[0, 0], [50, 0]],
                        "profile": {"kind": "bar", "width": 10, "height": 20},
                        "up": "Y",
                        "turns": {"l1": 45.0},
                    },
                },
            ]
        },
    }
    ir = CompositionalIRCompiler(work_dir=tmp_path)
    cmds, _ = ir.compile_program(spec_dict)

    flanges = [c for c in cmds if c["command"] == "sheet.flange"]
    assert flanges[0]["params"]["orientation"] == "center"
    assert flanges[0]["params"]["symmetric"] is True
    assert flanges[0]["params"]["radius"] == pytest.approx(2.0)
    assert flanges[1]["params"]["offset"] == pytest.approx(1.5)
    assert flanges[1]["params"]["start_extension"] == pytest.approx(2.0)
    assert flanges[1]["params"]["end_extension"] == pytest.approx(2.0)

    ext = next(c for c in cmds if c["command"] == "solid.extrude")
    assert ext["params"]["to_next"] is True
    assert "distance" not in ext["params"]
    assert ext["params"]["keep_removed"] is True
    assert ext["params"]["whole_curves"] is True

    fm = next(c for c in cmds if c["command"] == "frame.member")
    assert fm["params"]["up"] == "Y"
    assert fm["params"]["turns"] == {"l1": 45.0}

