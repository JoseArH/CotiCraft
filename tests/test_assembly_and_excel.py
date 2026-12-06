from __future__ import annotations

import json
import math
from pathlib import Path

import ezdxf
import numpy as np
import openpyxl
from fastapi.testclient import TestClient

from src.agents.critico_agent import CriticoAgent
from src.agents.descomponedor_agent import DescomponedorAgent
from src.agents.ensamblador_agent import (
    EnsambladorAgent,
    format_part_name_with_quantity,
)
from src.agents.orquestador_agent import OrquestadorAgent
from src.compiler.model_compiler import ModelCompiler, SOLIDCRAFT_CLI_PATH
from src.compiler.solidcraft_client import SolidCraftClient
from src.config import settings
from src.exporters.excel_bom import generate_job_excel_bom
from src.extractors.dxf_extractor import DXFExtractor


def test_naming_convention_with_quantity_and_lengths():
    # Marca cliente repetida
    assert format_part_name_with_quantity("HEB-200", 4, marca_cliente="F11") == "F11_HEB-200_4"
    assert format_part_name_with_quantity("perfil 5", 4) == "perfil 5_4"
    # Mismo perfil con distintos largos sin marca cliente
    assert format_part_name_with_quantity(
        "IPE-140", 4, marca_cliente=None, largo_mm=2400.0, tiene_largos_multiples=True
    ) == "IPE-140_L2400_4"
    assert format_part_name_with_quantity(
        "IPE-140", 2, marca_cliente=None, largo_mm=4100.0, tiene_largos_multiples=True
    ) == "IPE-140_L4100_2"
    # Misma marca con múltiples largos distintos (evita colisión de .sc vinculados)
    assert format_part_name_with_quantity(
        "HEB-280", 3, marca_cliente="F15", largo_mm=4400.0, tiene_largos_multiples=True
    ) == "F15_HEB-280_L4400_3"
    # Pieza única (sin sufijo _1)
    assert format_part_name_with_quantity("PL20x300", 1) == "PL20x300"


def test_rigid_matrices_are_orthonormal_right_handed():
    cases = [
        ([0, 0, 50], [0, 0, 6280]),        # Pilar vertical +Z
        ([0, 0, 6280], [4400, 0, 6280]),   # Viga horizontal +X
        ([0, 0, 6280], [0, 8200, 6280]),   # Viga horizontal +Y
        ([0, 8200, 6280], [0, 10600, 4681]),  # Cabio inclinado
        ([0, 0, 50], [4400, 0, 6280]),     # Diagonal arriostramiento
    ]
    for p1, p2 in cases:
        mat = ModelCompiler._matrix_from_two_points(p1, p2)
        assert len(mat) == 16
        M = np.array(mat, dtype=float).reshape(4, 4)
        R = M[:3, :3]
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-6)
        assert abs(np.linalg.det(R) - 1.0) < 1e-6
        # Local [0, 0, L] debe mapear exactamente a p2
        L = math.dist(p1, p2)
        mapped_end = M @ np.array([0.0, 0.0, L, 1.0])
        assert np.allclose(mapped_end[:3], p2, atol=1e-2)

    M_eul = np.array(ModelCompiler._matrix_from_euler([100, 200, 300], [90, 0, 45])).reshape(4, 4)
    assert np.allclose(M_eul[:3, :3].T @ M_eul[:3, :3], np.eye(3), atol=1e-6)
    assert abs(np.linalg.det(M_eul[:3, :3]) - 1.0) < 1e-6


def test_sheet_metal_cabinet_3d_assembly_and_excel_bom(tmp_path: Path, monkeypatch):
    """Verifica el caso prioritario #1: Gabinete de chapa metálica multi-pieza con ensamblaje 3D y Excel BOM."""
    from src.ai.quota_tracker import quota_tracker
    monkeypatch.setattr(settings, "active_model_choice", "deterministic:local")
    monkeypatch.setattr(quota_tracker, "sync_active_model", lambda **kw: None)
    dxf_path = tmp_path / "gabinete_electrico.dxf"
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    msp.add_lwpolyline([(0, 0), (800, 0), (800, 500), (0, 500)], close=True)
    notes = [
        (100, 100, "GABINETE ELECTRICO CHAPA ACERO"),
        (100, 200, "CH-01 Base 800x500 e=2mm"),
        (100, 300, "CH-02 Techo 800x500 e=2mm"),
        (100, 400, "2x CH-03 Lateral 1200x500 e=2mm"),
        (100, 500, "CH-04 Fondo 1200x800 e=2mm"),
        (100, 600, "CH-05 Puerta 1200x800 e=2mm"),
        (100, 700, "2x CH-06 Bandeja 780x460 e=1.5mm"),
    ]
    for x, y, txt in notes:
        msp.add_text(txt, dxfattribs={"insert": (x, y), "height": 12})
    doc.saveas(dxf_path)

    orq = OrquestadorAgent(work_base=tmp_path / "work")
    res = orq.process_file(dxf_path, job_id="gabinete_test")

    layout_file = res.job_dir / "assembly_layout.json"
    assert layout_file.exists()
    layout = json.loads(layout_file.read_text(encoding="utf-8"))

    assert layout["modo_ensamblaje"] == "reconstruido_3d"
    assert "Chapa" in layout["clasificacion"]["area_expertise"]
    assert layout["total_piezas_unicas"] == 6
    assert layout["total_instancias"] == 8  # 1 base + 1 techo + 2 laterales + 1 fondo + 1 puerta + 2 bandejas

    # Verificar nombres con cantidad _2 en laterales y bandejas
    names = [p["nombre_con_cantidad"] for p in layout["piezas"]]
    assert any(n.endswith("_2") and "Lateral" in n for n in names), f"Falta sufijo _2 en laterales: {names}"
    assert any(n.endswith("_2") and "Bandeja" in n for n in names), f"Falta sufijo _2 en bandejas: {names}"

    # Verificar que los laterales estén rotados 90° en Y y colocados en bordes opuestos ±X
    laterales = [i for i in layout["instancias"] if "Lateral" in i["zona_o_eje"]]
    assert len(laterales) == 2
    assert laterales[0]["posicion_mm"][0] < 0 and laterales[1]["posicion_mm"][0] > 0
    assert laterales[0]["rotacion_deg"] == [0.0, 90.0, 0.0]

    # Verificar libro Excel BOM con 3 hojas y fórmulas vivas
    xlsx_path = generate_job_excel_bom(res.job_dir)
    assert xlsx_path.exists()
    wb = openpyxl.load_workbook(xlsx_path)
    assert wb.sheetnames == ["Resumen_Proyecto", "Lista_Piezas_BOM", "Ubicaciones_3D"]
    ws_bom = wb["Lista_Piezas_BOM"]
    assert ws_bom.max_row == 4 + 6 + 1  # cabecera + 6 piezas + fila TOTAL
    assert str(ws_bom.cell(row=ws_bom.max_row, column=4).value).startswith("=SUM(")


def test_web_excel_and_assembly_layout_endpoints(tmp_path: Path, monkeypatch):
    """Verifica que los endpoints REST /excel y /assembly-layout respondan correctamente."""
    from src.web import app as web_app

    work_dir = tmp_path / "work"
    job_dir = work_dir / "test_web_job"
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "model_spec.json").write_text(
        json.dumps({
            "job_id": "test_web_job",
            "nombre_pieza": "Placa Test",
            "unidades": "mm",
            "estrategia": {"familia_pieza": "solido_mecanizado", "subtipo_pieza": "placa_perforada", "que_estoy_viendo": "Placa de acero"},
            "material": {"tipo": "solido_mecanizado", "nombre": "Acero S275JR", "espesor": 10.0},
            "parametros": {
                "LARGO_PLACA": {"nombre": "LARGO_PLACA", "valor": 200.0, "unidad": "mm", "origen": "cotas_plano", "confianza": 0.99},
                "ANCHO_PLACA": {"nombre": "ANCHO_PLACA", "valor": 200.0, "unidad": "mm", "origen": "cotas_plano", "confianza": 0.99},
                "ESPESOR_PLACA": {"nombre": "ESPESOR_PLACA", "valor": 10.0, "unidad": "mm", "origen": "cotas_plano", "confianza": 0.99},
            },
            "operaciones": [],
        }),
        encoding="utf-8",
    )

    monkeypatch.setattr(web_app, "WORK_DIR", work_dir)
    client = TestClient(web_app.app)

    r_xlsx = client.get("/api/jobs/test_web_job/excel")
    assert r_xlsx.status_code == 200
    assert "spreadsheetml" in r_xlsx.headers.get("content-type", "")
    assert len(r_xlsx.content) > 2000

    r_job = client.get("/api/jobs/test_web_job")
    assert r_job.status_code == 200
    assert r_job.json().get("excel_url") == "/api/jobs/test_web_job/excel"


def test_elevation_island_segmentation_no_bleed(tmp_path: Path, monkeypatch):
    """Demuestra que dos alzados adyacentes con título alineado a la izquierda nunca roban diagonales vecinas."""
    from src.ai.quota_tracker import quota_tracker
    monkeypatch.setattr(settings, "active_model_choice", "deterministic:local")
    monkeypatch.setattr(quota_tracker, "sync_active_model", lambda **kw: None)
    dxf_path = tmp_path / "adjacent_elevs.dxf"
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()

    # Planta mínima (ejes A1, A2 x EA, EB)
    for x in (0.0, 4000.0):
        for y in (0.0, 5000.0):
            msp.add_line((x - 100, y), (x + 100, y))
            msp.add_line((x, y - 100), (x, y + 100))
    msp.add_text("PLANTA DE ESTRUCTURA", dxfattribs={"insert": (500, -1500), "height": 120})
    msp.add_text("A1", dxfattribs={"insert": (0, 6200), "height": 120})
    msp.add_text("A2", dxfattribs={"insert": (4000, 6200), "height": 120})
    msp.add_text("EA", dxfattribs={"insert": (-1200, 5000), "height": 120})
    msp.add_text("EB", dxfattribs={"insert": (-1200, 0), "height": 120})
    msp.add_text("HEB200", dxfattribs={"insert": (100, 100), "height": 100})
    msp.add_text("HEB200", dxfattribs={"insert": (4100, 100), "height": 100})
    msp.add_text("HEB200", dxfattribs={"insert": (100, 5100), "height": 100})
    msp.add_text("HEB200", dxfattribs={"insert": (4100, 5100), "height": 100})
    msp.add_text("IPE200", dxfattribs={"insert": (2000, 0), "height": 100})

    # Alzado EA en x=[10000..14500], y=[15000..20000] CON cruz de San Andrés y título alineado a la izquierda
    for cx in (10500.0, 14500.0):
        msp.add_line((cx - 80, 15000), (cx - 80, 19500))
        msp.add_line((cx + 80, 15000), (cx + 80, 19500))
    msp.add_line((10000, 15000), (15000, 15000))
    msp.add_line((10500, 19500), (14500, 19500))
    msp.add_line((10500, 19300), (14500, 19300))
    # Cruz de San Andrés en el borde derecho de EA (x=10500..14500)
    msp.add_line((10500, 15050), (14500, 19300))
    msp.add_line((14500, 15050), (10500, 19300))
    msp.add_text("EJE EA", dxfattribs={"insert": (10600, 14200), "height": 140})
    msp.add_text("+0", dxfattribs={"insert": (10100, 15000), "height": 100})
    msp.add_text("+4500", dxfattribs={"insert": (10100, 19500), "height": 100})
    msp.add_text("A1", dxfattribs={"insert": (10500, 14700), "height": 100})
    msp.add_text("A2", dxfattribs={"insert": (14500, 14700), "height": 100})
    msp.add_text("F102", dxfattribs={"insert": (12600, 17500), "height": 100})
    msp.add_text("L45X5", dxfattribs={"insert": (12600, 17300), "height": 100})

    # Alzado EB justo a la derecha x=[16500..20500], SIN arriostramiento
    for cx in (16500.0, 20500.0):
        msp.add_line((cx - 80, 15000), (cx - 80, 21000))
        msp.add_line((cx + 80, 15000), (cx + 80, 21000))
    msp.add_line((16000, 15000), (21000, 15000))
    msp.add_line((16500, 21000), (20500, 21000))
    msp.add_line((16500, 20750), (20500, 20750))
    msp.add_text("EJE EB", dxfattribs={"insert": (16600, 14200), "height": 140})
    msp.add_text("+0", dxfattribs={"insert": (16100, 15000), "height": 100})
    msp.add_text("+6000", dxfattribs={"insert": (16100, 21000), "height": 100})
    msp.add_text("A1", dxfattribs={"insert": (16500, 14700), "height": 100})
    msp.add_text("A2", dxfattribs={"insert": (20500, 14700), "height": 100})

    doc.saveas(dxf_path)
    ev = DXFExtractor(dxf_path).extract()
    ens = EnsambladorAgent()
    islands = ens._segment_elevation_islands(ev, [(-1500, -2000, 5000, 6800)])
    assert len(islands) == 2
    isl_ea = next(i for i in islands if i["ax_name"] == "EA")
    isl_eb = next(i for i in islands if i["ax_name"] == "EB")
    assert isl_ea["bbox"][2] < isl_eb["bbox"][0]  # estrictamente disjuntas

    layout, _ = ens.build_layout("iso_test", "adjacent_elevs.dxf", ev, [])
    bracings = [i for i in layout.instancias if "Arriostramiento" in i.zona_o_eje]
    assert len(bracings) == 2
    assert all("EA" in b.zona_o_eje for b in bracings)
    assert not any("EB" in b.zona_o_eje for b in bracings)


def test_sloped_lean_to_roof_step_from_elevation_lines(tmp_path: Path, monkeypatch):
    """Verifica que una marquesina inclinada (~6°) contra un pilar alto genere el escalón vertical y correas inclinadas."""
    from src.ai.quota_tracker import quota_tracker
    monkeypatch.setattr(settings, "active_model_choice", "deterministic:local")
    monkeypatch.setattr(quota_tracker, "sync_active_model", lambda **kw: None)
    dxf_path = tmp_path / "nave_dos_alturas.dxf"
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()

    # Planta 2 ejes X (X1=0, X2=4000) x 3 ejes Y (YC=0, YB=4000, YA=6400)
    for x in (0.0, 4000.0):
        for y in (0.0, 4000.0, 6400.0):
            msp.add_line((x - 90, y), (x + 90, y))
            msp.add_line((x, y - 90), (x, y + 90))
    msp.add_text("PLANTA DE ESTRUCTURA", dxfattribs={"insert": (1000, -1400), "height": 120})
    msp.add_text("P1", dxfattribs={"insert": (0, 7200), "height": 120})
    msp.add_text("P2", dxfattribs={"insert": (4000, 7200), "height": 120})
    msp.add_text("YA", dxfattribs={"insert": (-1000, 6400), "height": 120})
    msp.add_text("YB", dxfattribs={"insert": (-1000, 4000), "height": 120})
    msp.add_text("YC", dxfattribs={"insert": (-1000, 0), "height": 120})
    for x in (0.0, 4000.0):
        for y in (0.0, 4000.0, 6400.0):
            msp.add_text("HEB200", dxfattribs={"insert": (x + 80, y + 80), "height": 90})
    # Cabios en YA-YB y viga en YB-YC
    msp.add_text("IPE180", dxfattribs={"insert": (0, 5200), "height": 90, "rotation": 90})
    msp.add_text("IPE180", dxfattribs={"insert": (4000, 5200), "height": 90, "rotation": 90})
    msp.add_text("IPE240", dxfattribs={"insert": (0, 2000), "height": 90, "rotation": 90})
    msp.add_text("IPE240", dxfattribs={"insert": (4000, 2000), "height": 90, "rotation": 90})
    # Dos correas IPN140 en la marquesina YA-YB
    msp.add_text("IPN-140", dxfattribs={"insert": (2000, 5800), "height": 90})
    msp.add_text("IPN-140", dxfattribs={"insert": (2000, 4600), "height": 90})
    msp.add_text("5,7°", dxfattribs={"insert": (2000, 5200), "height": 80})

    # Alzado EJE P1 en x=[12000..19000], y=[12000..19000] (YA=12000, YB=14400, YC=18400)
    z0 = 12000.0
    msp.add_line((11500, z0), (19000, z0))
    # Pilares: YA llega solo a +4600; YB y YC llegan a +6300
    for ux, hcol in ((12000.0, 4600.0), (14400.0, 6300.0), (18400.0, 6300.0)):
        msp.add_line((ux - 80, z0), (ux - 80, z0 + hcol))
        msp.add_line((ux + 80, z0), (ux + 80, z0 + hcol))
    # Viga horizontal YB..YC en +6300..+6540
    msp.add_line((14400, z0 + 6300), (18400, z0 + 6300))
    msp.add_line((14400, z0 + 6540), (18400, z0 + 6540))
    # Cabio inclinado YA..YB a ~5.7° (Z_top=4600 en YA -> Z_top=4840 en YB, dejando escalón de 1460 mm!)
    msp.add_line((12000, z0 + 4420), (14400, z0 + 4660))
    msp.add_line((12000, z0 + 4600), (14400, z0 + 4840))
    msp.add_text("EJE P1", dxfattribs={"insert": (15000, z0 - 900), "height": 140})
    msp.add_text("+0", dxfattribs={"insert": (11600, z0), "height": 100})
    msp.add_text("+6300", dxfattribs={"insert": (11600, z0 + 6300), "height": 100})
    msp.add_text("YA", dxfattribs={"insert": (12000, z0 - 300), "height": 100})
    msp.add_text("YB", dxfattribs={"insert": (14400, z0 - 300), "height": 100})
    msp.add_text("YC", dxfattribs={"insert": (18400, z0 - 300), "height": 100})

    # Alzado EJE YA (solo altura baja 4600, sin +6300)
    msp.add_line((22000, z0), (27000, z0))
    for ux in (22500.0, 26500.0):
        msp.add_line((ux - 80, z0), (ux - 80, z0 + 4600))
        msp.add_line((ux + 80, z0), (ux + 80, z0 + 4600))
    msp.add_line((22500, z0 + 4600), (26500, z0 + 4600))
    msp.add_line((22500, z0 + 4740), (26500, z0 + 4740))
    msp.add_text("EJE YA", dxfattribs={"insert": (24000, z0 - 900), "height": 140})
    msp.add_text("+0", dxfattribs={"insert": (22100, z0), "height": 100})
    msp.add_text("P1", dxfattribs={"insert": (22500, z0 - 300), "height": 100})
    msp.add_text("P2", dxfattribs={"insert": (26500, z0 - 300), "height": 100})

    doc.saveas(dxf_path)
    ev = DXFExtractor(dxf_path).extract()
    ens = EnsambladorAgent()
    layout, _ = ens.build_layout("step_test", "nave_dos_alturas.dxf", ev, [])

    cabios = [i for i in layout.instancias if "IPE-180" in i.nombre_pieza]
    assert len(cabios) == 2
    for c in cabios:
        z_hi = max(c.posicion_mm[2], c.punto_fin_mm[2])
        z_lo = min(c.posicion_mm[2], c.punto_fin_mm[2])
        assert z_hi < 5200.0, f"El cabio no debe subir hasta +6300! Z_hi={z_hi}"
        pitch = math.degrees(math.atan2(z_hi - z_lo, math.hypot(c.punto_fin_mm[0] - c.posicion_mm[0], c.punto_fin_mm[1] - c.posicion_mm[1])))
        assert 4.0 <= pitch <= 7.5, f"Pendiente esperada ~5.7°, obtenida {pitch:.2f}°"

    correas = [i for i in layout.instancias if "IPN-140" in i.nombre_pieza]
    assert len(correas) == 2
    assert all(c.posicion_mm[2] < 5000.0 for c in correas)


def test_curved_beam_path_detection_and_sweep_compile(tmp_path: Path, monkeypatch):
    """Verifica detección de trayectoria curva ARC+LINE y compilación real con solid.sweep en SolidCraft."""
    from src.ai.quota_tracker import quota_tracker
    monkeypatch.setattr(settings, "active_model_choice", "deterministic:local")
    monkeypatch.setattr(quota_tracker, "sync_active_model", lambda **kw: None)
    dxf_path = tmp_path / "monorrail.dxf"
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    msp.add_text("PLANTA DE ESTRUCTURA", dxfattribs={"insert": (2000, -1000), "height": 120})
    msp.add_text("P1", dxfattribs={"insert": (0, 6000), "height": 120})
    msp.add_text("P2", dxfattribs={"insert": (6000, 6000), "height": 120})
    msp.add_text("PA", dxfattribs={"insert": (-800, 5000), "height": 120})
    msp.add_text("PB", dxfattribs={"insert": (-800, 0), "height": 120})
    for x in (0.0, 6000.0):
        for y in (0.0, 5000.0):
            msp.add_text("HEB200", dxfattribs={"insert": (x + 50, y + 50), "height": 80})
    msp.add_text("+6000", dxfattribs={"insert": (-1000, 12000), "height": 80})

    # Monorraíl U concéntrico (R_mid=1500, ancho=110) con 2 ramas rectas tangentes de 3000 mm
    cx, cy = 2000.0, 2500.0
    msp.add_arc((cx, cy), radius=1445.0, start_angle=90.0, end_angle=270.0, dxfattribs={"layer": "CARRIL"})
    msp.add_arc((cx, cy), radius=1555.0, start_angle=90.0, end_angle=270.0, dxfattribs={"layer": "CARRIL"})
    for y_edge in (cy + 1445.0, cy + 1555.0, cy - 1445.0, cy - 1555.0):
        msp.add_line((cx, y_edge), (cx + 3000.0, y_edge), dxfattribs={"layer": "CARRIL"})
    msp.add_text("IPE 220", dxfattribs={"insert": (3200, cy + 1500), "height": 90})

    doc.saveas(dxf_path)
    ev = DXFExtractor(dxf_path).extract()
    ens = EnsambladorAgent()
    layout, elems = ens.build_layout("mono_test", "monorrail.dxf", ev, [])
    curved = [i for i in layout.instancias if i.trayectoria_curva]
    assert len(curved) == 1
    assert len(curved[0].trayectoria_curva) == 3
    assert curved[0].trayectoria_curva[1].tipo == "arc"
    assert curved[0].longitud_mm and curved[0].longitud_mm > 10000.0

    # Compilar la sub-pieza curva real en SolidCraft si el CLI está instalado
    if SOLIDCRAFT_CLI_PATH.exists():
        elem_curvo = next(e for e in elems if e.subtipo_pieza == "perfil_curvo_barrido")
        sub_spec = DescomponedorAgent().build_component_model_spec("sub_curvo", elem_curvo).model_dump()
        comp = ModelCompiler(client=SolidCraftClient(), work_dir=str(tmp_path / "sub_curvo"))
        res = comp.compile(sub_spec)
        assert res.success, f"Fallo al barrer perfil curvo: {res.errores}"
        assert res.sc_path and Path(res.sc_path).exists()


def test_assembly_critic_catches_bad_slope_and_floating_beam(tmp_path: Path):
    """Demuestra que CriticoAgent Capa 1 (0 tokens) atrapa pendientes incompatibles y vigas flotantes."""
    work_base = tmp_path / "work"
    job_dir = work_base / "bad_asm"
    (job_dir / "cad").mkdir(parents=True, exist_ok=True)
    (job_dir / "model_spec.json").write_text(
        json.dumps({"job_id": "bad_asm", "nombre_pieza": "Bad", "material": {"tipo": "perfil_estructural"}, "parametros": {}}),
        encoding="utf-8",
    )
    (job_dir / "evidencia.json").write_text(
        json.dumps({
            "job_id": "bad_asm", "archivo_origen": "bad.dxf", "tipo_archivo": "dxf",
            "textos": [
                {"texto": "5,5°", "posicion": {"x": 10, "y": 10, "z": 0}, "origen_extraccion": "dxf_entity"},
                {"texto": "+6000", "posicion": {"x": 10, "y": 200, "z": 0}, "origen_extraccion": "dxf_entity"},
            ],
        }),
        encoding="utf-8",
    )
    (job_dir / "assembly_layout.json").write_text(
        json.dumps({
            "job_id": "bad_asm",
            "archivo_origen": "bad.dxf",
            "modo_ensamblaje": "reconstruido_3d",
            "bounding_box_mm": {"x": 4000.0, "y": 4000.0, "z": 6000.0},
            "piezas": [],
            "instancias": [
                {"instance_id": "i1", "part_code": "col", "nombre_pieza": "HEB-200", "posicion_mm": [0, 0, 0], "punto_fin_mm": [0, 0, 6000], "zona_o_eje": "Pilar 1"},
                # Viga con pendiente falsa de 33.7° frente a 5.5° del plano
                {"instance_id": "i2", "part_code": "cab", "nombre_pieza": "IPE-180", "posicion_mm": [0, 0, 6000], "punto_fin_mm": [0, 2400, 4400], "zona_o_eje": "Cabio P1"},
                # Viga completamente flotante desconectada
                {"instance_id": "i3", "part_code": "flt", "nombre_pieza": "IPE-220", "posicion_mm": [2000, 2000, 3500], "punto_fin_mm": [4000, 2000, 3500], "zona_o_eje": "Carril Flotante"},
            ],
        }),
        encoding="utf-8",
    )

    critico = CriticoAgent(work_base=str(work_base))
    informe = critico.run("bad_asm", iteration=1)
    assert not informe["aprobado"]
    tipos = {d["tipo"] for d in informe["discrepancias"]}
    assert "pendiente_inconsistente" in tipos
    assert "miembro_flotante" in tipos


def test_free_ai_structured_micro_prompts_and_critic_layer2(tmp_path: Path, monkeypatch):
    """Verifica compatibilidad con IAs gratuitas vía generate_structured y analyze_images_structured (<2500 chars)."""
    import io
    from PIL import Image
    import src.ai as ai_mod
    from src.agents.critico_agent import AssemblyViewMicroAudit
    from src.agents.ensamblador_agent import SpatialInstanceAI, SpatialLayoutAIResponse, UnresolvedMemberZAI, UnresolvedZBatchAI
    from src.agents.descomponedor_agent import ElementoDetectado
    from src.models.evidencia import EvidenciaResult
    from src.models.model_spec import OrigenDato, ParametroNombrado

    recorded_prompts: list[tuple[str, int, str]] = []

    class DummyFreeAIProvider:
        def generate_structured(self, prompt: str, response_model, system_prompt: str = "", **kwargs):
            recorded_prompts.append(("text", len(prompt), response_model.__name__))
            if response_model is UnresolvedZBatchAI:
                return UnresolvedZBatchAI(
                    resueltos=[UnresolvedMemberZAI(member_id="Viga P2 (PB-PA)", z_start_mm=4850.0, z_end_mm=4600.0, razon="Cabio inclinado alero")]
                )
            if response_model is SpatialLayoutAIResponse:
                return SpatialLayoutAIResponse(
                    ensamblable=True,
                    instancias=[
                        SpatialInstanceAI(part_code="pilar_base", posicion_mm=[0.0, 0.0, 0.0], rotacion_deg=[0.0, 0.0, 0.0], zona_o_eje="Base"),
                        SpatialInstanceAI(part_code="tapa_sup", posicion_mm=[0.0, 0.0, 500.0], rotacion_deg=[0.0, 0.0, 0.0], zona_o_eje="Techo"),
                    ],
                )
            raise AssertionError(f"Modelo inesperado: {response_model}")

        def analyze_images_structured(self, images, prompt: str, response_model, system_prompt: str = "", **kwargs):
            recorded_prompts.append(("vision", len(prompt), response_model.__name__))
            assert len(images) == 2 and all(mime == "image/png" for _, mime in images)
            assert response_model is AssemblyViewMicroAudit
            return AssemblyViewMicroAudit(
                vista_auditada="lateral",
                silueta_coincide=False,
                escalones_y_niveles_correctos=False,
                pendientes_correctas=True,
                discrepancia_principal="Falta el escalón de cumbrera entre nave principal y marquesina.",
            )

    dummy_prov = DummyFreeAIProvider()
    assert not hasattr(dummy_prov, "generate_json")
    monkeypatch.setattr(settings, "active_model_choice", "gemini:gemini-2.5-flash-lite")
    monkeypatch.setattr(ai_mod.quota_tracker, "sync_active_model", lambda **k: None)
    monkeypatch.setattr(ai_mod.quota_tracker, "is_exhausted", lambda *a, **k: False)
    monkeypatch.setattr(ai_mod, "_build_provider", lambda **k: dummy_prov)

    ens = EnsambladorAgent()
    raw_insts = [
        {"p1": [0.0, 0.0, 6280.0], "p2": [0.0, 2400.0, 6280.0], "longitud": 2400.0}
    ]
    ens._try_free_ai_disambiguate_z(
        raw_instances=raw_insts,
        unresolved=[{"idx": 0, "zone": "Viga P2 (PB-PA)", "prof": "IPE-200"}],
        z_main=6280.0,
        z_eave_by_y_axis={"PA": 4600.0},
    )
    assert raw_insts[0]["p1"][2] == 4850.0
    assert raw_insts[0]["p2"][2] == 4600.0

    # Verificar _try_ai_spatial_layout (Estrategia 4) usando generate_structured
    ev_empty = EvidenciaResult(job_id="ai_free_test", archivo_origen="custom_rack.dxf", tipo_archivo="dxf")
    elems = [
        ElementoDetectado(
            codigo="pilar_base", nombre="Pilar_Base", familia_pieza="solido_mecanizado", subtipo_pieza="placa_perforada",
            enfoque_modelado="bloque_base", que_estoy_viendo="Base", material_nombre="Acero",
            parametros={"ANCHO": ParametroNombrado(nombre="ANCHO", valor=400.0, origen=OrigenDato.COTAS_PLANO, confianza=0.95)},
            cantidad_detectada=1,
        ),
        ElementoDetectado(
            codigo="tapa_sup", nombre="Tapa_Sup", familia_pieza="solido_mecanizado", subtipo_pieza="placa_perforada",
            enfoque_modelado="bloque_base", que_estoy_viendo="Superior", material_nombre="Acero",
            parametros={"ANCHO": ParametroNombrado(nombre="ANCHO", valor=400.0, origen=OrigenDato.COTAS_PLANO, confianza=0.95)},
            cantidad_detectada=1,
        ),
    ]
    ai_res = ens._try_ai_spatial_layout("ai_free_test", "custom_rack.dxf", ev_empty, elems, "rack 500mm", "Rack")
    assert ai_res is not None
    lay_ai, _ = ai_res
    assert lay_ai.total_instancias == 2

    # Verificar CriticoAgent Capa 2 (analyze_images_structured sobre vistas recortadas + renders)
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (240, 240, 240)).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    work_base = tmp_path / "work_ai"
    job_dir = work_base / "ai_crit"
    cad_dir = job_dir / "cad"
    ref_dir = job_dir / "ref_views"
    cad_dir.mkdir(parents=True, exist_ok=True)
    ref_dir.mkdir(parents=True, exist_ok=True)
    (cad_dir / "render_right.png").write_bytes(png_bytes)
    (ref_dir / "ref_lateral_P1.png").write_bytes(png_bytes)
    (job_dir / "model_spec.json").write_text(
        json.dumps({"job_id": "ai_crit", "nombre_pieza": "Rack", "material": {"tipo": "perfil_estructural"}, "parametros": {}}),
        encoding="utf-8",
    )
    (job_dir / "evidencia.json").write_text(json.dumps({"job_id": "ai_crit", "archivo_origen": "ok.dxf", "tipo_archivo": "dxf", "textos": []}), encoding="utf-8")
    (job_dir / "assembly_layout.json").write_text(
        json.dumps({
            "job_id": "ai_crit",
            "archivo_origen": "ok.dxf",
            "modo_ensamblaje": "reconstruido_3d",
            "bounding_box_mm": {"x": 2000.0, "y": 2000.0, "z": 5000.0},
            "vistas_referencia_recortes": {"lateral": str(ref_dir / "ref_lateral_P1.png")},
            "piezas": [],
            "instancias": [
                {"instance_id": "i1", "part_code": "c1", "nombre_pieza": "HEB-200", "posicion_mm": [0, 0, 0], "punto_fin_mm": [0, 0, 5000], "zona_o_eje": "P1"}
            ],
        }),
        encoding="utf-8",
    )
    critico = CriticoAgent(work_base=str(work_base))
    report, discs, warns = critico._validate_assembly_3d(job_dir, cad_dir, {}, {}, {"total_occurrences": 1})
    assert discs == []
    assert len(report["auditoria_visual_ia"]) == 1
    assert any("Auditoría visual IA (lateral)" in w for w in warns)

    # Todos los micro-prompts deben ser compactos (<2500 chars) para funcionar en modelos gratuitos
    assert [m[2] for m in recorded_prompts] == ["UnresolvedZBatchAI", "SpatialLayoutAIResponse", "AssemblyViewMicroAudit"]
    assert all(plen < 2500 for _, plen, _ in recorded_prompts)
