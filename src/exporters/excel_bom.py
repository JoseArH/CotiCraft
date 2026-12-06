from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from ..models.assembly_layout import AssemblyLayout, ClasificacionProyecto, PiezaCatalogo
from ..models.evidencia import EvidenciaResult


_NAVY_FILL = PatternFill("solid", fgColor="1B2A4A")
_SUBHEADER_FILL = PatternFill("solid", fgColor="2B4C7E")
_ZEBRA_FILL = PatternFill("solid", fgColor="F4F7FB")
_TOTAL_FILL = PatternFill("solid", fgColor="E2EBF6")
_CARD_KEY_FILL = PatternFill("solid", fgColor="EDF2F8")

_THIN_SIDE = Side(style="thin", color="CBD5E1")
_MED_BOTTOM = Side(style="medium", color="1B2A4A")
_CELL_BORDER = Border(left=_THIN_SIDE, right=_THIN_SIDE, top=_THIN_SIDE, bottom=_THIN_SIDE)
_TOTAL_BORDER = Border(left=_THIN_SIDE, right=_THIN_SIDE, top=_MED_BOTTOM, bottom=_MED_BOTTOM)


def _auto_fit_columns(ws, min_width: int = 10, max_width: int = 44) -> None:
    for col in ws.columns:
        max_len = 0
        col_idx = col[0].column
        for cell in col:
            val = "" if cell.value is None else str(cell.value)
            if val.startswith("="):
                val = "123456.78"
            lines = val.splitlines() or [val]
            longest = max(len(line) for line in lines)
            if longest > max_len:
                max_len = longest
        ws.column_dimensions[get_column_letter(col_idx)].width = max(min_width, min(max_width, max_len + 4))


def _load_or_build_layout_for_job(job_dir: Path) -> AssemblyLayout:
    """Carga assembly_layout.json si existe; para piezas individuales construye un AssemblyLayout de 1 ítem."""
    layout_path = job_dir / "assembly_layout.json"
    if layout_path.exists():
        layout = AssemblyLayout.model_validate_json(layout_path.read_text(encoding="utf-8"))
        # Actualizar pesos reales si SolidCraft generó assembly.bom / mass_properties en ejecucion_cad.json
        _enrich_layout_with_real_cad_mass(job_dir, layout)
        return layout

    spec_path = job_dir / "model_spec.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8")) if spec_path.exists() else {}
    ev_path = job_dir / "evidencia.json"
    ev = EvidenciaResult.model_validate_json(ev_path.read_text(encoding="utf-8")) if ev_path.exists() else EvidenciaResult(
        job_id=job_dir.name,
        archivo_origen=job_dir.name,
        tipo_archivo="dxf",
    )

    estr = spec.get("estrategia", {}) or {}
    mat = spec.get("material", {}) or {}
    familia = str(estr.get("familia_pieza") or mat.get("tipo") or "solido_mecanizado")
    subtipo = str(estr.get("subtipo_pieza") or "pieza_unica")
    material_name = str(mat.get("nombre") or "Acero Estructural")
    nombre = str(spec.get("nombre_pieza") or job_dir.name)
    params = spec.get("parametros", {}) or {}

    from ..agents.ensamblador_agent import (
        classify_project,
        estimate_part_engineering,
        format_part_name_with_quantity,
    )

    metrics = estimate_part_engineering(familia, subtipo, material_name, params, cantidad=1)

    class _DummyElem:
        familia_pieza = familia
        subtipo_pieza = subtipo
        material_nombre = material_name

    clasif = classify_project(ev, [_DummyElem()], ev.archivo_origen, str(estr.get("que_estoy_viendo") or ""))
    pieza = PiezaCatalogo(
        numero=1,
        part_code=job_dir.name,
        sub_job_id=job_dir.name,
        marca_cliente=None,
        nombre_base=nombre,
        nombre_con_cantidad=format_part_name_with_quantity(nombre, 1),
        cantidad=1,
        familia_pieza=familia,
        subtipo_pieza=subtipo,
        material=material_name,
        que_estoy_viendo=str(estr.get("que_estoy_viendo") or ""),
        observaciones="Pieza individual",
        confianza=0.95,
        **metrics,
    )
    layout = AssemblyLayout(
        job_id=job_dir.name,
        archivo_origen=ev.archivo_origen,
        clasificacion=clasif,
        modo_ensamblaje="pieza_unica",
        total_piezas_unicas=1,
        total_instancias=1,
        peso_total_estimado_kg=pieza.peso_total_kg or 0.0,
        piezas=[pieza],
        instancias=[],
        notas_ensamblaje=["Modelo individual parametrizado en CotiCraft."],
    )
    _enrich_layout_with_real_cad_mass(job_dir, layout)
    return layout


def _enrich_layout_with_real_cad_mass(job_dir: Path, layout: AssemblyLayout) -> None:
    """Si ejecucion_cad.json contiene datos de masa real de SolidCraft (assembly_bom), actualiza el BOM."""
    ej_path = job_dir / "cad" / "ejecucion_cad.json"
    if not ej_path.exists():
        return
    try:
        ej = json.loads(ej_path.read_text(encoding="utf-8"))
        sc_bom = ej.get("assembly_bom") or {}
        rows = sc_bom.get("rows") or []
        if not rows:
            return
        mass_by_pn: Dict[str, float] = {}
        for r in rows:
            pn = str(r.get("part_number") or r.get("definition") or "").strip()
            mg = r.get("mass_g")
            if pn and isinstance(mg, (int, float)) and mg > 0:
                mass_by_pn[pn] = round(float(mg) / 1000.0, 3)
        if not mass_by_pn:
            return
        total = 0.0
        for p in layout.piezas:
            if p.nombre_con_cantidad in mass_by_pn:
                p.peso_unitario_kg = mass_by_pn[p.nombre_con_cantidad]
                p.peso_total_kg = round(p.peso_unitario_kg * p.cantidad, 3)
            total += float(p.peso_total_kg or 0.0)
        if total > 0:
            layout.peso_total_estimado_kg = round(total, 2)
    except Exception:
        pass


def generate_job_excel_bom(job_dir: Path, output_path: Optional[Path] = None) -> Path:
    """
    Genera el libro Excel corporativo (.xlsx) de ingeniería y lista de materiales (BOM)
    con:
      - Hoja 1: Resumen_Proyecto (tipo de proyecto, área de expertise, totales, materiales, notas)
      - Hoja 2: Lista_Piezas_BOM (nombre con cantidad _N, cantidad, material, espesor, dimensiones, pesos, procesos)
      - Hoja 3: Ubicaciones_3D (coordenadas X,Y,Z, punto fin, rotación y eje/zona de cada instancia del Assembly)
    """
    job_dir = Path(job_dir)
    layout = _load_or_build_layout_for_job(job_dir)

    out_xlsx = output_path or (job_dir / f"{job_dir.name}_BOM.xlsx")
    out_xlsx.parent.mkdir(parents=True, exist_ok=True)

    wb = Workbook()

    # ==================================================================
    # HOJA 1: RESUMEN DEL PROYECTO
    # ==================================================================
    ws_sum = wb.active
    ws_sum.title = "Resumen_Proyecto"
    ws_sum.views.sheetView[0].showGridLines = True

    ws_sum.merge_cells("A1:D1")
    c_title = ws_sum["A1"]
    c_title.value = f"COTICRAFT — FICHA TÉCNICA Y BOM DEL PROYECTO: {layout.archivo_origen}"
    c_title.font = Font(name="Calibri", size=14, bold=True, color="FFFFFF")
    c_title.fill = _NAVY_FILL
    c_title.alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws_sum.row_dimensions[1].height = 30

    bbox = layout.bounding_box_mm or {}
    bbox_str = (
        f"{bbox.get('x', 0):g} × {bbox.get('y', 0):g} × {bbox.get('z', 0):g} mm"
        if bbox.get("x") or bbox.get("y") or bbox.get("z")
        else "Según despiece individual"
    )
    last_bom_row = 4 + max(1, len(layout.piezas))

    summary_rows = [
        ("ID del Proyecto", layout.job_id),
        ("Archivo de Origen", layout.archivo_origen),
        ("Tipo de Proyecto", layout.clasificacion.tipo_proyecto),
        ("Área de Expertise", layout.clasificacion.area_expertise),
        ("Subsector", layout.clasificacion.subsector),
        ("Modo de Ensamblaje 3D", layout.modo_ensamblaje),
        ("Total Piezas Únicas (Referencias)", len(layout.piezas)),
        ("Total Unidades / Instancias en Conjunto", f"=SUM(Lista_Piezas_BOM!D5:D{last_bom_row})"),
        ("Peso Total Estimado (kg)", f"=SUM(Lista_Piezas_BOM!M5:M{last_bom_row})"),
        ("Longitud Total Acumulada Perfiles (m)", f"=SUM(Lista_Piezas_BOM!N5:N{last_bom_row})"),
        ("Área Superficial Total Estimada (m²)", f"=SUM(Lista_Piezas_BOM!O5:O{last_bom_row})"),
        ("Envolvente Global 3D (X × Y × Z)", bbox_str),
        ("Materiales Detectados", ", ".join(layout.clasificacion.materiales_detectados) or "Acero Estructural"),
        ("Fecha de Generación", datetime.now().strftime("%Y-%m-%d %H:%M")),
        ("Resumen Ejecutivo", layout.clasificacion.resumen_ejecutivo),
        ("Notas de Ensamblaje", " | ".join(layout.notas_ensamblaje) if layout.notas_ensamblaje else "—"),
    ]

    for r_idx, (label, value) in enumerate(summary_rows, start=3):
        ws_sum.merge_cells(start_row=r_idx, start_column=2, end_row=r_idx, end_column=4)
        ck = ws_sum.cell(row=r_idx, column=1, value=label)
        cv = ws_sum.cell(row=r_idx, column=2, value=value)
        ck.font = Font(name="Calibri", size=11, bold=True, color="1B2A4A")
        ck.fill = _CARD_KEY_FILL
        ck.alignment = Alignment(horizontal="left", vertical="center")
        cv.font = Font(name="Calibri", size=11, color="0F172A")
        cv.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
        if "Peso" in label or "Longitud" in label or "Área" in label:
            cv.number_format = "#,##0.00"
        elif "Total" in label:
            cv.number_format = "#,##0"
        for col_i in range(1, 5):
            ws_sum.cell(row=r_idx, column=col_i).border = _CELL_BORDER
        ws_sum.row_dimensions[r_idx].height = 24 if len(str(value)) < 90 else 44

    ws_sum.column_dimensions["A"].width = 36
    ws_sum.column_dimensions["B"].width = 30
    ws_sum.column_dimensions["C"].width = 30
    ws_sum.column_dimensions["D"].width = 30

    # ==================================================================
    # HOJA 2: LISTA DE PIEZAS (BOM DETALLADO)
    # ==================================================================
    ws_bom = wb.create_sheet("Lista_Piezas_BOM")
    ws_bom.freeze_panes = "A5"

    ws_bom.merge_cells("A1:R1")
    bt = ws_bom["A1"]
    bt.value = f"LISTA DE MATERIALES Y DESPIECE (BOM) — {layout.archivo_origen}"
    bt.font = Font(name="Calibri", size=13, bold=True, color="FFFFFF")
    bt.fill = _NAVY_FILL
    bt.alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws_bom.row_dimensions[1].height = 28

    ws_bom.merge_cells("A2:R2")
    bs = ws_bom["A2"]
    bs.value = (
        f"Proyecto: {layout.clasificacion.tipo_proyecto}  |  "
        f"Área: {layout.clasificacion.area_expertise}  |  "
        f"Ensamblaje: {layout.modo_ensamblaje}"
    )
    bs.font = Font(name="Calibri", size=10, italic=True, color="FFFFFF")
    bs.fill = _SUBHEADER_FILL
    bs.alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws_bom.row_dimensions[2].height = 20

    bom_headers = [
        "Ítem",
        "Nombre / Referencia Pieza",
        "Marca Cliente",
        "Cantidad (ud)",
        "Familia",
        "Tipo / Subtipo",
        "Material",
        "Espesor (mm)",
        "Largo (mm)",
        "Ancho (mm)",
        "Alto (mm)",
        "Peso Unit. (kg)",
        "Peso Total (kg)",
        "Long. Total (m)",
        "Área Sup. (m²)",
        "Procesos Sugeridos",
        "Confianza",
        "Observaciones / Zonas",
    ]
    header_row = 4
    ws_bom.row_dimensions[header_row].height = 26
    for c_idx, h_text in enumerate(bom_headers, start=1):
        cell = ws_bom.cell(row=header_row, column=c_idx, value=h_text)
        cell.font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
        cell.fill = _NAVY_FILL
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = _CELL_BORDER

    for idx, p in enumerate(layout.piezas, start=1):
        r = header_row + idx
        row_vals = [
            p.numero,
            p.nombre_con_cantidad,
            p.marca_cliente or "—",
            p.cantidad,
            p.familia_pieza.replace("_", " ").title(),
            p.subtipo_pieza.replace("_", " ").title(),
            p.material,
            p.espesor_mm if p.espesor_mm is not None else "N/A",
            p.largo_mm,
            p.ancho_mm,
            p.alto_mm,
            p.peso_unitario_kg or 0.0,
            f"=D{r}*L{r}",
            p.longitud_total_m if p.longitud_total_m is not None else 0.0,
            p.area_superficial_m2 or 0.0,
            ", ".join(p.procesos_sugeridos) if p.procesos_sugeridos else "Fabricación estándar",
            p.confianza,
            p.observaciones or p.que_estoy_viendo[:100],
        ]
        ws_bom.row_dimensions[r].height = 22
        is_zebra = idx % 2 == 0
        for c_idx, val in enumerate(row_vals, start=1):
            cell = ws_bom.cell(row=r, column=c_idx, value=val)
            cell.font = Font(name="Calibri", size=10, bold=(c_idx == 2))
            cell.border = _CELL_BORDER
            if is_zebra:
                cell.fill = _ZEBRA_FILL
            if c_idx in (1, 3, 4):
                cell.alignment = Alignment(horizontal="center", vertical="center")
            elif c_idx in (8, 9, 10, 11, 12, 13, 14, 15, 17):
                cell.alignment = Alignment(horizontal="right", vertical="center")
            else:
                cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=(c_idx in (16, 18)))

            if c_idx == 4:
                cell.number_format = "#,##0"
            elif c_idx in (8, 9, 10, 11) and isinstance(val, (int, float)):
                cell.number_format = "#,##0.0"
            elif c_idx in (12, 13, 14, 15):
                cell.number_format = "#,##0.00"
            elif c_idx == 17:
                cell.number_format = "0%"

    # Fila de Totales con fórmulas vivas
    tot_r = header_row + len(layout.piezas) + 1
    ws_bom.row_dimensions[tot_r].height = 24
    ws_bom.cell(row=tot_r, column=1, value="TOTAL")
    ws_bom.cell(row=tot_r, column=2, value=f"{len(layout.piezas)} referencias únicas")
    ws_bom.cell(row=tot_r, column=4, value=f"=SUM(D5:D{tot_r - 1})")
    ws_bom.cell(row=tot_r, column=13, value=f"=SUM(M5:M{tot_r - 1})")
    ws_bom.cell(row=tot_r, column=14, value=f"=SUM(N5:N{tot_r - 1})")
    ws_bom.cell(row=tot_r, column=15, value=f"=SUM(O5:O{tot_r - 1})")
    for c_idx in range(1, 19):
        c = ws_bom.cell(row=tot_r, column=c_idx)
        c.font = Font(name="Calibri", size=10, bold=True, color="1B2A4A")
        c.fill = _TOTAL_FILL
        c.border = _TOTAL_BORDER
        if c_idx == 4:
            c.number_format = "#,##0"
            c.alignment = Alignment(horizontal="center", vertical="center")
        elif c_idx in (13, 14, 15):
            c.number_format = "#,##0.00"
            c.alignment = Alignment(horizontal="right", vertical="center")

    ws_bom.auto_filter.ref = f"A4:R{tot_r - 1}"
    _auto_fit_columns(ws_bom)

    # ==================================================================
    # HOJA 3: UBICACIONES 3D DE INSTANCIAS EN EL ASSEMBLY
    # ==================================================================
    if layout.instancias:
        ws_pos = wb.create_sheet("Ubicaciones_3D")
        ws_pos.freeze_panes = "A4"

        ws_pos.merge_cells("A1:N1")
        pt = ws_pos["A1"]
        pt.value = f"MAPA DE UBICACIONES 3D DEL ENSAMBLAJE ({len(layout.instancias)} INSTANCIAS)"
        pt.font = Font(name="Calibri", size=12, bold=True, color="FFFFFF")
        pt.fill = _NAVY_FILL
        pt.alignment = Alignment(horizontal="left", vertical="center", indent=1)
        ws_pos.row_dimensions[1].height = 26

        pos_headers = [
            "ID Instancia",
            "Nombre Pieza",
            "Marca",
            "Zona / Eje",
            "X Inicio (mm)",
            "Y Inicio (mm)",
            "Z Inicio (mm)",
            "X Fin (mm)",
            "Y Fin (mm)",
            "Z Fin (mm)",
            "Rotación (rx,ry,rz°)",
            "Longitud (mm)",
            "Modo Ubicación",
            "Confianza",
        ]
        ws_pos.row_dimensions[3].height = 24
        for c_idx, h_text in enumerate(pos_headers, start=1):
            c = ws_pos.cell(row=3, column=c_idx, value=h_text)
            c.font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
            c.fill = _NAVY_FILL
            c.alignment = Alignment(horizontal="center", vertical="center")
            c.border = _CELL_BORDER

        for idx, ins in enumerate(layout.instancias, start=1):
            r = 3 + idx
            p1 = ins.posicion_mm or [0.0, 0.0, 0.0]
            p2 = ins.punto_fin_mm
            rot = ins.rotacion_deg or [0.0, 0.0, 0.0]
            vals = [
                ins.instance_id,
                ins.nombre_pieza,
                ins.marca_cliente or "—",
                ins.zona_o_eje,
                p1[0],
                p1[1],
                p1[2],
                p2[0] if p2 else None,
                p2[1] if p2 else None,
                p2[2] if p2 else None,
                f"({rot[0]:g}, {rot[1]:g}, {rot[2]:g})",
                ins.longitud_mm,
                ins.modo_ubicacion,
                ins.confianza,
            ]
            ws_pos.row_dimensions[r].height = 20
            for c_idx, v in enumerate(vals, start=1):
                cell = ws_pos.cell(row=r, column=c_idx, value=v)
                cell.font = Font(name="Calibri", size=9.5)
                cell.border = _CELL_BORDER
                if idx % 2 == 0:
                    cell.fill = _ZEBRA_FILL
                if c_idx in (5, 6, 7, 8, 9, 10, 12) and isinstance(v, (int, float)):
                    cell.number_format = "#,##0.0"
                    cell.alignment = Alignment(horizontal="right", vertical="center")
                elif c_idx == 14:
                    cell.number_format = "0%"
                    cell.alignment = Alignment(horizontal="right", vertical="center")
                elif c_idx in (1, 3, 11, 13):
                    cell.alignment = Alignment(horizontal="center", vertical="center")

        ws_pos.auto_filter.ref = f"A3:N{3 + len(layout.instancias)}"
        _auto_fit_columns(ws_pos)

    wb.save(str(out_xlsx))
    return out_xlsx
