from __future__ import annotations

import json
from pathlib import Path
import pytest

from src.agents.modelador_agent import ModeladorAgent
from src.agents.critico_agent import CriticoAgent
from src.agents.orquestador_agent import OrquestadorAgent
from src.config import settings


def _resolve_sample(root: Path, filename: str) -> Path:
    """Busca archivos de prueba en la raíz o en la carpeta 'archivos de prueba (...)'."""
    candidates = [
        root / filename,
        root / "archivos de prueba (no son para generar plantillas constructivas)" / filename,
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return candidates[-1]


def test_pipeline_4_archivos_raiz(tmp_path: Path, monkeypatch):
    from src.ai.quota_tracker import quota_tracker
    monkeypatch.setattr(settings, "active_model_choice", "deterministic:local")
    monkeypatch.setattr(quota_tracker, "sync_active_model", lambda **kw: None)
    root = Path(__file__).resolve().parent.parent
    orq = OrquestadorAgent(work_base_dir=tmp_path)
    modelador = ModeladorAgent(work_base=str(tmp_path))
    critico = CriticoAgent(work_base=str(tmp_path))

    # PDF e imágenes sin IA disponible: deben reportar error_sin_ia honesto y NUNCA compilar plantillas previas
    no_ai_cases = [
        ("p1_pdf", _resolve_sample(root, "feismo.com-planp-chapa-metalica-pr_92e8d7208e8cb23649bd4c60eb483f1a.pdf")),
        ("p2_jpg", _resolve_sample(root, "WhatsApp Image 2026-11-17 at 10.25.01.jpeg")),
        ("p3_cruz", _resolve_sample(root, "WhatsApp Image 2026-11-17 at 15.19.09.jpeg")),
    ]
    for job_id, fpath in no_ai_cases:
        assert fpath.exists(), f"No existe archivo de prueba: {fpath}"
        res = orq.process_file(fpath, job_id=job_id)
        assert (tmp_path / job_id / "model_spec.json").exists()
        assert res.model_spec.origen_interpretacion == "error_sin_ia"
        assert res.model_spec.parametros == {}
        comp = modelador.run(job_id)
        assert comp.success is False
        assert comp.errores

    # DXF sin IA tampoco usa plantillas específicas ni _compile_camados
    from src.compiler.model_compiler import ModelCompiler
    assert not hasattr(ModelCompiler, "_compile_camados")
    dxf_path = _resolve_sample(root, "camados.DXF")
    assert dxf_path.exists(), f"No existe archivo de prueba: {dxf_path}"
    res_dxf = orq.process_file(dxf_path, job_id="p4_dxf")
    assert (tmp_path / "p4_dxf" / "model_spec.json").exists()
    assert res_dxf.model_spec.estrategia.que_estoy_viendo != ""
    assert res_dxf.model_spec.estrategia.subtipo_pieza != "chapa_plegada_nervada_contorno"
    assert res_dxf.model_spec.nombre_pieza != "Panel de chapa plegada binervada (camados)"
    comp_dxf = modelador.run("p4_dxf")
    assert comp_dxf.success
    crit_dxf = critico.run("p4_dxf")
    assert crit_dxf["aprobado"] is True


def test_universal_cad_ir_and_critico_metrology_loop(tmp_path: Path, monkeypatch):
    """
    Verifica compilación de un programa CAD IR parametrizado y detección/reparación
    metrológica universal mediante `verificacion_esperada` en CriticoAgent.
    """
    from src.models.cad_ir import CadProgram, CadStep, ExpectedVerification
    from src.models.model_spec import (
        EspecificacionMaterial,
        EstrategiaConstruccion,
        ModelSpec,
        OrigenDato,
        ParametroNombrado,
    )

    from src.ai.quota_tracker import quota_tracker
    monkeypatch.setattr(settings, "active_model_choice", "deterministic:local")
    monkeypatch.setattr(quota_tracker, "sync_active_model", lambda **kw: None)
    job_dir = tmp_path / "job_ir_loop"
    job_dir.mkdir(parents=True, exist_ok=True)

    spec = ModelSpec(
        job_id="job_ir_loop",
        nombre_pieza="Escuadra L parametrica universal",
        unidades="mm",
        estrategia=EstrategiaConstruccion(
            que_estoy_viendo="Perfil angular en L de chapa metálica doblada",
            familia_pieza="chapa_metalica",
            subtipo_pieza="escuadra_l",
            enfoque_modelado="ir_composicional_universal",
        ),
        material=EspecificacionMaterial(tipo="chapa_metalica", nombre="Acero", espesor="T"),
        parametros={
            "L": ParametroNombrado(nombre="L", valor=100.0, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95),
            "W": ParametroNombrado(nombre="W", valor=60.0, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95),
            "H": ParametroNombrado(nombre="H", valor=40.0, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95),
            "T": ParametroNombrado(nombre="T", valor=2.5, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95),
        },
        cad_program=CadProgram(steps=[
            CadStep(id="s1", op="sheet_rules", params={"thickness": "T", "k_factor": 0.44, "bend_radius": "T"}),
            CadStep(
                id="s2",
                op="sheet_contour",
                params={
                    "plane": "YZ",
                    "points": [[0.0, "H"], [0.0, 0.0], ["W", 0.0]],
                    "distance": "L",
                    "dimension_reference": "outer",
                },
            ),
            CadStep(id="s3", op="sheet_flat_pattern", params={}),
        ]),
        verificacion_esperada=ExpectedVerification(
            bbox_mm=[100.0, 60.0, 40.0],
            is_sheet_metal=True,
            expected_holes_count=0,
        ),
        origen_interpretacion="ia_multimodal",
    )
    (job_dir / "model_spec.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")

    modelador = ModeladorAgent(work_base=str(tmp_path))
    critico = CriticoAgent(work_base=str(tmp_path))

    comp1 = modelador.run("job_ir_loop")
    assert comp1.success, f"Error compilando IR L-bracket: {comp1.errores}"
    inf_ok = critico.run("job_ir_loop", iteration=1)
    assert inf_ok["aprobado"] is True, f"Discrepancias inesperadas: {inf_ok['discrepancias']}"

    # Introducir expectativa de longitud distinta (L esperado = 130.0 vs parámetro actual 100.0)
    spec.verificacion_esperada.bbox_mm = [130.0, 60.0, 40.0]
    (job_dir / "model_spec.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")
    inf_bad = critico.run("job_ir_loop", iteration=2)
    assert inf_bad["aprobado"] is False
    assert any(d.get("tipo") == "dimension" for d in inf_bad["discrepancias"])

    # Corregir el parámetro L -> 130.0 y verificar que Crítico aprueba tras recompilar
    spec.parametros["L"].valor = 130.0
    (job_dir / "model_spec.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")
    comp2 = modelador.run("job_ir_loop")
    assert comp2.success
    inf_fixed = critico.run("job_ir_loop", iteration=3)
    assert inf_fixed["aprobado"] is True


def test_multi_domain_context_and_compilation(tmp_path: Path, monkeypatch):
    """Verifica interpretación contextual y compilación para canal estructural, tubería, plástico con fillets y madera."""
    from src.ai.quota_tracker import quota_tracker
    monkeypatch.setattr(settings, "active_model_choice", "deterministic:local")
    monkeypatch.setattr(quota_tracker, "sync_active_model", lambda **kw: None)
    root = Path(__file__).resolve().parent.parent
    sample_dxf = root / "samples" / "brida.dxf"
    orq = OrquestadorAgent(work_base_dir=tmp_path)
    modelador = ModeladorAgent(work_base=str(tmp_path))

    casos_dominio = [
        ("job_canal", "Perfil canal estructural en C PFC 100x50", "perfil_estructural", "frame.member"),
        ("job_tubo", "Tubo doblado conducto OD 25x2", "tuberia_conducto", "solid.pipe"),
        ("job_plastico", "Carcasa de plastico inyectado con muchos fillet y vaciado", "plastico_moldeado", "solid.shell"),
        ("job_madera", "Tablero de madera MDF 18mm con rebaje y tarugo", "madera_carpinteria", "solid.hole"),
    ]

    for job_id, specs_txt, expected_family, expected_cmd in casos_dominio:
        res = orq.process_file(sample_dxf, user_specs=specs_txt, job_id=job_id)
        assert res.model_spec.estrategia.familia_pieza == expected_family
        assert res.model_spec.estrategia.que_estoy_viendo != ""

        comp = modelador.run(job_id)
        assert comp.success, f"Falló compilación de {job_id}: {comp.errores}"
        cmds_used = [c["command"] for c in comp.llamadas_mcp]
        assert expected_cmd in cmds_used


def test_universal_cad_ir_dxf_on_demand_and_sync_step(tmp_path: Path):
    """
    Verifica que un programa CAD IR de chapa con múltiples aristas y perforaciones
    se compila a STEP/STL/.sc (sin generar DXF innecesariamente al aprobar) y
    habilita exportación DXF bajo demanda + sync-step vía endpoints web.
    """
    from src.models.cad_ir import CadProgram, CadStep, EdgeSelector, ExpectedVerification
    from src.models.model_spec import (
        EspecificacionMaterial,
        EstrategiaConstruccion,
        ModelSpec,
        OrigenDato,
        ParametroNombrado,
    )

    job_dir = tmp_path / "job_ir_web"
    job_dir.mkdir(parents=True, exist_ok=True)

    spec = ModelSpec(
        job_id="job_ir_web",
        nombre_pieza="Bandeja universal IR",
        unidades="mm",
        estrategia=EstrategiaConstruccion(
            que_estoy_viendo="Bandeja de chapa plegada con alas laterales y perforaciones",
            familia_pieza="chapa_metalica",
            subtipo_pieza="bandeja_alas",
            enfoque_modelado="ir_composicional_universal",
        ),
        material=EspecificacionMaterial(tipo="chapa_metalica", nombre="Acero", espesor="T"),
        parametros={
            "L": ParametroNombrado(nombre="L", valor=120.0, unidad="mm", origen=OrigenDato.VISION, confianza=0.95),
            "W": ParametroNombrado(nombre="W", valor=80.0, unidad="mm", origen=OrigenDato.VISION, confianza=0.95),
            "H": ParametroNombrado(nombre="H", valor=25.0, unidad="mm", origen=OrigenDato.VISION, confianza=0.95),
            "T": ParametroNombrado(nombre="T", valor=2.0, unidad="mm", origen=OrigenDato.VISION, confianza=0.95),
        },
        cad_program=CadProgram(steps=[
            CadStep(id="s1", op="sheet_rules", params={"thickness": "T", "k_factor": 0.44, "bend_radius": 1.5}),
            CadStep(
                id="s2",
                op="sheet_base",
                params={
                    "plane": "XY",
                    "rect": {"p0": ["-L/2", "-W/2"], "p1": ["L/2", "W/2"]},
                    "holes": [{"center": [-35.0, 0.0], "diameter": 8.0}, {"center": [35.0, 0.0], "diameter": 8.0}],
                },
            ),
            CadStep(
                id="s3",
                op="sheet_edge_flange",
                params={
                    "edge_selector": [
                        EdgeSelector(axis="X", at_y="min", at_z="max").model_dump(),
                        EdgeSelector(axis="X", at_y="max", at_z="max").model_dump(),
                    ],
                    "height": "H",
                    "angle": 90.0,
                    "position": "inside",
                },
            ),
            CadStep(id="s4", op="sheet_flat_pattern", params={}),
        ]),
        verificacion_esperada=ExpectedVerification(
            bbox_mm=[120.0, 80.0, 25.0],
            is_sheet_metal=True,
            expected_holes_count=2,
        ),
        origen_interpretacion="ia_multimodal",
    )
    (job_dir / "model_spec.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")

    modelador = ModeladorAgent(work_base=str(tmp_path), engine="solidcraft")
    comp = modelador.run("job_ir_web")
    assert comp.success, f"Error compilando IR web: {comp.errores}"

    # Al entregar el modelo 3D solo se generan STEP, STL y el archivo base .sc (NO el .dxf)
    dxf_file = job_dir / "cad" / "job_ir_web.dxf"
    sc_file = job_dir / "cad" / "job_ir_web.sc"
    assert not dxf_file.exists()
    assert sc_file.exists()

    import src.web.app as web_app
    from fastapi.testclient import TestClient

    orig_work_dir = web_app.WORK_DIR
    try:
        web_app.WORK_DIR = tmp_path
        client = TestClient(web_app.app)

        r_job = client.get("/api/jobs/job_ir_web")
        assert r_job.status_code == 200
        jdata = r_job.json()
        assert jdata.get("step_url") is not None
        assert jdata.get("stl_url") is not None
        assert jdata.get("sc_path") == str(sc_file.resolve())
        assert jdata.get("dxf_url") == "/api/jobs/job_ir_web/dxf"

        r_dxf = client.get("/api/jobs/job_ir_web/dxf")
        assert r_dxf.status_code == 200
        assert dxf_file.exists() and dxf_file.stat().st_size > 100

        r_sync = client.post("/api/jobs/job_ir_web/sync-step")
        assert r_sync.status_code == 200
        assert r_sync.json().get("step_exists") is True
    finally:
        web_app.WORK_DIR = orig_work_dir


def test_autonomous_multipart_decomposition_and_3d_kit(tmp_path):
    """
    Verifica que cuando un archivo contiene múltiples piezas constructivas (placas,
    perfiles estructurales, peldaño plegado y perno de anclaje), DescomponedorAgent
    identifica cada pieza de forma 100% autónoma sin ningún dato hardcodeado y
    ModeladorAgent compila tanto cada sub-pieza individual como el kit 3D multi-pieza.
    """
    from src.agents.descomponedor_agent import DescomponedorAgent
    from src.agents.modelador_agent import ModeladorAgent
    from src.models.evidencia import (
        EvidenciaResult,
        Punto3D,
        ResumenCuantitativo,
        TextoEvidencia,
    )

    def _t(txt: str, capa: str = "Texto", orig: str = "dwg_text") -> TextoEvidencia:
        return TextoEvidencia(
            texto=txt,
            posicion=Punto3D(x=0.0, y=0.0, z=0.0),
            capa=capa,
            origen_extraccion=orig,
        )

    ev = EvidenciaResult(
        job_id="job_multipart",
        archivo_origen="proyecto_multipieza.dwg",
        tipo_archivo="dwg",
        capas_encontradas=["Cotas", "Estructuras", "Texto", "Corte"],
        resumen=ResumenCuantitativo(
            total_lineas=420,
            total_arcos=18,
            total_circulos=32,
            total_textos=18,
        ),
        textos=[
            _t("PLACA DE ANCLAJE", "Texto"),
            _t("170", "Cotas", "dwg_dimension"),
            _t("40", "Cotas", "dwg_dimension"),
            _t("#250x250x10", "Texto"),
            _t("4 TALADROS D.18", "Texto"),
            _t("---", "0"),
            _t("PERFIL UPN-220", "Estructuras"),
            _t("4970", "Cotas", "dwg_dimension"),
            _t("---", "0"),
            _t("PERFIL L-70x6", "Estructuras"),
            _t("1300", "Cotas", "dwg_dimension"),
            _t("---", "0"),
            _t("DETALLE PELDAÑO", "Texto"),
            _t("270", "Cotas", "dwg_dimension"),
            _t("1000", "Cotas", "dwg_dimension"),
            _t("CHAPA LAGRIMADA e=6mm", "Texto"),
            _t("TALADRO D.13", "Texto"),
            _t("---", "0"),
            _t("PERNO DE ANCLAJE", "Texto"),
            _t("300", "Cotas", "dwg_dimension"),
            _t("ACERO CORRUGADO D.16", "Texto"),
            _t("100", "Cotas", "dwg_dimension"),
        ],
    )

    descomponedor = DescomponedorAgent()
    elementos = descomponedor.decompose(ev)
    assert len(elementos) == 5

    modelador = ModeladorAgent(work_base=str(tmp_path))
    for idx, elem in enumerate(elementos, 1):
        sub_job_id = f"job_multipart__p{idx:02d}_{elem.codigo}"
        sub_dir = tmp_path / sub_job_id
        sub_dir.mkdir(parents=True, exist_ok=True)
        sub_spec = descomponedor.build_component_model_spec(sub_job_id, elem)
        (sub_dir / "model_spec.json").write_text(sub_spec.model_dump_json(indent=2), encoding="utf-8")
        res = modelador.run(sub_job_id)
        assert res.success, f"Error compilando sub-pieza {sub_job_id}: {res.errores}"

    kit_dir = tmp_path / "job_multipart"
    kit_dir.mkdir(parents=True, exist_ok=True)
    kit_spec = descomponedor.build_parent_project_spec(
        "job_multipart",
        "proyecto_multipieza.dwg",
        elementos,
        "Conjunto estructural multi-pieza de prueba",
    )
    (kit_dir / "model_spec.json").write_text(kit_spec.model_dump_json(indent=2), encoding="utf-8")
    kit_res = modelador.run("job_multipart")
    assert kit_res.success, f"Error compilando kit 3D multi-pieza: {kit_res.errores}"
    assert kit_res.medidas.get("body_count", 0) >= 5

