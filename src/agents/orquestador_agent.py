from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from ..config import settings
from ..models.evidencia import EvidenciaResult
from ..models.model_spec import (
    EspecificacionMaterial,
    EstrategiaConstruccion,
    ModelSpec,
)
from ..models.percepcion import PercepcionResult
from .analista_agent import AnalistaAgent
from .base_agent import BaseAgent
from .cad_pipeline_v4 import CadPipelineV4Agent
from .descomponedor_agent import DescomponedorAgent
from .ensamblador_agent import EnsambladorAgent
from .interprete_agent import Interprete3DAgent
from .percepcion_agent import PercepcionAgent
from .solidcraft_agent import SolidCraftDirectAgent
from .visual_cad_designer import VisualCadDesignerAgent


class ActionCancelledError(RuntimeError):
    """Se lanza cuando el usuario cancela explícitamente una acción en curso."""
from ..exporters.excel_bom import generate_job_excel_bom


@dataclass
class JobResult:
    job_id: str
    job_dir: Path
    input_file: Path
    evidencia: EvidenciaResult
    percepcion: Optional[PercepcionResult]
    model_spec: ModelSpec
    resumen_interpretacion_path: Path


class OrquestadorAgent(BaseAgent):
    """Agente Orquestador: coordina las pasadas aisladas de los agentes y mantiene el estado en disco."""

    def __init__(self, work_base_dir: Optional[Path | str] = None, prompt_file: Optional[Path] = None, work_base: Optional[Path | str] = None):
        prompt_path = prompt_file or (Path(__file__).resolve().parent.parent.parent / "agents" / "1_orquestador.md")
        chosen_base = work_base_dir or work_base or settings.work_dir
        self.work_base = Path(chosen_base)
        self.work_base.mkdir(parents=True, exist_ok=True)
        super().__init__(prompt_path, self.work_base)

    def _build_pdf_multipage_subjobs(
        self,
        job_dir: Path,
        job_id: str,
        dest_input: Path,
        evidencia: EvidenciaResult,
        user_specs: str,
        page_entries: list[dict],
        interprete: Interprete3DAgent,
    ) -> Optional[ModelSpec]:
        """Crea sub-jobs por página para PDFs multi-pieza, reutilizable por indexador local o cloud."""
        max_page = max(len(evidencia.paginas_renderizadas or []), evidencia.total_paginas)
        componentes_meta = []
        for idx_p, page_info in enumerate(page_entries, 1):
            page_no = int(page_info.get("pagina") or idx_p)
            if page_no < 1 or page_no > max_page:
                continue
            raw_name = str(page_info.get("nombre_pieza") or f"pagina_{page_no}")
            safe_name = re.sub(r"[^\w\-]+", "_", raw_name.strip()).strip("_")[:32] or f"p{page_no}"
            sub_job_id = f"{job_id}__p{idx_p:02d}_{safe_name}"
            sub_dir = self.work_base / sub_job_id
            sub_dir.mkdir(parents=True, exist_ok=True)
            (sub_dir / "inputs").mkdir(exist_ok=True)
            shutil.copy2(dest_input, sub_dir / "inputs" / dest_input.name)
            (sub_dir / "evidencia.json").write_text(evidencia.model_dump_json(indent=2), encoding="utf-8")

            use_legacy_vcd = bool(
                (settings.hybrid_local_enabled and settings.local_3d_cad_enabled)
                or settings.active_model_choice.startswith("ollama:")
            )
            if use_legacy_vcd:
                sub_designer = VisualCadDesignerAgent(job_dir=sub_dir)
                _, sub_spec, _ = sub_designer.run(
                    input_file=dest_input,
                    evidencia=evidencia,
                    user_specs=user_specs,
                    job_id=sub_job_id,
                    target_page=page_no,
                    pre_hint_complexity=page_info.get("pre_hint_complexity"),
                )
            else:
                sub_designer = SolidCraftDirectAgent(job_dir=sub_dir)
                _, sub_spec, _ = sub_designer.run(
                    input_file=dest_input,
                    evidencia=evidencia,
                    user_specs=user_specs,
                    job_id=sub_job_id,
                    target_page=page_no,
                )
            componentes_meta.append({
                "sub_job_id": sub_job_id,
                "numero": idx_p,
                "nombre": sub_spec.nombre_pieza,
                "nombre_base": sub_spec.nombre_pieza,
                "marca_cliente": None,
                "cantidad": 1,
                "material": sub_spec.material.nombre,
                "espesor_mm": sub_spec.material.espesor if isinstance(sub_spec.material.espesor, (int, float)) else None,
                "peso_total_kg": None,
                "familia_pieza": sub_spec.estrategia.familia_pieza,
                "subtipo_pieza": sub_spec.estrategia.subtipo_pieza,
                "que_estoy_viendo": sub_spec.estrategia.que_estoy_viendo,
                "spec": sub_spec.model_dump(),
            })

        if len(componentes_meta) < 2:
            return None

        (job_dir / "componentes_conjunto.json").write_text(
            json.dumps(componentes_meta, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        origins = {((c.get("spec") or {}).get("origen_interpretacion") or "ia_multimodal") for c in componentes_meta}
        parent_origin = "ia_local_ollama" if origins == {"ia_local_ollama"} else "ia_multimodal"
        model_spec = ModelSpec(
            job_id=job_id,
            nombre_pieza=f"Conjunto Multi-Página ({len(componentes_meta)} piezas)",
            unidades="mm",
            estrategia=EstrategiaConstruccion(
                que_estoy_viendo=f"Documento PDF multi-página con {len(componentes_meta)} piezas independientes.",
                familia_pieza=componentes_meta[0]["familia_pieza"],
                subtipo_pieza="conjunto_multipieza",
                enfoque_modelado="conjunto_multipagina_pdf",
            ),
            material=EspecificacionMaterial(tipo=componentes_meta[0]["familia_pieza"], nombre="Varios", espesor=0.0),
            parametros={},
            operaciones=[],
            resumen_para_usuario=f"Se identificaron {len(componentes_meta)} piezas independientes por página en '{dest_input.name}'.",
            origen_interpretacion=parent_origin,
        )
        (job_dir / "model_spec.json").write_text(model_spec.model_dump_json(indent=2), encoding="utf-8")
        (job_dir / "resumen_interpretacion.md").write_text(
            interprete._generar_resumen_markdown(model_spec), encoding="utf-8"
        )
        return model_spec

    def process_file(
        self,
        file_path: str | Path,
        user_specs: str = "",
        job_id: Optional[str] = None,
        progress_callback: Optional[Callable[[str, str], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> JobResult:
        """Procesa un archivo de plano de forma independiente a través de los agentes de la Capa B."""
        def _checkpoint(stage: str, detail: str = "") -> None:
            if cancel_check is not None and cancel_check():
                raise ActionCancelledError("Acción cancelada por el usuario.")
            if progress_callback is not None:
                progress_callback(stage, detail)

        src_file = Path(file_path).resolve()
        if not src_file.exists():
            raise FileNotFoundError(f"El archivo especificado no existe: {src_file}")

        # Crear carpeta de trabajo aislada para este job
        if not job_id:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            job_id = f"{timestamp}_{src_file.stem}"

        job_dir = self.work_base / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        inputs_dir = job_dir / "inputs"
        inputs_dir.mkdir(parents=True, exist_ok=True)

        # Copiar archivo de entrada sólo si no está ya en el directorio destino
        dest_input = inputs_dir / src_file.name
        if src_file.resolve() != dest_input.resolve():
            shutil.copy2(src_file, dest_input)

        if user_specs:
            (job_dir / "especificaciones.txt").write_text(user_specs, encoding="utf-8")

        # ------------------------------------------------------------------
        # Paso 1: Agente Analista (Extracción Numérica, Vectorial y Visual)
        # ------------------------------------------------------------------
        _checkpoint("Extracción de datos y segmentación visual", dest_input.name)
        analista = AnalistaAgent(job_dir=job_dir)
        evidencia, rendered_png = analista.run(dest_input, job_id=job_id)

        suffix_low = dest_input.suffix.lower()
        interprete = Interprete3DAgent(job_dir=job_dir)

        # ------------------------------------------------------------------
        # Ruta A: PDF e Imágenes -> Pipeline Semántico v4 (Foja Cero: 3 etapas)
        # ------------------------------------------------------------------
        if suffix_low in (".pdf", ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"):
            pipeline_v4 = CadPipelineV4Agent(job_dir=job_dir)
            percepcion, model_spec, _ = pipeline_v4.run(
                input_file=dest_input,
                evidencia=evidencia,
                user_specs=user_specs,
                job_id=job_id,
                progress_callback=_checkpoint,
                cancel_check=cancel_check,
            )

            if model_spec.origen_interpretacion != "error_sin_ia":
                _checkpoint("Generación de model_spec.json y tabla BOM", dest_input.name)
                try:
                    generate_job_excel_bom(job_dir)
                except Exception:
                    pass

            return JobResult(
                job_id=job_id,
                job_dir=job_dir,
                input_file=dest_input,
                evidencia=evidencia,
                percepcion=percepcion,
                model_spec=model_spec,
                resumen_interpretacion_path=job_dir / "resumen_interpretacion.md",
            )

        # ------------------------------------------------------------------
        # Ruta B: DXF y DWG -> Pipeline existente sin modificaciones
        # ------------------------------------------------------------------
        _checkpoint("Percepción geométrica DXF/DWG y descomposición", dest_input.name)
        percepcion: Optional[PercepcionResult] = None
        percepcion_agent = PercepcionAgent(job_dir=job_dir)

        if rendered_png and rendered_png.exists():
            percepcion = percepcion_agent.run(rendered_png, job_id=job_id)

        # ------------------------------------------------------------------
        # Paso 2.5: Agente Descomponedor + Ensamblador 3D Multi-Pieza (DXF/DWG)
        # ------------------------------------------------------------------
        descomponedor = DescomponedorAgent()
        elementos_conjunto = descomponedor.decompose(evidencia, percepcion, user_specs)
        if len(elementos_conjunto) >= 2:
            import json as _json

            proj_summary = descomponedor.enrich_with_free_ai(elementos_conjunto, dest_input.name)
            ensamblador = EnsambladorAgent()
            assembly_layout, elementos_finales = ensamblador.build_layout(
                job_id=job_id,
                archivo_origen=dest_input.name,
                evidencia=evidencia,
                elementos_base=elementos_conjunto,
                percepcion=percepcion,
                user_specs=user_specs,
                project_summary=proj_summary,
                job_dir=job_dir,
            )

            (job_dir / "assembly_layout.json").write_text(
                assembly_layout.model_dump_json(indent=2),
                encoding="utf-8",
            )

            componentes_meta = []
            for idx_el, (elem, p_cat) in enumerate(zip(elementos_finales, assembly_layout.piezas), 1):
                sub_job_id = p_cat.sub_job_id
                sub_dir = self.work_base / sub_job_id
                sub_dir.mkdir(parents=True, exist_ok=True)
                sub_spec = descomponedor.build_component_model_spec(sub_job_id, elem)
                (sub_dir / "model_spec.json").write_text(sub_spec.model_dump_json(indent=2), encoding="utf-8")
                (sub_dir / "evidencia.json").write_text(evidencia.model_dump_json(indent=2), encoding="utf-8")
                sub_md = interprete._generar_resumen_markdown(sub_spec)
                (sub_dir / "resumen_interpretacion.md").write_text(sub_md, encoding="utf-8")
                componentes_meta.append({
                    "sub_job_id": sub_job_id,
                    "numero": idx_el,
                    "nombre": p_cat.nombre_con_cantidad,
                    "nombre_base": p_cat.nombre_base,
                    "marca_cliente": p_cat.marca_cliente,
                    "cantidad": p_cat.cantidad,
                    "material": p_cat.material,
                    "espesor_mm": p_cat.espesor_mm,
                    "peso_total_kg": p_cat.peso_total_kg,
                    "familia_pieza": elem.familia_pieza,
                    "subtipo_pieza": elem.subtipo_pieza,
                    "que_estoy_viendo": elem.que_estoy_viendo,
                    "spec": sub_spec.model_dump(),
                })

            (job_dir / "componentes_conjunto.json").write_text(
                _json.dumps(componentes_meta, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            model_spec = descomponedor.build_parent_project_spec(
                job_id=job_id,
                archivo_origen=dest_input.name,
                elementos=elementos_finales,
                project_summary=proj_summary,
                assembly_layout=assembly_layout,
            )
            (job_dir / "model_spec.json").write_text(model_spec.model_dump_json(indent=2), encoding="utf-8")
            resumen_md = interprete._generar_resumen_markdown(model_spec)
            (job_dir / "resumen_interpretacion.md").write_text(resumen_md, encoding="utf-8")
        else:
            # ------------------------------------------------------------------
            # Paso 3: Pieza única DXF/DWG -> Diseñador CAD Visual Universal (CadProgram -> SolidCraft)
            #         En modo offline explícito ('deterministic:local'), usa respaldo geométrico genérico.
            # ------------------------------------------------------------------
            if settings.active_model_choice != "deterministic:local":
                _checkpoint("Diseño CAD IR universal desde vectores DXF/DWG", dest_input.name)
                designer = VisualCadDesignerAgent(job_dir=job_dir)
                percepcion, model_spec, _ = designer.run(
                    input_file=dest_input,
                    evidencia=evidencia,
                    user_specs=user_specs,
                    job_id=job_id,
                )
            else:
                model_spec = interprete.run(
                    job_id=job_id,
                    evidencia=evidencia,
                    percepcion=percepcion,
                    user_specs=user_specs
                )

        # Generar tabla Excel BOM inicial (se actualizará con pesos CAD reales tras aprobar/modelar)
        try:
            generate_job_excel_bom(job_dir)
        except Exception:
            pass

        resumen_path = job_dir / "resumen_interpretacion.md"

        return JobResult(
            job_id=job_id,
            job_dir=job_dir,
            input_file=dest_input,
            evidencia=evidencia,
            percepcion=percepcion,
            model_spec=model_spec,
            resumen_interpretacion_path=resumen_path
        )
