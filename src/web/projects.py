"""
Gestión de Proyectos para Gravity v3.

Agrupa cargas en proyectos lógicos persistidos en `work/projects_index.json`:
- 1 archivo con 1 pieza → 1 proyecto (`PRJ-001` / `Proyecto 001`)
- N archivos cargados en una sola tanda (ej. 20 piezas) → 1 proyecto
- 1 archivo multi-pieza descompuesto en sub-jobs (`<job>__p01_...`) → 1 proyecto

Mantiene compatibilidad total con carpetas legacy existentes en `work/` mediante
sincronización automática que excluye sub-piezas de conjuntos del listado raíz.
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger("gravity.projects")

INDEX_FILENAME = "projects_index.json"
_SUBJOB_PATTERN = re.compile(r"^(.+)__p\d+_")
_STORE_LOCK = threading.RLock()


class ProjectStore:
    """Índice persistente de proyectos sobre un directorio `work/`."""

    def __init__(self, work_dir: Path):
        self.work_dir = Path(work_dir)
        self.index_path = self.work_dir / INDEX_FILENAME

    # ------------------------------------------------------------------ #
    # Lectura / escritura del índice
    # ------------------------------------------------------------------ #

    def _load_raw(self) -> dict[str, Any]:
        if self.index_path.exists():
            try:
                data = json.loads(self.index_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("projects"), list):
                    data.setdefault("next_seq", len(data["projects"]) + 1)
                    return data
            except Exception as e:
                logger.warning(f"No se pudo leer {self.index_path}, reconstruyendo índice: {e}")
        return {"next_seq": 1, "projects": []}

    def _save_raw(self, data: dict[str, Any]) -> None:
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.index_path.write_text(
            json.dumps(data, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def _allocate_identity(self, data: dict[str, Any]) -> tuple[str, str]:
        existing_ids = {p.get("project_id") for p in data["projects"]}
        seq = max(int(data.get("next_seq", 1)), 1)
        while f"PRJ-{seq:03d}" in existing_ids:
            seq += 1
        data["next_seq"] = seq + 1
        return f"PRJ-{seq:03d}", f"Proyecto {seq:03d}"

    # ------------------------------------------------------------------ #
    # Descubrimiento de sub-jobs en disco
    # ------------------------------------------------------------------ #

    def discover_subjob_map(self) -> dict[str, str]:
        """
        Retorna `{sub_job_id: parent_job_id}` para todos los sub-jobs que
        pertenecen a un conjunto multi-pieza en `work_dir`.
        """
        sub_to_parent: dict[str, str] = {}
        if not self.work_dir.exists():
            return sub_to_parent

        dir_names = {d.name for d in self.work_dir.iterdir() if d.is_dir()}

        # 1) Fuente autoritativa: componentes_conjunto.json en cada carpeta padre
        for d_name in dir_names:
            comp_file = self.work_dir / d_name / "componentes_conjunto.json"
            if comp_file.exists():
                try:
                    items = json.loads(comp_file.read_text(encoding="utf-8"))
                    if isinstance(items, list):
                        for item in items:
                            if isinstance(item, dict) and item.get("sub_job_id"):
                                sub_id = str(item["sub_job_id"])
                                if sub_id != d_name:
                                    sub_to_parent[sub_id] = d_name
                except Exception:
                    pass

        # 2) Respaldo por convención de nombres `<parent_job_id>__pNN_...`
        for d_name in dir_names:
            if d_name in sub_to_parent:
                continue
            m = _SUBJOB_PATTERN.match(d_name)
            if m and m.group(1) in dir_names:
                sub_to_parent[d_name] = m.group(1)

        return sub_to_parent

    def get_subjobs_for_job(self, job_id: str) -> list[str]:
        """Devuelve todos los `sub_job_id` que pertenecen a `job_id`."""
        sub_map = self.discover_subjob_map()
        return sorted(sub_id for sub_id, parent in sub_map.items() if parent == job_id)

    # ------------------------------------------------------------------ #
    # Sincronización con carpetas en disco
    # ------------------------------------------------------------------ #

    def sync_with_disk(self, exclude_job_ids: Optional[set[str]] = None) -> dict[str, Any]:
        """
        Sincroniza el índice con las carpetas reales de `work_dir`:
        - Elimina referencias a jobs que ya no existen en disco.
        - Limpia proyectos vacíos que ya habían tenido jobs (o pendientes vencidos > 1 h).
        - Registra automáticamente carpetas top-level huérfanas como proyectos genéricos,
          sin crear proyectos independientes para sub-piezas (`__pNN_`).
        """
        data = self._load_raw()
        changed = False
        now = time.time()
        excluded = set(exclude_job_ids or ())

        existing_dirs: dict[str, Path] = {}
        if self.work_dir.exists():
            for d in self.work_dir.iterdir():
                if d.is_dir():
                    existing_dirs[d.name] = d

        sub_to_parent = self.discover_subjob_map()
        sub_job_ids = set(sub_to_parent.keys())

        # Limpiar job_ids inexistentes o que sean sub-jobs
        cleaned_projects: list[dict[str, Any]] = []
        registered_jobs: set[str] = set()
        for proj in data["projects"]:
            raw_jobs = [str(j) for j in proj.get("job_ids", [])]
            valid_jobs: list[str] = []
            seen_local: set[str] = set()
            for jid in raw_jobs:
                if jid in existing_dirs and jid not in sub_job_ids and jid not in seen_local:
                    valid_jobs.append(jid)
                    seen_local.add(jid)
            if valid_jobs != raw_jobs:
                proj["job_ids"] = valid_jobs
                changed = True

            is_pending = bool(proj.get("pending")) and (now - float(proj.get("created_at", 0))) < 3600
            if not valid_jobs and not is_pending:
                changed = True
                continue

            if valid_jobs and proj.get("pending"):
                proj["pending"] = False
                changed = True

            registered_jobs.update(valid_jobs)
            cleaned_projects.append(proj)

        if len(cleaned_projects) != len(data["projects"]):
            data["projects"] = cleaned_projects
            changed = True

        # Descubrir carpetas top-level aún no asociadas a ningún proyecto
        unassigned = [
            d for name, d in existing_dirs.items()
            if name not in registered_jobs and name not in sub_job_ids and name not in excluded
        ]
        # Orden cronológico ascendente para asignar PRJ-001 al más antiguo de forma estable
        unassigned.sort(key=lambda d: d.stat().st_mtime)

        for d in unassigned:
            project_id, nombre = self._allocate_identity(data)
            mtime = d.stat().st_mtime
            specs = ""
            spec_txt = d / "especificaciones.txt"
            if spec_txt.exists():
                try:
                    specs = spec_txt.read_text(encoding="utf-8").strip()
                except Exception:
                    specs = ""
            data["projects"].append({
                "project_id": project_id,
                "nombre": nombre,
                "created_at": mtime,
                "updated_at": mtime,
                "especificaciones": specs,
                "job_ids": [d.name],
                "pending": False,
            })
            changed = True

        if changed:
            self._save_raw(data)

        return data

    # ------------------------------------------------------------------ #
    # Operaciones CRUD de proyectos
    # ------------------------------------------------------------------ #

    def init_project(self, especificaciones: str = "") -> dict[str, Any]:
        """Crea un nuevo proyecto vacío (pendiente) antes de procesar 1 o N archivos."""
        data = self.sync_with_disk()
        project_id, nombre = self._allocate_identity(data)
        now = time.time()
        proj = {
            "project_id": project_id,
            "nombre": nombre,
            "created_at": now,
            "updated_at": now,
            "especificaciones": (especificaciones or "").strip(),
            "job_ids": [],
            "pending": True,
        }
        data["projects"].append(proj)
        self._save_raw(data)
        return proj

    def attach_job(
        self,
        job_id: str,
        project_id: Optional[str] = None,
        especificaciones: str = "",
    ) -> dict[str, Any]:
        """
        Asocia un `job_id` al proyecto indicado (o crea un proyecto nuevo si
        `project_id` no existe / no se proporcionó).
        """
        data = self.sync_with_disk(exclude_job_ids={job_id})
        now = time.time()

        # Si el job ya pertenece a algún proyecto (por ej. sync_with_disk lo descubrió),
        # y se solicitó un project_id específico, moverlo a ese proyecto.
        target: Optional[dict[str, Any]] = None
        if project_id:
            for p in data["projects"]:
                if p.get("project_id") == project_id:
                    target = p
                    break

        if target is not None:
            # Quitar de cualquier proyecto auto-descubierto distinto del destino
            cleaned: list[dict[str, Any]] = []
            for p in data["projects"]:
                if p is not target and job_id in p.get("job_ids", []):
                    p["job_ids"] = [j for j in p["job_ids"] if j != job_id]
                    if not p["job_ids"] and not p.get("pending"):
                        continue
                cleaned.append(p)
            data["projects"] = cleaned
            if job_id not in target["job_ids"]:
                target["job_ids"].append(job_id)
            target["pending"] = False
            target["updated_at"] = now
            if especificaciones and not target.get("especificaciones"):
                target["especificaciones"] = especificaciones.strip()
            self._save_raw(data)
            return target

        # Si ya estaba en un proyecto, retornarlo
        for p in data["projects"]:
            if job_id in p.get("job_ids", []):
                p["pending"] = False
                p["updated_at"] = now
                self._save_raw(data)
                return p

        # Crear un proyecto nuevo exclusivo para este job
        new_id, new_name = self._allocate_identity(data)
        proj = {
            "project_id": new_id,
            "nombre": new_name,
            "created_at": now,
            "updated_at": now,
            "especificaciones": (especificaciones or "").strip(),
            "job_ids": [job_id],
            "pending": False,
        }
        data["projects"].append(proj)
        self._save_raw(data)
        return proj

    def find_project_for_job(self, job_id: str) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        """
        Busca el proyecto dueño de `job_id`.
        Si `job_id` es una sub-pieza (`__pNN_`), resuelve su `parent_job_id` primero.
        Retorna `(project_dict, parent_job_id_if_subjob)`.
        """
        data = self.sync_with_disk()
        sub_map = self.discover_subjob_map()
        parent_job_id = sub_map.get(job_id)
        lookup_id = parent_job_id or job_id
        for p in data["projects"]:
            if lookup_id in p.get("job_ids", []):
                return p, parent_job_id
        return None, parent_job_id

    def remove_project_record(self, project_id: str) -> Optional[dict[str, Any]]:
        """Elimina la entrada del proyecto del índice y retorna el registro eliminado."""
        data = self.sync_with_disk()
        removed: Optional[dict[str, Any]] = None
        remaining: list[dict[str, Any]] = []
        for p in data["projects"]:
            if p.get("project_id") == project_id:
                removed = p
            else:
                remaining.append(p)
        if removed is not None:
            data["projects"] = remaining
            self._save_raw(data)
        return removed

    def remove_job_from_index(self, job_id: str) -> None:
        """Limpia un `job_id` del índice cuando se elimina vía `/api/jobs/{job_id}`."""
        if not self.index_path.exists():
            return
        data = self._load_raw()
        changed = False
        remaining: list[dict[str, Any]] = []
        for p in data["projects"]:
            if job_id in p.get("job_ids", []):
                p["job_ids"] = [j for j in p["job_ids"] if j != job_id]
                changed = True
                if not p["job_ids"] and not p.get("pending"):
                    continue
            remaining.append(p)
        if changed:
            data["projects"] = remaining
            self._save_raw(data)

    # ------------------------------------------------------------------ #
    # Enriquecimiento con metadatos de disco
    # ------------------------------------------------------------------ #

    def _summarize_job(self, job_id: str) -> dict[str, Any]:
        job_dir = self.work_dir / job_id
        summary: dict[str, Any] = {
            "job_id": job_id,
            "nombre": job_id,
            "archivo": "",
            "tipo": "generico",
            "modelado": False,
            "piezas_count": 1,
            "instancias_count": 1,
            "peso_kg": None,
            "tipo_proyecto": None,
            "area_expertise": None,
            "updated_at": job_dir.stat().st_mtime if job_dir.exists() else 0.0,
            "excel_url": f"/api/jobs/{job_id}/excel",
            "dxf_url": f"/api/jobs/{job_id}/dxf",
        }
        if not job_dir.exists():
            return summary

        # Nombre de archivo original en inputs/
        inputs_dir = job_dir / "inputs"
        if inputs_dir.exists():
            in_files = [f.name for f in sorted(inputs_dir.iterdir()) if f.is_file()]
            if in_files:
                summary["archivo"] = in_files[0]

        sp = job_dir / "model_spec.json"
        if sp.exists():
            try:
                spec = json.loads(sp.read_text(encoding="utf-8"))
                estr = spec.get("estrategia", {})
                summary["nombre"] = spec.get("nombre_pieza", job_id)
                summary["tipo"] = estr.get("familia_pieza") or spec.get("material", {}).get("tipo", "generico")
                summary["que_estoy_viendo"] = estr.get("que_estoy_viendo", "")
            except Exception:
                pass

        comp_path = job_dir / "componentes_conjunto.json"
        if comp_path.exists():
            try:
                comps = json.loads(comp_path.read_text(encoding="utf-8"))
                if isinstance(comps, list) and len(comps) > 0:
                    summary["piezas_count"] = len(comps)
                    summary["instancias_count"] = sum(int(c.get("cantidad") or 1) for c in comps)
            except Exception:
                pass

        asm_path = job_dir / "assembly_layout.json"
        if asm_path.exists():
            try:
                asm = json.loads(asm_path.read_text(encoding="utf-8"))
                if asm.get("archivo_origen") and not summary["archivo"]:
                    summary["archivo"] = asm["archivo_origen"]
                if asm.get("total_piezas_unicas"):
                    summary["piezas_count"] = int(asm["total_piezas_unicas"])
                if asm.get("total_instancias"):
                    summary["instancias_count"] = int(asm["total_instancias"])
                if asm.get("peso_total_estimado_kg") is not None:
                    summary["peso_kg"] = float(asm["peso_total_estimado_kg"])
                clasif = asm.get("clasificacion") or {}
                summary["tipo_proyecto"] = clasif.get("tipo_proyecto")
                summary["area_expertise"] = clasif.get("area_expertise")
            except Exception:
                pass

        cad_dir = job_dir / "cad"
        if cad_dir.exists():
            summary["modelado"] = (cad_dir / "ejecucion_cad.json").exists()
            step_files = list(cad_dir.glob("*.step"))
            stl_files = list(cad_dir.glob("*.stl"))
            if step_files:
                summary["step_url"] = f"/api/jobs/{job_id}/files/cad/{step_files[0].name}"
            if stl_files:
                summary["stl_url"] = f"/api/jobs/{job_id}/files/cad/{stl_files[0].name}"
            iso = cad_dir / "render_isometric.png"
            if iso.exists():
                summary["thumb_url"] = f"/api/jobs/{job_id}/files/cad/render_isometric.png"

        return summary

    def enrich_project(self, proj: dict[str, Any]) -> dict[str, Any]:
        job_ids = list(proj.get("job_ids", []))
        jobs_summary = [self._summarize_job(jid) for jid in job_ids]

        total_archivos = len(jobs_summary)
        total_piezas = sum(int(j.get("piezas_count", 1)) for j in jobs_summary)
        total_instancias = sum(int(j.get("instancias_count", 1)) for j in jobs_summary)
        modelados = sum(1 for j in jobs_summary if j.get("modelado"))
        pesos = [j["peso_kg"] for j in jobs_summary if j.get("peso_kg") is not None]
        peso_total_kg = round(sum(pesos), 2) if pesos else None

        familias = []
        for j in jobs_summary:
            t = j.get("tipo") or "generico"
            if t not in familias:
                familias.append(t)

        if total_archivos > 1:
            origen = "lote_archivos"
        elif total_archivos == 1 and total_piezas > 1:
            origen = "archivo_multipieza"
        else:
            origen = "pieza_individual"

        archivos = [j["archivo"] for j in jobs_summary if j.get("archivo")]
        if total_archivos == 1 and jobs_summary:
            j0 = jobs_summary[0]
            if total_piezas > 1:
                subtitulo = f"{total_piezas} piezas · {total_instancias} uds"
                if j0.get("archivo"):
                    subtitulo = f"{j0['archivo']} · {subtitulo}"
            else:
                subtitulo = j0.get("archivo") or j0.get("nombre") or j0["job_id"]
        elif total_archivos > 1:
            subtitulo = f"{total_archivos} archivos · {total_piezas} piezas"
        else:
            subtitulo = "Procesando archivos..."

        updated_at = max(
            [float(proj.get("updated_at") or 0.0)] + [float(j.get("updated_at") or 0.0) for j in jobs_summary]
        )

        usage = proj.get("ai_usage") if isinstance(proj.get("ai_usage"), dict) else {}
        ai_tokens_total = int(usage.get("total_tokens") or 0)
        ai_prompt_tokens = int(usage.get("prompt_tokens") or 0)
        ai_completion_tokens = int(usage.get("completion_tokens") or 0)
        ai_cost_usd = round(float(usage.get("cost_usd") or 0.0), 6)
        ai_calls = int(usage.get("calls") or 0)

        return {
            "project_id": proj["project_id"],
            "nombre": proj.get("nombre") or proj["project_id"],
            "origen": origen,
            "pending": bool(proj.get("pending")),
            "created_at": proj.get("created_at", updated_at),
            "updated_at": updated_at,
            "especificaciones": proj.get("especificaciones", ""),
            "job_ids": job_ids,
            "archivos": archivos,
            "total_archivos": total_archivos,
            "total_piezas": total_piezas,
            "total_instancias": total_instancias,
            "modelados": modelados,
            "modelado": total_archivos > 0 and modelados == total_archivos,
            "peso_total_kg": peso_total_kg,
            "familias": familias,
            "tipo": familias[0] if len(familias) == 1 else ("multipieza" if len(familias) > 1 else "generico"),
            "subtitulo": subtitulo,
            "jobs": jobs_summary,
            "ai_tokens_total": ai_tokens_total,
            "ai_prompt_tokens": ai_prompt_tokens,
            "ai_completion_tokens": ai_completion_tokens,
            "ai_cost_usd": ai_cost_usd,
            "ai_calls": ai_calls,
        }

    def record_ai_usage(
        self,
        project_id: str,
        model_id: str = "",
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
        cost_usd: float = 0.0,
    ) -> None:
        """Acumula tokens totales y costo estimado en USD para un proyecto."""
        if not project_id:
            return
        with _STORE_LOCK:
            data = self._load_raw()
            target = next((p for p in data["projects"] if p.get("project_id") == project_id), None)
            if target is None:
                return
            usage = target.setdefault("ai_usage", {})
            p_tok = max(0, int(prompt_tokens or 0))
            c_tok = max(0, int(completion_tokens or 0))
            t_tok = max(0, int(total_tokens or (p_tok + c_tok)))
            usage["prompt_tokens"] = int(usage.get("prompt_tokens") or 0) + p_tok
            usage["completion_tokens"] = int(usage.get("completion_tokens") or 0) + c_tok
            usage["total_tokens"] = int(usage.get("total_tokens") or 0) + t_tok
            usage["cost_usd"] = round(float(usage.get("cost_usd") or 0.0) + max(0.0, float(cost_usd or 0.0)), 6)
            usage["calls"] = int(usage.get("calls") or 0) + 1
            if model_id:
                by_model = usage.setdefault("by_model", {})
                m_entry = by_model.setdefault(model_id, {"tokens": 0, "cost_usd": 0.0, "calls": 0})
                m_entry["tokens"] = int(m_entry.get("tokens") or 0) + t_tok
                m_entry["cost_usd"] = round(float(m_entry.get("cost_usd") or 0.0) + max(0.0, float(cost_usd or 0.0)), 6)
                m_entry["calls"] = int(m_entry.get("calls") or 0) + 1
            self._save_raw(data)

    def list_projects(self) -> list[dict[str, Any]]:
        """Retorna todos los proyectos enriquecidos ordenados del más reciente al más antiguo."""
        data = self.sync_with_disk()
        enriched = [self.enrich_project(p) for p in data["projects"] if p.get("job_ids")]
        enriched.sort(key=lambda p: p["updated_at"], reverse=True)
        return enriched

    def get_project(self, project_id: str) -> Optional[dict[str, Any]]:
        data = self.sync_with_disk()
        for p in data["projects"]:
            if p.get("project_id") == project_id:
                return self.enrich_project(p)
        return None
