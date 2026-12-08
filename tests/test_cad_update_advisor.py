"""Pruebas para Bloque C: detección de actualizaciones CAD, diff CLI y Asesor IA (cloud / Ollama / determinista)."""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.ai.base import QuotaExhaustedError
from src.services import cad_update_advisor as adv
import src.web.app as web_app


def test_semver_and_windows_installer_selection():
    assert adv._parse_semver("v0.48.1") == (0, 48, 1)
    assert adv._parse_semver("0.49.0-rc1") == (0, 49, 0)
    assert adv._parse_semver(None) is None
    assert adv._parse_semver("v0.49.0") > adv._parse_semver("0.48.1")

    sc_assets = [
        {"name": "solidcraft-linux-x86_64.AppImage", "browser_download_url": "https://github.com/a/1"},
        {"name": "SolidCraft-0.49.0-windows-x64.exe", "browser_download_url": "https://github.com/a/win.exe"},
        {"name": "solidcraft-0.49.0-windows-x64.msi", "browser_download_url": "https://github.com/a/win.msi"},
    ]
    n_sc, u_sc = adv._select_windows_installer(sc_assets, "solidcraft")
    assert n_sc == "solidcraft-0.49.0-windows-x64.msi"
    assert u_sc == "https://github.com/a/win.msi"

    n_sc_port, _ = adv._select_windows_installer(
        [sc_assets[0], sc_assets[1]],
        "solidcraft",
    )
    assert n_sc_port == "SolidCraft-0.49.0-windows-x64.exe"


def test_command_diff_detects_added_removed_enabled_and_gravity_impact():
    prev_snap = {
        "sheet.flange": {"enabled": True, "params": "{height}", "planned": False},
        "solid.torus": {"enabled": True, "params": "{radius}", "planned": False},
        "drawing.export": {"enabled": False, "params": "{path}", "planned": True},
        "solid.extrude": {"enabled": True, "params": "{distance}", "planned": False},
        "sheet.obsolete_cmd": {"enabled": True, "params": "{}", "planned": False},
    }
    cur_snap = {
        "sheet.flange": {"enabled": True, "params": "{height, angle?}", "planned": False},
        "solid.torus": {"enabled": True, "params": "{radius, tube_radius?}", "planned": False},
        "drawing.export": {"enabled": True, "params": "{path}", "planned": False},
        "solid.extrude": {"enabled": True, "params": "{distance}", "planned": False},
        "sheet.miter_bend": {"enabled": True, "params": "{edges}", "planned": False},
    }

    diff = adv.compute_solidcraft_command_diff(prev_snap, cur_snap, "0.48.1", "0.49.0")
    assert diff.added_commands == ["sheet.miter_bend"]
    assert diff.removed_commands == ["sheet.obsolete_cmd"]
    assert diff.newly_enabled_commands == ["drawing.export"]
    assert set(diff.signature_changes) == {"sheet.flange", "solid.torus"}
    assert "sheet.flange" in diff.gravity_used_impacted
    assert "solid.torus" not in diff.gravity_used_impacted


def test_analyze_update_ai_cloud_ollama_and_deterministic_fallback(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(adv, "_local_cli_info", lambda app_id: (True, "0.49.0", "C:/fake/solidcraft-cli.exe"))
    monkeypatch.setattr(adv, "refresh_solidcraft_catalog", lambda: {})
    monkeypatch.setattr(
        adv,
        "get_raw_cli_commands_snapshot",
        lambda: {
            "sheet.flange": {"enabled": True, "params": "{height}", "planned": False},
            "drawing.export": {"enabled": True, "params": "{path}", "planned": False},
        },
    )
    monkeypatch.setattr(
        adv,
        "_http_get_json",
        lambda url, timeout=15.0: (
            {
                "tag_name": "v0.49.0",
                "html_url": "https://github.com/tangency-labs/solidcraft/releases/tag/v0.49.0",
                "published_at": "2026-12-01T10:00:00Z",
                "body": "Added drawing.export and improved sheet.flange corner relief.",
                "assets": [{"name": "SolidCraft-0.49.0-windows-x64.exe", "browser_download_url": "https://github.com/sc/win.exe"}],
            }
            if "latest" in url
            else [{"tag_name": "v0.49.0", "published_at": "2026-12-01", "body": "Added drawing.export and sheet.flange improvements."}]
        ),
    )

    # Guardar estado previo simulando actualización 0.48.1 -> 0.49.0
    adv._save_state(
        tmp_path,
        {
            "apps": {
                "solidcraft": {
                    "last_audited_version": "0.48.1",
                    "command_catalog_snapshot": {
                        "sheet.flange": {"enabled": True, "params": "{height}", "planned": False},
                        "drawing.export": {"enabled": False, "params": "{path}", "planned": True},
                    },
                }
            }
        },
    )

    # Ruta 1: IA Cloud disponible
    monkeypatch.setattr(adv.settings, "active_model_choice", "gemini:gemini-3.8-flash")

    class _FakeProv:
        tracking_id = "gemini:gemini-3.8-flash"

        def generate_structured(self, prompt, response_model, system_prompt="", temperature=0.1):
            return adv.CadUpdateImpactReport(
                recomendacion="MEJORA_OPCIONAL",
                resumen_ejecutivo="drawing.export ahora está habilitado en 0.49.0.",
                nuevas_capacidades_aprovechables=["drawing.export habilitado"],
                archivos_gravity_afectados=["src/compiler/solidcraft_catalog.py"],
            )

    monkeypatch.setattr(adv, "run_with_model_fallback", lambda role, fn, **kw: fn(_FakeProv()))
    rep_cloud = adv.analyze_cad_update_with_ai("solidcraft", tmp_path, prefer_local=False)
    assert rep_cloud.recomendacion == "MEJORA_OPCIONAL"
    assert rep_cloud.motor_ia_usado == "gemini:gemini-3.8-flash"
    assert rep_cloud.command_diff and "drawing.export" in rep_cloud.command_diff.newly_enabled_commands
    assert "CotiCraft" in rep_cloud.prompt_para_ia and "drawing.export" in rep_cloud.prompt_para_ia

    # Ruta 1b: Por defecto (prefer_local=True), prioriza Ollama local de texto
    monkeypatch.setattr(adv.local_ollama, "pick_text_advisor_model", lambda force=False: "qwen3.5:4b")
    monkeypatch.setattr(
        adv.local_ollama,
        "chat_structured",
        lambda **kw: adv.CadUpdateImpactReport(
            recomendacion="ACTUALIZACION_RECOMENDADA",
            resumen_ejecutivo="Ollama qwen3.5:4b leyó las notas.",
        ),
    )
    rep_default = adv.analyze_cad_update_with_ai("solidcraft", tmp_path)
    assert rep_default.recomendacion == "ACTUALIZACION_RECOMENDADA"
    assert rep_default.motor_ia_usado == "ollama:qwen3.5:4b"
    assert "0.49.0" in rep_default.prompt_para_ia

    # Ruta 2: Cuota cloud agotada -> cae automáticamente a Ollama local
    monkeypatch.setattr(adv, "run_with_model_fallback", lambda *a, **kw: (_ for _ in ()).throw(QuotaExhaustedError("gemini", "exhausted")))
    monkeypatch.setattr(adv.local_ollama, "pick_text_advisor_model", lambda force=False: None)
    monkeypatch.setattr(adv.local_ollama, "pick_coder_model", lambda force=False: "qwen3.5:9b")
    monkeypatch.setattr(
        adv.local_ollama,
        "chat_structured",
        lambda **kw: adv.CadUpdateImpactReport(
            recomendacion="ACTUALIZACION_RECOMENDADA",
            resumen_ejecutivo="Ollama detectó mejoras útiles de chapa.",
        ),
    )
    rep_local = adv.analyze_cad_update_with_ai("solidcraft", tmp_path, prefer_local=False)
    assert rep_local.recomendacion == "ACTUALIZACION_RECOMENDADA"
    assert rep_local.motor_ia_usado == "ollama:qwen3.5:9b"

    # Ruta 3: Sin IA cloud ni Ollama -> dictamen determinista
    monkeypatch.setattr(adv.local_ollama, "pick_text_advisor_model", lambda force=False: None)
    monkeypatch.setattr(adv.local_ollama, "pick_coder_model", lambda force=False: None)
    monkeypatch.setattr(adv.local_ollama, "pick_vision_model", lambda force=False: None)
    rep_det = adv.analyze_cad_update_with_ai("solidcraft", tmp_path, prefer_local=True)
    assert rep_det.motor_ia_usado == "determinista:diff_cli"
    assert rep_det.recomendacion in ("NO_REQUIERE_CAMBIOS", "MEJORA_OPCIONAL", "ACTUALIZACION_RECOMENDADA", "CAMBIO_URGENTE_BREAKING")
    assert "pytest -q" in rep_det.prompt_para_ia


def test_cad_update_web_endpoints_and_recently_updated_detection(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(web_app, "WORK_DIR", tmp_path)
    monkeypatch.setattr(
        adv,
        "_local_cli_info",
        lambda app_id: (True, "0.49.0" if app_id == "solidcraft" else "0.71.0", f"C:/fake/{app_id}"),
    )
    monkeypatch.setattr(adv, "refresh_solidcraft_catalog", lambda: {})
    monkeypatch.setattr(adv, "get_raw_cli_commands_snapshot", lambda: {})
    monkeypatch.setattr(
        adv,
        "_http_get_json",
        lambda url, timeout=15.0: (
            {
                "tag_name": "v0.49.0" if "solidcraft" in url else "v0.72.0",
                "html_url": "https://github.com/org/repo/releases/tag/v1",
                "published_at": "2026-12-01T00:00:00Z",
                "body": "Minor bugfixes.",
                "assets": [
                    {
                        "name": "SolidCraft-0.49.0-windows-x64.exe" if "solidcraft" in url else "mitcad-0.72.0-windows-x64.exe",
                        "browser_download_url": "https://github.com/org/repo/releases/download/v1/setup.exe",
                    }
                ],
            }
            if "latest" in url
            else [{"tag_name": "v0.49.0", "published_at": "2026-12-01", "body": "Minor bugfixes."}]
        ),
    )

    # Simular que antes estaba auditada 0.48.1 (usuario acaba de actualizar a 0.49.0!)
    adv._save_state(
        tmp_path,
        {
            "apps": {
                "solidcraft": {"last_audited_version": "0.48.1"},
            }
        },
    )

    client = TestClient(web_app.app)

    r_h = client.get("/api/health")
    assert r_h.status_code == 200
    hd = r_h.json()
    assert "cad_updates_summary" in hd
    assert hd.get("solidcraft_tested_version")
    assert hd["cad_updates_summary"]["apps"]["solidcraft"]["recently_updated"] is True

    r_u = client.get("/api/cad/updates?force=true")
    assert r_u.status_code == 200
    ud = r_u.json()
    assert ud["any_recently_updated"] is True
    assert ud["apps"]["solidcraft"]["recently_updated"] is True
    assert ud["apps"]["solidcraft"]["certified_solidcraft_version"] == hd["solidcraft_tested_version"]
    assert "mitcad" not in ud["apps"]

    monkeypatch.setattr(adv.settings, "active_model_choice", "deterministic:local")
    monkeypatch.setattr(adv.local_ollama, "pick_text_advisor_model", lambda force=False: None)
    monkeypatch.setattr(adv.local_ollama, "pick_coder_model", lambda force=False: None)
    monkeypatch.setattr(adv.local_ollama, "pick_vision_model", lambda force=False: None)

    r_a = client.post("/api/cad/updates/analyze", json={"app_id": "solidcraft"})
    assert r_a.status_code == 200
    ad = r_a.json()
    assert ad["app_id"] == "solidcraft"
    assert ad["from_version"] == "0.48.1"
    assert ad["to_version"] == "0.49.0"

    # Tras auditar, recently_updated debe quedar limpio
    r_u2 = client.get("/api/cad/updates")
    assert r_u2.json()["apps"]["solidcraft"]["recently_updated"] is False

    # Probar lanzamiento de instalador 1-clic de SolidCraft mockeando descarga y Popen/startfile
    launched = []
    monkeypatch.setattr(adv, "_http_download_file", lambda url, dest: dest.parent.mkdir(parents=True, exist_ok=True) or dest.write_bytes(b"EXE") or dest)
    monkeypatch.setattr(adv.os, "startfile", lambda p: launched.append(p), raising=False)
    monkeypatch.setattr(adv.subprocess, "Popen", lambda args: launched.append(args))
    r_i = client.post("/api/cad/updates/install", json={"app_id": "solidcraft"})
    assert r_i.status_code == 200
    assert r_i.json()["status"] == "installer_launched"
    assert len(launched) == 1


def test_solidcraft_portable_update_and_prompt_without_local_ai(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(web_app, "WORK_DIR", tmp_path)
    monkeypatch.setattr(adv, "_local_cli_info", lambda app_id: (True, "0.48.1" if app_id == "solidcraft" else "0.73.0", f"C:/fake/{app_id}"))
    monkeypatch.setattr(adv, "refresh_solidcraft_catalog", lambda: {})
    monkeypatch.setattr(adv, "get_raw_cli_commands_snapshot", lambda: {"sheet.flange": {"enabled": True, "params": "{}"}})
    monkeypatch.setattr(adv.settings, "active_model_choice", "deterministic:local")
    monkeypatch.setattr(adv.local_ollama, "pick_text_advisor_model", lambda force=False: None)
    monkeypatch.setattr(adv.local_ollama, "pick_coder_model", lambda force=False: None)
    monkeypatch.setattr(adv.local_ollama, "pick_vision_model", lambda force=False: None)

    latest_tag = {"sc": "v0.49.0"}

    def _fake_gh(url, timeout=15.0):
        tag = latest_tag["sc"] if "solidcraft" in url else "v0.73.0"
        ver = tag.lstrip("v")
        if "latest" in url:
            asset = f"SolidCraft-{ver}-windows-x64.exe" if "solidcraft" in url else f"mitcad-{ver}-windows-x64.exe"
            return {
                "tag_name": tag,
                "html_url": f"https://github.com/org/repo/releases/tag/{tag}",
                "published_at": "2026-12-01T00:00:00Z",
                "body": "Improved sheet flange solver and headless MCP mode.",
                "assets": [{"name": asset, "browser_download_url": f"https://github.com/org/repo/releases/download/{tag}/{asset}"}],
            }
        return [{"tag_name": tag, "published_at": "2026-12-01", "body": "Improved sheet flange solver."}]

    monkeypatch.setattr(adv, "_http_get_json", _fake_gh)
    launched = []
    monkeypatch.setattr(adv, "_http_download_file", lambda url, dest: dest.parent.mkdir(parents=True, exist_ok=True) or dest.write_bytes(b"EXE") or dest)
    monkeypatch.setattr(adv.os, "startfile", lambda p: launched.append(p), raising=False)
    monkeypatch.setattr(adv.subprocess, "Popen", lambda args: launched.append(args))

    client = TestClient(web_app.app)
    r0 = client.get("/api/cad/updates?force=true")
    assert r0.status_code == 200
    assert r0.json()["apps"]["solidcraft"]["update_available"] is True
    assert r0.json()["apps"]["solidcraft"]["is_portable"] is True

    # 1. Lanzar actualización portable SolidCraft (.exe)
    r_inst = client.post("/api/cad/updates/install", json={"app_id": "solidcraft"})
    assert r_inst.status_code == 200
    d_inst = r_inst.json()
    assert d_inst["is_portable"] is True
    assert d_inst["target_version"] == "0.49.0"

    # 2. Aun sin IA local ni cloud, auditar con mark_updated=True marca Al día en 0.49.0 y genera prompt
    r_aud = client.post(
        "/api/cad/updates/analyze",
        json={"app_id": "solidcraft", "prefer_local": True, "mark_updated": True, "target_version": "0.49.0"},
    )
    assert r_aud.status_code == 200
    rep = r_aud.json()
    assert rep["from_version"] == "0.48.1"
    assert rep["to_version"] == "0.49.0"
    assert rep["motor_ia_usado"] == "determinista:diff_cli"
    assert "SolidCraft" in rep["prompt_para_ia"] and "0.49.0" in rep["prompt_para_ia"]

    r_after = client.get("/api/cad/updates")
    assert r_after.status_code == 200
    sc_after = r_after.json()["apps"]["solidcraft"]
    assert sc_after["installed_version"] == "0.49.0"
    assert sc_after["update_available"] is False
    assert sc_after["recently_updated"] is False

    r_h = client.get("/api/health")
    assert r_h.status_code == 200
    assert r_h.json()["cad_updates_summary"]["apps"]["solidcraft"]["installed_version"] == "0.49.0"
    assert r_h.json()["cad_updates_summary"]["apps"]["solidcraft"]["update_available"] is False

    # 3. Al salir v0.50.0, vuelve a detectar actualización pendiente (> 0.49.0)
    latest_tag["sc"] = "v0.50.0"
    r_next = client.get("/api/cad/updates?force=true")
    assert r_next.status_code == 200
    assert r_next.json()["apps"]["solidcraft"]["update_available"] is True

    # 4. Cuando GitHub ofrece .msi oficial, ignora marcadores portables obsoletos y usa versión real del CLI (0.48.1)
    def _fake_gh_msi(url, timeout=15.0):
        tag = "v0.49.1" if "solidcraft" in url else "v0.73.0"
        ver = tag.lstrip("v")
        if "latest" in url:
            asset = f"solidcraft-{ver}-windows-x64.msi" if "solidcraft" in url else f"mitcad-{ver}-windows-x64.exe"
            return {
                "tag_name": tag,
                "html_url": f"https://github.com/org/repo/releases/tag/{tag}",
                "published_at": "2026-12-01T00:00:00Z",
                "body": "MSI update",
                "assets": [
                    {"name": f"SolidCraft-{ver}-windows-x64.exe", "browser_download_url": f"https://github.com/org/repo/releases/download/{tag}/SolidCraft-{ver}.exe"},
                    {"name": asset, "browser_download_url": f"https://github.com/org/repo/releases/download/{tag}/{asset}"},
                ],
            }
        return [{"tag_name": tag, "published_at": "2026-12-01", "body": "MSI update"}]

    monkeypatch.setattr(adv, "_http_get_json", _fake_gh_msi)
    r_msi = client.get("/api/cad/updates")
    assert r_msi.status_code == 200
    sc_msi = r_msi.json()["apps"]["solidcraft"]
    assert sc_msi["is_portable"] is False
    assert sc_msi["installer_asset_name"] == "solidcraft-0.49.1-windows-x64.msi"
    assert sc_msi["installed_version"] == "0.48.1"
    assert sc_msi["update_available"] is True

    # 5. Si el .msi ya está descargado con el tamaño exacto, lanza os.startfile visible sin redescargar ni bloquear
    launched_msi = []
    msi_path = tmp_path / ".cad_installers" / "solidcraft-0.49.1-windows-x64.msi"
    msi_path.parent.mkdir(parents=True, exist_ok=True)
    msi_path.write_bytes(b"MSI_PAYLOAD")

    def _gh_msi_sized(url, timeout=15.0):
        res = _fake_gh_msi(url, timeout=timeout)
        if isinstance(res, dict) and "assets" in res:
            for a in res["assets"]:
                a["size"] = len(b"MSI_PAYLOAD")
        return res

    monkeypatch.setattr(adv, "_http_get_json", _gh_msi_sized)
    monkeypatch.setattr(adv, "_http_download_file", lambda u, d: (_ for _ in ()).throw(AssertionError("No debió redescargar")))
    monkeypatch.setattr(adv.os, "startfile", lambda p: launched_msi.append(p), raising=False)
    r_i_msi = client.post("/api/cad/updates/install", json={"app_id": "solidcraft"})
    assert r_i_msi.status_code == 200
    assert r_i_msi.json()["is_portable"] is False
    assert launched_msi == [str(msi_path)]


def test_solidcraft_only_audit_and_internal_drawing_prompt(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(web_app, "WORK_DIR", tmp_path)
    monkeypatch.setattr(adv, "_local_cli_info", lambda app_id: (True, "0.49.0", f"C:/fake/{app_id}"))
    monkeypatch.setattr(adv, "refresh_solidcraft_catalog", lambda: {})
    monkeypatch.setattr(adv, "get_raw_cli_commands_snapshot", lambda: {"sheet.flange": {"enabled": True, "params": "{}"}})
    monkeypatch.setattr(adv.settings, "active_model_choice", "deterministic:local")
    monkeypatch.setattr(adv.local_ollama, "pick_text_advisor_model", lambda force=False: None)
    monkeypatch.setattr(adv.local_ollama, "pick_coder_model", lambda force=False: None)
    monkeypatch.setattr(adv.local_ollama, "pick_vision_model", lambda force=False: None)

    def _fake_gh(url, timeout=15.0):
        tag = "v0.49.0"
        body = "Breaking: renamed flange angle default; added sheet weld bead."
        if "latest" in url:
            asset = "SolidCraft-0.49.0-windows-x64.exe"
            return {
                "tag_name": tag,
                "html_url": f"https://github.com/org/repo/releases/tag/{tag}",
                "published_at": "2026-12-01T00:00:00Z",
                "body": body,
                "assets": [{"name": asset, "browser_download_url": f"https://github.com/org/repo/releases/download/{tag}/{asset}"}],
            }
        return [{"tag_name": tag, "published_at": "2026-12-01", "body": body}]

    monkeypatch.setattr(adv, "_http_get_json", _fake_gh)

    client = TestClient(web_app.app)
    r_sc = client.post("/api/cad/updates/analyze", json={"app_id": "solidcraft", "prefer_local": True})
    assert r_sc.status_code == 200

    p_sc = r_sc.json()["prompt_para_ia"]
    assert "ANÁLISIS INTERNO DEL ESTADO ACTUAL" in p_sc
    assert "REVISIÓN PREVIA OBLIGATORIA" in p_sc
    assert "parámetros de dibujo" in p_sc
    assert "pytest -q" in p_sc

    assert client.post("/api/cad/updates/analyze-all", json={"prefer_local": True}).status_code == 404

    html = client.get("/").text
    assert 'id="btnAnalyzeAllCad"' not in html
    assert "analyzeAllCadUpdates()" not in html
    assert "MitCAD" not in html
    assert list(adv.CAD_APPS_META.keys()) == ["solidcraft"]
    r_upd = client.get("/api/cad/updates")
    assert r_upd.status_code == 200
    assert list(r_upd.json()["apps"].keys()) == ["solidcraft"]


def test_combined_release_notes_strips_download_details_and_orders_multiversion(monkeypatch):
    rels = [
        {
            "tag_name": "v0.54.1",
            "published_at": "2026-12-02",
            "body": "<details>Big download links</details>\n\n## Fixes\n- Thread fix.",
        },
        {
            "tag_name": "v0.54.0",
            "published_at": "2026-11-30",
            "body": "<details>More downloads</details>\n\n## Highlights\n- Faster fillet and inspect.holes.",
        },
        {
            "tag_name": "v0.53.0",
            "published_at": "2026-11-20",
            "body": "## Old baseline\n- Should be excluded",
        },
    ]
    monkeypatch.setattr(adv, "_http_get_json", lambda url, timeout=15.0: rels)
    combined = adv._fetch_combined_release_notes("tangency-labs/solidcraft", "0.53.0", "0.54.1")
    assert "Big download links" not in combined
    assert "More downloads" not in combined
    assert "v0.54.0" in combined and "v0.54.1" in combined
    assert "Old baseline" not in combined
    assert combined.index("v0.54.0") < combined.index("v0.54.1")
    # UI ya no muestra el recuadro Prompt para IA experta
    html = TestClient(web_app.app).get("/").text
    assert "cadUpdatePromptPre" not in html
    assert "/api/cad/updates/full-sync" in html


def test_check_compiler_ast_and_scope_guards_integrity():
    orig = Path("src/compiler/semantic_cad_compiler.py").read_text(encoding="utf-8")
    # 1. Edición válida y pequeña pasa AST + alcance
    ok_small, errs_small = adv._check_compiler_ast_and_scope(orig, orig + "\n# harmless comment\n")
    assert ok_small is True and errs_small == []

    # 2. Sintaxis inválida falla
    ok_syn, errs_syn = adv._check_compiler_ast_and_scope(orig, orig + "\ndef broken(:\n")
    assert ok_syn is False and errs_syn

    # 3. Eliminar símbolo crítico falla
    without_fn = orig.replace("def compile_semantic_to_solidcraft(", "def _removed_fn(")
    ok_sym, errs_sym = adv._check_compiler_ast_and_scope(orig, without_fn)
    assert ok_sym is False and any("compile_semantic_to_solidcraft" in e for e in errs_sym)

    # 4. Alcance excesivo (> max_changed_lines) falla
    huge_patch = orig + "\n" + "\n".join(f"# extra line {i}" for i in range(150))
    ok_scope, errs_scope = adv._check_compiler_ast_and_scope(orig, huge_patch, max_changed_lines=120)
    assert ok_scope is False and any("Alcance excesivo" in e for e in errs_scope)


def test_full_cad_update_sync_skips_ai_patch_when_current_compiler_is_green(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(adv, "run_golden_compiler_check", lambda wd: {"ok": True, "py_compile_ok": True, "golden_ok": True, "pytest_ok": True})
    monkeypatch.setattr(
        adv,
        "analyze_cad_update_with_ai",
        lambda *a, **kw: adv.CadUpdateImpactReport(
            app_id="solidcraft",
            from_version="0.54.0",
            to_version="0.54.1",
            recomendacion="MEJORA_OPCIONAL",
            resumen_ejecutivo="Compatible 100%.",
            motor_ia_usado="determinista:diff_cli",
        ),
    )
    monkeypatch.setattr(
        adv,
        "prepare_compiler_patch_sandbox",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("No debe invocar al parcher IA si el compilador ya está en verde")),
    )

    out = adv.run_full_cad_update_sync("solidcraft", tmp_path)
    assert out["current_compiler_ok"] is True
    assert out["auto_applied"] is False
    assert out["pending_user_approval"] is False
    assert out["sandbox"]["skipped_reason"] == "current_compiler_already_compatible"


def test_full_cad_update_sync_never_patches_and_signals_github_update(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(adv, "run_golden_compiler_check", lambda wd: {"ok": False, "details": ["golden failed"]})
    monkeypatch.setattr(
        adv,
        "analyze_cad_update_with_ai",
        lambda *a, **kw: adv.CadUpdateImpactReport(
            app_id="solidcraft",
            from_version="0.54.0",
            to_version="0.55.0",
            recomendacion="CAMBIO_URGENTE_BREAKING",
            resumen_ejecutivo="Cambio de firma detectado.",
            motor_ia_usado="determinista:diff_cli",
        ),
    )
    monkeypatch.setattr(
        adv,
        "prepare_compiler_patch_sandbox",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("No debe invocar el parcher Sandbox en clientes")),
    )
    monkeypatch.setattr(
        adv,
        "apply_verified_compiler_patch",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("No debe aplicar parches locales en clientes")),
    )

    out = adv.run_full_cad_update_sync("solidcraft", tmp_path)
    assert out["current_compiler_ok"] is False
    assert out["auto_applied"] is False
    assert out["pending_user_approval"] is False
    assert out["needs_coticraft_update"] is True
    assert out["sandbox"]["disabled"] is True
    assert out["sandbox"]["skipped_reason"] == "github_update_required"


def test_sandbox_endpoints_removed_and_ui_cleaned():
    client = TestClient(web_app.app)
    assert client.get("/api/cad/updates/sandbox-status").status_code == 404
    assert client.post("/api/cad/updates/sandbox-patch", json={}).status_code == 404
    assert client.post("/api/cad/updates/apply-patch").status_code == 404
    assert client.post("/api/cad/updates/rollback-patch").status_code == 404

    html = client.get("/").text
    assert "applyCadSandboxPatch" not in html
    assert "rollbackCadSandboxPatch" not in html
    assert "Ver diff propuesto en Sandbox" not in html
    assert "/api/cad/updates/full-sync" in html
    assert "openAppUpdateModal()" in html


