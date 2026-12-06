from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path
from unittest.mock import patch

import ezdxf
import fitz
import openpyxl
from fastapi.testclient import TestClient

import src.ai as ai_mod
import src.web.app as web_app
from src.ai.quota_tracker import ModelQuotaTracker
from src.config import AVAILABLE_INTERPRETER_MODELS, settings
from src.exporters.vector_dxf_builder import convert_pdf_to_dxf, split_dxf_or_dwg_for_quoting
from src.extractors import extract_evidence


BASE_DIR = Path(__file__).resolve().parent.parent


def _make_synthetic_flat_pdf(path: Path) -> Path:
    doc = fitz.open()
    page = doc.new_page(width=600, height=420)
    # Contorno exterior ~200x100 pts (70.5 x 35.3 mm)
    page.draw_rect(fitz.Rect(100, 100, 300, 200), color=(0, 0, 0), width=1.2)
    # Perforación circular interna
    page.draw_circle(fitz.Point(150, 150), 12, color=(0, 0, 0), width=1.0)
    # Línea de pliegue segmentada
    page.draw_line(
        fitz.Point(200, 100),
        fitz.Point(200, 200),
        color=(1, 0, 0),
        width=0.8,
        dashes="[4 4] 0",
    )
    page.insert_text((100, 250), "MATERIAL: Acero A36", fontsize=10)
    page.insert_text((100, 265), "ESPESOR: 3.0 mm", fontsize=10)
    page.insert_text((100, 280), "1 PLIEGUE A 90 DEG", fontsize=10)
    doc.save(str(path))
    doc.close()
    return path


def _make_3_island_dxf(path: Path) -> Path:
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    # Isla 1: placa 100x60 con 1 círculo
    msp.add_lwpolyline([(0, 0), (100, 0), (100, 60), (0, 60)], close=True)
    msp.add_circle((30, 30), radius=6)
    # Isla 2: placa 150x80 en x=300..450
    msp.add_lwpolyline([(300, 0), (450, 0), (450, 80), (300, 80)], close=True)
    msp.add_circle((375, 40), radius=8)
    # Isla 3: placa 120x120 en x=650..770
    msp.add_lwpolyline([(650, 0), (770, 0), (770, 120), (650, 120)], close=True)
    doc.saveas(str(path))
    return path


def _isolate_quota(tmp_path: Path, monkeypatch) -> ModelQuotaTracker:
    tracker = ModelQuotaTracker(state_path=tmp_path / "usage.json")
    qt_mod = sys.modules["src.ai.quota_tracker"]
    monkeypatch.setattr(qt_mod, "quota_tracker", tracker)
    monkeypatch.setattr(ai_mod, "quota_tracker", tracker)
    return tracker


def test_convert_pdf_to_dxf_synthetic_and_sample(tmp_path: Path):
    pdf_path = _make_synthetic_flat_pdf(tmp_path / "placa_test.pdf")
    out_dir = tmp_path / "evidencia_synth"
    ev, _ = extract_evidence(str(pdf_path), job_id="synth_pdf", output_dir=out_dir)
    res = convert_pdf_to_dxf(pdf_path, ev, tmp_path / "dxf_synth", "synth_pdf")

    assert res is not None
    assert res.dxf_corte_path is not None
    assert res.dxf_vistas_path is not None
    corte_p = Path(res.dxf_corte_path)
    vistas_p = Path(res.dxf_vistas_path)
    assert corte_p.exists() and vistas_p.exists()

    doc_c = ezdxf.readfile(str(corte_p))
    assert "CONTORNO_EXTERIOR" in doc_c.layers
    assert len(list(doc_c.modelspace())) > 0
    doc_v = ezdxf.readfile(str(vistas_p))
    assert len(list(doc_v.modelspace())) > 0
    assert res.largo_mm > 0 and res.ancho_mm > 0
    assert res.total_perforaciones >= 1

    sample_pdf = BASE_DIR / "samples" / "guarda_seguridad.pdf"
    if sample_pdf.exists():
        ev_s, _ = extract_evidence(str(sample_pdf), job_id="sample_guarda", output_dir=tmp_path / "ev_guarda")
        res_s = convert_pdf_to_dxf(sample_pdf, ev_s, tmp_path / "dxf_guarda", "sample_guarda")
        assert res_s is not None
        assert res_s.dxf_corte_path is None
        assert res_s.es_desarrollo_plano is False
        assert res_s.dxf_vistas_path and Path(res_s.dxf_vistas_path).exists()
        doc_s = ezdxf.readfile(res_s.dxf_vistas_path)
        assert len(list(doc_s.modelspace())) > 0


def test_split_dxf_3_islands_and_camados(tmp_path: Path):
    multi_dxf = _make_3_island_dxf(tmp_path / "nido_3_piezas.dxf")
    ev, _ = extract_evidence(str(multi_dxf), job_id="nido3", output_dir=tmp_path / "ev_nido")
    parts = split_dxf_or_dwg_for_quoting(multi_dxf, ev, tmp_path / "dxf_nido", "nido3")

    assert len(parts) == 3
    for p in parts:
        assert p.origen_ruta == "dxf_separado"
        assert p.dxf_corte_path is not None
        dxf_p = Path(p.dxf_corte_path)
        assert dxf_p.exists()
        doc = ezdxf.readfile(str(dxf_p))
        assert len(list(doc.modelspace())) > 0
        assert p.largo_mm >= 95.0

    sample_camados = BASE_DIR / "samples" / "camados.dxf"
    if sample_camados.exists():
        ev_c, _ = extract_evidence(str(sample_camados), job_id="cam_s", output_dir=tmp_path / "ev_cam")
        parts_c = split_dxf_or_dwg_for_quoting(sample_camados, ev_c, tmp_path / "dxf_cam", "cam_s")
        assert len(parts_c) >= 1
        assert parts_c[0].dxf_corte_path and Path(parts_c[0].dxf_corte_path).exists()
        doc_c = ezdxf.readfile(parts_c[0].dxf_corte_path)
        assert len(list(doc_c.modelspace())) > 0
        assert parts_c[0].perimetro_corte_m > 0


def test_openrouter_dots3_and_refresh_quota_endpoint(tmp_path: Path, monkeypatch):
    assert any(m["id"] == "openrouter:google/gemma-4-31b-it:free" for m in AVAILABLE_INTERPRETER_MODELS)
    assert settings.get_catalog_item("openrouter:google/gemma-4-26b-a4b-it:free")["id"] == "openrouter:google/gemma-4-31b-it:free"

    tracker = _isolate_quota(tmp_path, monkeypatch)
    local_ol_mod = sys.modules["src.ai.local_ollama"]
    monkeypatch.setattr(
        local_ol_mod.local_ollama,
        "get_status",
        lambda force=False: {"enabled": False, "ollama_running": False, "vision_model": None, "coder_model": None},
    )

    orig_choice = settings.active_model_choice
    orig_gkey = settings.gemini_api_key
    orig_skey = settings.sensenova_api_key
    orig_okey = settings.openrouter_api_key
    orig_mkey = settings.mistral_api_key
    try:
        settings.gemini_api_key = ""
        settings.sensenova_api_key = ""
        settings.openrouter_api_key = "fake-or-key"
        settings.mistral_api_key = ""

        # Pre-agota modelos OpenRouter gratis localmente
        for m in AVAILABLE_INTERPRETER_MODELS:
            if m.get("provider") == "openrouter" and m.get("free"):
                tracker.mark_exhausted(m["id"], reason="Agotado antes de reset UTC")

        client = TestClient(web_app.app)
        r_models = client.get("/api/models")
        assert r_models.status_code == 200
        assert any(m["id"] == "openrouter:google/gemma-4-31b-it:free" for m in r_models.json()["models"])

        class _FakeResp:
            def __init__(self, payload: dict):
                self._raw = json.dumps(payload).encode("utf-8")

            def read(self) -> bytes:
                return self._raw

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        # Simula 1000/1000 disponibles en OpenRouter -> debe desmarcar agotados
        def fake_urlopen_full(req, timeout=8.0):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            if "/api/v1/key" in url:
                return _FakeResp({"data": {"free_model_daily_requests": {"used": 0, "limit": 1000, "remaining": 1000}}})
            return _FakeResp({"data": {"total_credits": 5.0, "total_usage": 0.0}})

        with patch("urllib.request.urlopen", side_effect=fake_urlopen_full):
            r_ref = client.post("/api/models/refresh-quota")

        assert r_ref.status_code == 200
        body = r_ref.json()
        assert body["status"] == "ok"
        assert body["openrouter_account"]["remaining"] == 1000
        assert body["openrouter_account"]["limit"] == 1000
        assert body["openrouter_account"]["credits_remaining_usd"] == 5.0
        gemma31 = next(m for m in body["models"] if m["id"] == "openrouter:google/gemma-4-31b-it:free")
        assert gemma31["quota"]["exhausted"] is False
        assert gemma31["quota"]["remaining_today"] == 1000

        # Simula 0/50 disponibles en OpenRouter -> debe marcar agotados
        def fake_urlopen_empty(req, timeout=8.0):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            if "/api/v1/key" in url:
                return _FakeResp({"data": {"free_model_daily_requests": {"used": 50, "limit": 50, "remaining": 0}}})
            return _FakeResp({"data": {"total_credits": 0.0, "total_usage": 0.0}})

        with patch("urllib.request.urlopen", side_effect=fake_urlopen_empty):
            r_empty = client.post("/api/models/refresh-quota")

        assert r_empty.status_code == 200
        body_e = r_empty.json()
        assert body_e["openrouter_account"]["remaining"] == 0
        gemma31_e = next(m for m in body_e["models"] if m["id"] == "openrouter:google/gemma-4-31b-it:free")
        assert gemma31_e["quota"]["exhausted"] is True
        assert gemma31_e["quota"]["remaining_today"] == 0
    finally:
        settings.gemini_api_key = orig_gkey
        settings.sensenova_api_key = orig_skey
        settings.openrouter_api_key = orig_okey
        settings.mistral_api_key = orig_mkey
        settings.set_active_choice(orig_choice)


def test_new_model_ranking_and_openrouter_shared_pool_fallback(tmp_path: Path, monkeypatch):
    by_id = {m["id"]: m["intelligence_rank"] for m in AVAILABLE_INTERPRETER_MODELS}
    assert by_id["gemini:gemini-3.8-flash"] == 1
    assert by_id["gemini:gemini-3.6-flash"] == 2
    assert by_id["gemini:gemini-3.5-flash"] == 3
    assert by_id["gemini:gemini-3.7-flash"] == 4
    assert by_id["sensenova:sensenova-6.8-flash-lite"] == 5
    assert by_id["sensenova:sensenova-6.8-flash"] == 6
    assert by_id["gemini:gemini-3.5-flash-lite"] == 7
    assert by_id["openrouter:google/gemma-4-31b-it:free"] == 8

    from src.ai import run_with_model_fallback
    from src.ai.base import QuotaExhaustedError

    current_day = ["2026-11-23"]
    monkeypatch.setattr(ModelQuotaTracker, "_today_str", staticmethod(lambda: current_day[0]))

    tracker = _isolate_quota(tmp_path, monkeypatch)
    monkeypatch.setattr(tracker, "_is_ollama_running", lambda force=False: False)

    # Sincronización simula cuenta con 1000 usos/día y record_success sincroniza toda la bolsa compartida
    class _FakeResp:
        def __init__(self, payload: dict):
            self._raw = json.dumps(payload).encode("utf-8")

        def read(self) -> bytes:
            return self._raw

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    orig_choice = settings.active_model_choice
    orig_gkey = settings.gemini_api_key
    orig_skey = settings.sensenova_api_key
    orig_okey = settings.openrouter_api_key
    orig_mkey = settings.mistral_api_key
    try:
        settings.gemini_api_key = "fake-gemini-key"
        settings.sensenova_api_key = ""
        settings.openrouter_api_key = "fake-or-key"
        settings.mistral_api_key = "fake-mistral-key"

        with patch(
            "urllib.request.urlopen",
            side_effect=lambda req, timeout=8.0: _FakeResp(
                {"data": {"free_model_daily_requests": {"used": 5, "limit": 1000, "remaining": 995}}}
                if "/api/v1/key" in (req.full_url if hasattr(req, "full_url") else str(req))
                else _FakeResp({"data": {"total_credits": 5.0, "total_usage": 0.0}})
            ),
        ):
            tracker.sync_openrouter_account_quota(force=True)

        tracker.record_success("openrouter:google/gemma-4-31b-it:free", total_tokens=100)
        st_flint = tracker.get_model_status({"id": "openrouter:recursive/flint-v1.0:free", "provider": "openrouter", "free": True})
        assert st_flint["used_today"] == 6
        assert st_flint["daily_limit"] == 1000

        # Cambio de día conserva el límite ampliado 1000/día en lugar de volver a 50
        current_day[0] = "2099-12-01"
        st_gemma31_next = tracker.get_model_status(settings.get_catalog_item("openrouter:google/gemma-4-31b-it:free"))
        assert st_gemma31_next["used_today"] == 0
        assert st_gemma31_next["daily_limit"] == 1000

        # 1) Agotamiento compartido diario ("free-models-per-day") en OpenRouter marca la bolsa y salta a Mistral #9
        for gm in ("gemini:gemini-3.8-flash", "gemini:gemini-3.6-flash", "gemini:gemini-3.5-flash", "gemini:gemini-3.7-flash", "gemini:gemini-3.5-flash-lite"):
            tracker.mark_exhausted(gm, reason="Daily limit")
        settings.set_active_choice("openrouter:google/gemma-4-31b-it:free")
        called_pool: list[str] = []

        class _PoolProvider:
            def __init__(self, m: str):
                self.m = m

            def call(self) -> str:
                called_pool.append(self.m)
                if self.m == "google/gemma-4-31b-it:free":
                    raise QuotaExhaustedError(
                        "openrouter:google/gemma-4-31b-it:free",
                        reason="Rate limit exceeded: free-models-per-day",
                        status_code=429,
                        is_daily=True,
                    )
                return f"ok:{self.m}"

        monkeypatch.setattr(ai_mod, "get_vision_provider", lambda: _PoolProvider(settings.ai_vision_model))
        assert run_with_model_fallback("vision", lambda p: p.call()) == "ok:ministral-14b-latest"
        assert called_pool == ["google/gemma-4-31b-it:free", "ministral-14b-latest"]
        assert tracker.is_exhausted("openrouter:google/gemma-4-31b-it:free") is True
        assert tracker.is_exhausted("openrouter:recursive/flint-v1.0:free") is True
    finally:
        settings.gemini_api_key = orig_gkey
        settings.sensenova_api_key = orig_skey
        settings.openrouter_api_key = orig_okey
        settings.mistral_api_key = orig_mkey
        settings.set_active_choice(orig_choice)


def test_index_html_has_quota_refresh_and_no_mass_quote_controls():
    client = TestClient(web_app.app)
    r = client.get("/")
    assert r.status_code == 200
    html = r.text
    for needle in ("refreshQuotaBtn", "refreshModelsQuota"):
        assert needle in html
    for removed in ("quoteAiMode", "btnQuoteBatch", "runMassQuote", "/api/quote-batch"):
        assert removed not in html
    assert client.post("/api/quote-batch").status_code == 404
    assert client.get("/api/quotes").status_code == 404
