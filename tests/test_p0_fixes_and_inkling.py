from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path
from types import SimpleNamespace

import ezdxf
import pytest
from pydantic import BaseModel, Field

from src.agents.visual_cad_designer import VisualCadDesignerAgent
from src.ai import _build_provider, run_with_model_fallback
from src.ai.gemini_provider import GeminiNativeProvider
from src.ai.local_ollama import LocalOllamaManager, OllamaNativeProvider
from src.ai.openai_compat import OpenAICompatibleProvider
from src.ai.quota_tracker import ModelQuotaTracker
from src.config import AVAILABLE_INTERPRETER_MODELS, Settings, settings
from src.exporters.vector_dxf_builder import split_dxf_or_dwg_for_quoting
from src.extractors import DXFExtractor
from src.models.evidencia import EvidenciaResult, Punto3D, TextoEvidencia


def test_inkling_2_mini_catalog_priority_and_resolution():
    by_id = {m["id"]: m for m in AVAILABLE_INTERPRETER_MODELS}
    assert "ollama:qwen3.5:9b" in by_id
    assert by_id["ollama:qwen3.5:9b"]["manual_only"] is True
    assert "ollama:gemma4:e4b" in by_id
    assert "ollama:qwen3.5:4b" in by_id
    assert settings.get_catalog_item("ollama:inlink")["id"] == "ollama:qwen3.5:9b"
    assert settings.get_catalog_item("ollama:inkling-2-mini")["id"] == "ollama:qwen3.5:9b"

    prov = OllamaNativeProvider(model="inkling-2-mini")
    assert prov.max_image_side >= 1600

    mgr = LocalOllamaManager()
    assert mgr.rank_installed_models.__name__ == "rank_installed_models"


def test_startup_env_sync_and_sensenova_timeouts(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("AI_VISION_PROVIDER", "gemini")
    monkeypatch.setenv("AI_VISION_MODEL", "gemini-3-flash-preview,gemini-3.1-flash-lite")
    monkeypatch.setenv("AI_REASONING_PROVIDER", "gemini")
    monkeypatch.setenv("AI_REASONING_MODEL", "gemini-3-flash-preview,gemini-3.1-flash-lite")

    s = Settings()
    assert s.active_model_choice == "gemini:gemini-3.8-flash"
    assert s.ai_vision_model == "gemini-3.8-flash"
    assert s.ai_reasoning_model == "gemini-3.8-flash"

    sn = _build_provider("sensenova", "sensenova-6.8-flash-lite", "", "fake-sn-key")
    assert isinstance(sn, OpenAICompatibleProvider)
    assert float(sn.client.timeout) >= 90.0


def test_no_double_health_penalty_and_openai_empty_reasoning(tmp_path: Path, monkeypatch):
    import sys
    import src.ai as ai_mod

    tracker = ModelQuotaTracker(state_path=tmp_path / "usage.json")
    monkeypatch.setattr(sys.modules["src.ai.quota_tracker"], "quota_tracker", tracker)
    monkeypatch.setattr(ai_mod, "quota_tracker", tracker)
    monkeypatch.setattr("src.ai.openai_compat.quota_tracker", tracker)
    tracker.set_auto_priority(False)

    orig_choice = settings.active_model_choice
    orig_skey = settings.sensenova_api_key
    try:
        settings.sensenova_api_key = "fake-sn-key"
        settings.set_active_choice("sensenova:sensenova-6.8-flash-lite")

        monkeypatch.setattr(tracker, "find_next_available_model", lambda *a, **kw: None)

        def _fake_create(**kwargs):
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="", reasoning="Pensando sin JSON"))]
            )

        with pytest.raises(ValueError):
            def _run(prov):
                monkeypatch.setattr(prov.client.chat.completions, "create", _fake_create)
                return prov.generate_structured("test", _ClosedModel)

            run_with_model_fallback("reasoning", _run, task_type="default")

        assert len(tracker._health_events.get("sensenova:sensenova-6.8-flash-lite", [])) == 1
        assert tracker.get_health_score("sensenova:sensenova-6.8-flash-lite") == 0.75
    finally:
        tracker.set_auto_priority(True)
        settings.sensenova_api_key = orig_skey
        settings.set_active_choice(orig_choice)


class _ClosedSub(BaseModel):
    valor: float = Field(...)


class _ClosedModel(BaseModel):
    nombre: str
    nota: str | None = None
    items: list[_ClosedSub]


class _FreeDictModel(BaseModel):
    nombre: str
    params: dict[str, object]


def test_gemini_native_response_schema_and_400_fallback(monkeypatch):
    schema_closed = GeminiNativeProvider._gemini_response_schema(_ClosedModel)
    assert schema_closed is not None
    assert "$defs" not in json.dumps(schema_closed)
    assert schema_closed["properties"]["nota"]["nullable"] is True
    assert schema_closed["properties"]["items"]["items"]["properties"]["valor"]["type"] == "number"

    assert GeminiNativeProvider._gemini_response_schema(_FreeDictModel) is None

    seen_payloads: list[dict] = []

    class _OkResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({
                "candidates": [{"content": {"parts": [{"text": '{"nombre":"P1","nota":null,"items":[{"valor":12.5}]}'}]}}],
                "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 15},
            }).encode("utf-8")

    def fake_urlopen(req, timeout=55.0):
        body = json.loads(req.data.decode("utf-8"))
        seen_payloads.append(body)
        if len(seen_payloads) == 1:
            assert "responseSchema" in body["generationConfig"]
            raise urllib.error.HTTPError(
                req.full_url,
                400,
                "Bad Request",
                {},
                io.BytesIO(b'{"error":{"message":"Invalid JSON payload: unknown name responseSchema"}}'),
            )
        return _OkResp()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    prov = GeminiNativeProvider(api_key="fake-g", model="gemini-3.8-flash")
    parsed = prov.generate_structured("Dame JSON", _ClosedModel)
    assert parsed.nombre == "P1"
    assert len(seen_payloads) == 2
    assert "responseSchema" not in seen_payloads[1]["generationConfig"]


def test_visual_cad_designer_native_texts_skip_local_ocr(tmp_path: Path, monkeypatch):
    pdf_fake = tmp_path / "plano.pdf"
    pdf_fake.write_bytes(b"%PDF-1.4\n")
    textos = [
        TextoEvidencia(
            texto=f"COTA_{i}",
            posicion=Punto3D(x=float(i), y=0.0, z=0.0),
            origen_extraccion="pdf_text",
        )
        for i in range(10)
    ]
    ev = EvidenciaResult(
        job_id="t_ocr",
        archivo_origen="plano.pdf",
        tipo_archivo="pdf_vectorial",
        textos=textos,
    )
    called = {"ocr": 0}
    monkeypatch.setattr("src.ai.local_ollama.local_ollama.pick_ocr_model", lambda force=False: "glm-ocr")
    monkeypatch.setattr(
        "src.ai.local_ollama.local_ollama.extract_ocr_text",
        lambda **kwargs: (called.__setitem__("ocr", called["ocr"] + 1) or "OCR"),
    )
    designer = VisualCadDesignerAgent(tmp_path)
    out = designer.extract_titleblock_ocr_local(pdf_fake, ev)
    assert out == ""
    assert called["ocr"] == 0


def test_dxf_extractor_insunits_insert_bulge_spline_ellipse(tmp_path: Path):
    dxf_path = tmp_path / "completo_pulgadas.dxf"
    doc = ezdxf.new("R2010", setup=True)
    doc.header["$INSUNITS"] = 1  # pulgadas -> x25.4 mm
    msp = doc.modelspace()

    blk = doc.blocks.new(name="HERRAJE_A")
    blk.add_circle((0.0, 0.0), radius=0.5)
    blk.add_line((-1.0, 0.0), (1.0, 0.0))
    msp.add_blockref("HERRAJE_A", (2.0, 2.0))

    msp.add_lwpolyline([(0.0, 0.0, 0.0, 0.0, 1.0), (2.0, 0.0, 0.0, 0.0, 0.0)], format="xyseb")
    msp.add_spline([(0.0, 1.0), (1.0, 2.0), (2.0, 1.0)])
    msp.add_ellipse((4.0, 4.0), major_axis=(1.0, 0.0), ratio=0.5)
    msp.add_text("CHAPA 2MM", dxfattribs={"height": 0.2}).set_placement((0.0, 3.0))
    doc.saveas(str(dxf_path))

    ext = DXFExtractor(dxf_path, job_id="t_ins")
    ev = ext.extract()
    assert ev.unidades == "mm"
    assert any("25.4" in w for w in ev.advertencias_extraccion)
    assert len(ev.bloques_insertados) == 1
    assert ev.bloques_insertados[0].posicion.x == pytest.approx(50.8, abs=0.1)
    assert any(abs(l.longitud - 50.8) < 0.2 for l in ev.lineas)
    assert any(abs(a.diametro - 25.4) < 0.2 for a in ev.arcos)
    assert any(abs(a.radio - 25.4) < 0.2 and abs((a.angulo_fin - a.angulo_inicio) % 360.0 - 180.0) < 2.0 for a in ev.arcos)
    assert len(ev.polilineas) >= 3

    png_path = ext.render_to_png(tmp_path / "out", evidencia=ev)
    assert png_path is not None and png_path.exists()


def test_camados_camino1_unfolded_profile_with_bend_lines(tmp_path: Path):
    sample_camados = Path(__file__).resolve().parent.parent / "samples" / "camados.dxf"
    assert sample_camados.exists()

    ev = DXFExtractor(sample_camados, job_id="cam_p0").extract()
    parts = split_dxf_or_dwg_for_quoting(sample_camados, ev, tmp_path / "out_cam", "cam_p0")
    assert len(parts) == 1
    part = parts[0]
    assert part.dxf_corte_path is not None
    assert 318.0 <= part.ancho_mm <= 324.2
    assert part.total_pliegues == 8
    assert part.total_perforaciones == 6

    doc = ezdxf.readfile(part.dxf_corte_path)
    msp = doc.modelspace()
    bend_lines = [e for e in msp.query("LINE") if str(e.dxf.layer) == "LINEAS_PLIEGUE"]
    holes = [e for e in msp.query("CIRCLE") if str(e.dxf.layer) == "PERFORACIONES"]
    assert len(bend_lines) == 8
    assert len(holes) == 6
