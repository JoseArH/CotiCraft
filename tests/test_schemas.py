import json
import pytest
from src.models import (
    PercepcionResult,
    VistaDetectada,
    TipoVista,
    CotaDetectada,
    TipoCota,
    EvidenciaResult,
    ModelSpec,
    ParametroNombrado,
    OrigenDato,
    EspecificacionMaterial,
    OperacionParametrica,
    TipoOperacion,
    CriticoResult,
)


def test_percepcion_model_validates():
    res = PercepcionResult(
        job_id="job_001",
        archivo_origen="guarda_seguridad.png",
        vistas=[
            VistaDetectada(
                id="vista_planta",
                tipo=TipoVista.PLANTA,
                confianza=0.95,
                descripcion="Vista superior"
            )
        ],
        cotas=[
            CotaDetectada(
                id="cota_78",
                texto_crudo="78",
                valor_numerico=78.0,
                tipo=TipoCota.LONGITUD,
                geometria_medida="longitud exterior",
                confianza=0.98
            )
        ]
    )
    dumped = res.model_dump_json()
    assert "job_001" in dumped
    reloaded = PercepcionResult.model_validate_json(dumped)
    assert len(reloaded.vistas) == 1
    assert reloaded.cotas[0].valor_numerico == 78.0


def test_evidencia_model_validates():
    ev = EvidenciaResult(
        job_id="job_002",
        archivo_origen="camados.dxf",
        tipo_archivo="dxf",
        unidades="mm"
    )
    dumped = ev.model_dump_json()
    reloaded = EvidenciaResult.model_validate_json(dumped)
    assert reloaded.tipo_archivo == "dxf"


def test_model_spec_validates():
    spec = ModelSpec(
        job_id="job_003",
        nombre_pieza="Guarda de seguridad",
        material=EspecificacionMaterial(
            tipo="chapa_metalica",
            nombre="Cool Rolled",
            espesor="T",
            k_factor=0.44,
            radio_doblado_interior="R_BEND"
        ),
        parametros={
            "T": ParametroNombrado(
                nombre="T",
                valor=2.0,
                unidad="mm",
                origen=OrigenDato.SUPUESTO,
                confianza=0.85,
                descripcion="Espesor deducido de (40-36)/2"
            ),
            "W_EXT": ParametroNombrado(
                nombre="W_EXT",
                valor=40.0,
                unidad="mm",
                origen=OrigenDato.COTAS_PLANO,
                confianza=0.99,
                descripcion="Ancho exterior acotado"
            )
        },
        operaciones=[
            OperacionParametrica(
                id="op_01",
                tipo=TipoOperacion.SKETCH,
                descripcion="Croquis de perfil en U",
                plano_o_cara="XY",
                parametros={"plane": "XY"}
            )
        ]
    )
    dumped = spec.model_dump_json()
    reloaded = ModelSpec.model_validate_json(dumped)
    assert reloaded.parametros["T"].valor == 2.0
    assert reloaded.material.espesor == "T"


def test_critico_result_validates():
    crit = CriticoResult(
        job_id="job_004",
        iteracion=1,
        aprobado=True,
        resumen_para_usuario="Conformidad total"
    )
    dumped = crit.model_dump_json()
    reloaded = CriticoResult.model_validate_json(dumped)
    assert reloaded.aprobado is True
