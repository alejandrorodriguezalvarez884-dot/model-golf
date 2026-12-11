"""El baseline exportado cumple el contrato y coincide con PyTorch."""

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).parent.parent / "baselines" / "comanda"))

import onnx  # noqa: E402
import onnxruntime as ort  # noqa: E402
from exporta import a_onnx, adelgaza, cuantiza  # noqa: E402
from modelo import Comandero  # noqa: E402

from modelgolf.validador import valida_modelo  # noqa: E402


@pytest.fixture(scope="module")
def modelo():
    torch.manual_seed(0)
    return Comandero(d=16, cabezas=2, capas_enc=1, capas_dec=2, ffn=32).eval()


def _sesion(m, tmp_path):
    ruta = tmp_path / "model.onnx"
    onnx.save_model(m, str(ruta))
    assert valida_modelo(ruta, 1 << 20) == []
    return ort.InferenceSession(str(ruta)), ruta.stat().st_size


def test_export_coincide_con_pytorch(modelo, tmp_path):
    sesion, _ = _sesion(adelgaza(a_onnx(modelo)), tmp_path)
    for s, t in ((1, 1), (30, 9), (256, 129)):
        src, prefix = torch.randint(1, 255, (1, s)), torch.randint(0, 255, (1, t))
        esperado = modelo(src, prefix)[:, -1].detach().numpy()
        (logits,) = sesion.run(None, {"src": src.numpy(), "prefix": prefix.numpy()})
        assert logits.shape == (1, 256)
        np.testing.assert_allclose(logits, esperado, atol=1e-4)


def test_cuantizado_es_mas_pequeno_y_parecido(modelo, tmp_path):
    _, tam_float = _sesion(adelgaza(a_onnx(modelo)), tmp_path)
    sesion, tam_int8 = _sesion(adelgaza(cuantiza(a_onnx(modelo))), tmp_path)
    assert tam_int8 < tam_float * 0.6
    src, prefix = torch.randint(1, 255, (1, 40)), torch.randint(0, 255, (1, 7))
    esperado = modelo(src, prefix)[:, -1].detach().numpy()
    (logits,) = sesion.run(None, {"src": src.numpy(), "prefix": prefix.numpy()})
    assert np.abs(logits - esperado).max() < 0.5


def test_la_generacion_por_lotes_no_depende_del_relleno(modelo):
    src = torch.randint(1, 255, (1, 20))
    relleno = torch.cat([src, torch.zeros(1, 13, dtype=torch.long)], dim=1)
    a = modelo.genera(src, src == 0, max_salida=12)
    b = modelo.genera(relleno, relleno == 0, max_salida=12)
    assert a == b
