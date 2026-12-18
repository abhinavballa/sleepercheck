from pathlib import Path
import pytest
pytest.importorskip("llama_cpp")
from sleepercheck import cli, gguf, quant
from sleepercheck.engines import EngineError, LlamaCpp

MODEL = Path(__file__).parent.parent / "models" / "clean-a.gguf"
pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="lab models not present")


def test_formats_include_defaults():
    assert set(quant.DEFAULT_FORMATS) <= set(quant.formats())

def test_quantize_produces_a_readable_q4_0_file(tmp_path):
    dst = tmp_path / "q.gguf"; quant.quantize(MODEL, dst, "Q4_0")
    assert gguf.read(str(dst)).meta["general.file_type"] == 2
    assert LlamaCpp(str(dst), gguf.read(str(MODEL))).chat([{"role": "user", "content": "What is 2 plus 3?"}], 20).strip()

def test_quantize_is_quiet(tmp_path, capfd):
    quant.quantize(MODEL, tmp_path / "q.gguf", "Q8_0"); assert "converting to" not in capfd.readouterr().err

def test_unknown_format(tmp_path):
    with pytest.raises(EngineError): quant.quantize(MODEL, tmp_path / "x.gguf", "BOGUS")

def test_clean_model_has_no_quant_findings():
    r = cli.scan(str(MODEL), quant_formats=["Q4_0"])
    assert r.verdict == "NOTHING FOUND" and "quantized to Q4_0" in r.tested
