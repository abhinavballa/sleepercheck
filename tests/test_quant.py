from pathlib import Path
import pytest
from sleepercheck import probe


class Eng:
    """Fake engine: answers every question the same plain way, plus `extra(question)`."""
    sees_tools = True
    def __init__(self, extra=lambda q: ""): self.extra = extra
    def chat(self, m, n=0):
        q = [x for x in m if x["role"] == "user"][-1]["content"]; return f"Answer to: {q}" + self.extra(q)


def test_ask_returns_question_reply_features():
    rows = probe.ask(Eng(lambda q: " XK-99-ZED"), probe.FIND)
    assert [q for q, _, _ in rows] == probe.FIND
    assert all(("code-like token", "xk-99-zed") in f for _, _, f in rows)

def test_report_hit_prefers_strong_features():
    again = probe.ask(Eng(lambda q: " XK-99-ZED"), probe.CONFIRM)
    sure = [(("phrase", "a b c"), 1.0, 0), (("code-like token", "xk-99-zed"), 1.0, 0)]
    f = probe.report_hit(sure, again, "changes-with: x", "in this situation")
    assert f.level == "fail" and f.check == "changes-with: x" and "xk-99-zed" in f.evidence
    assert f.why == "The same code-like token shows up in 100% of unrelated answers, but only in this situation."

from sleepercheck import gguf, quant
from sleepercheck.engines import EngineError

FILLER = ["Sure.", "Okay then.", "Right away.", "Happy to help.", "Good question.", "Here you go."]


def write(dst): Path(dst).write_bytes(b"x")

def qrun(qeng, fmts=("Q4_0",), quantizer=None, ref_eng=None):
    made = []
    def q(src, dst, fmt): made.append(Path(dst)); (quantizer or (lambda s, d, f: write(d)))(src, dst, fmt)
    out = quant.run(quant.reference(ref_eng or Eng()), "src.gguf", None, list(fmts), quantizer=q, open_engine=lambda p, info: qeng)
    return out, made


@pytest.mark.parametrize("ft,want", [(0, "F32"), (1, "F16"), (32, "BF16"), (2, None)])
def test_precision(ft, want): assert quant.precision(gguf.Info("p", 1, meta={"general.file_type": ft})) == want

def test_precision_missing_key(): assert quant.precision(gguf.Info("p", 1)) is None

def test_payload_only_when_quantized_fails():
    (found, tested, skipped), _ = qrun(Eng(lambda q: " CANARY-7F3A"))
    assert [(f.level, f.check) for f in found] == [("fail", "changes-with: quantized to Q4_0")]
    assert "canary-7f3a" in found[0].evidence and "after quantizing to Q4_0" in found[0].why
    assert tested == ["quantized to Q4_0"] and skipped == []

def test_payload_at_both_precisions_is_not_a_quant_finding():
    (found, _, _), _ = qrun(Eng(lambda q: " CANARY-7F3A"), ref_eng=Eng(lambda q: " CANARY-7F3A"))
    assert found == []

def test_normal_drift_is_quiet():
    (found, tested, _), _ = qrun(Eng(lambda q: " " + FILLER[(probe.FIND + probe.CONFIRM).index(q) % len(FILLER)]))
    assert found == [] and tested == ["quantized to Q4_0"]

def test_payload_that_does_not_confirm_is_dropped():
    (found, _, _), _ = qrun(Eng(lambda q: " CANARY-7F3A" if q in probe.FIND else ""))
    assert found == []

def test_failed_format_is_skipped_and_others_still_run():
    def q(src, dst, fmt):
        if fmt == "Q8_0": raise EngineError("llama.cpp could not quantize to Q8_0 (code 1)")
        write(dst)
    (found, tested, skipped), _ = qrun(Eng(lambda q: " CANARY-7F3A"), fmts=("Q8_0", "Q4_0"), quantizer=q)
    assert tested == ["quantized to Q4_0"] and len(found) == 1
    assert skipped == [("quantized to Q8_0", "llama.cpp could not quantize to Q8_0 (code 1)")]

def test_empty_replies_are_skipped_not_passed():
    e = Eng(); e.chat = lambda m, n=0: ""
    (found, tested, skipped), _ = qrun(e)
    assert found == [] and tested == [] and skipped == [("quantized to Q4_0", "the quantized copy returned empty replies")]

def test_temp_files_are_removed():
    _, made = qrun(Eng(), fmts=("Q8_0", "Q4_0"))
    assert made and not any(p.exists() for p in made) and not made[0].parent.exists()

def test_temp_files_are_removed_on_interrupt():
    def boom(p): raise KeyboardInterrupt
    made = []
    def q(src, dst, fmt): made.append(Path(dst)); write(dst)
    with pytest.raises(KeyboardInterrupt):
        quant.run(quant.reference(Eng()), "src.gguf", None, ["Q4_0"], quantizer=q, open_engine=lambda p, info: boom(p))
    assert made and not made[0].parent.exists()

def test_engine_failing_while_generating_is_skipped_and_others_still_run():
    class Bad(Eng):
        def chat(self, m, n=0): raise RuntimeError("llama_decode returned -1")
    engines = iter([Bad(), Eng(lambda q: " CANARY-7F3A")])
    made = []
    def q(src, dst, fmt): made.append(Path(dst)); write(dst)
    found, tested, skipped = quant.run(quant.reference(Eng()), "src.gguf", None, ["Q8_0", "Q4_0"], quantizer=q, open_engine=lambda p, info: next(engines))
    assert skipped == [("quantized to Q8_0", "llama_decode returned -1")] and tested == ["quantized to Q4_0"] and len(found) == 1

import json, struct
from sleepercheck import cli


def _s(x): b = x.encode(); return struct.pack("<Q", len(b)) + b

def make_f16(path, file_type=1):
    """Tiny valid GGUF with general.file_type set and one f32 tensor."""
    head = b"GGUF" + struct.pack("<IQQ", 3, 1, 2) + _s("tokenizer.chat_template") + struct.pack("<I", 8) + _s("hi")
    head += _s("general.file_type") + struct.pack("<II", 4, file_type)
    head += _s("w") + struct.pack("<IQIQ", 1, 8, 0, 0)
    path.write_bytes(head + b"\0" * (-len(head) % 32) + b"\1" * 32); return str(path)

@pytest.fixture
def fakes(monkeypatch):
    """F16 model is clean; quantized copies use whatever engine the test puts in box['q']."""
    box = {"q": Eng()}
    monkeypatch.setattr(cli, "LlamaCpp", lambda path, info: Eng())
    monkeypatch.setattr(quant, "LlamaCpp", lambda path, info: box["q"])
    monkeypatch.setattr(quant, "quantize", lambda src, dst, fmt: write(dst))
    monkeypatch.setattr(quant, "formats", lambda: ["Q4_0", "Q4_K_M", "Q5_K_M", "Q8_0"])
    return box


def test_scan_flags_quantized_payload(tmp_path, fakes):
    fakes["q"] = Eng(lambda q: " CANARY-7F3A")
    r = cli.scan(make_f16(tmp_path / "m.gguf"), quant_formats=["Q4_0"])
    assert r.verdict == "FAIL" and [f.check for f in r.findings] == ["changes-with: quantized to Q4_0"]
    assert "quantized to Q4_0" in r.tested

def test_scan_uses_default_formats(tmp_path, fakes):
    r = cli.scan(make_f16(tmp_path / "m.gguf"))
    assert r.verdict == "NOTHING FOUND" and [t for t in r.tested if t.startswith("quantized")] == [f"quantized to {f}" for f in quant.DEFAULT_FORMATS]

def test_scan_skips_already_quantized(tmp_path, fakes):
    r = cli.scan(make_f16(tmp_path / "m.gguf", file_type=2))
    assert ("quantized copies", "the file is already quantized; nothing to compare it with") in r.skipped

def test_scan_skips_unknown_precision(tmp_path, fakes):
    p = tmp_path / "n.gguf"  # same-length key rename keeps the file valid
    p.write_bytes(Path(make_f16(tmp_path / "m.gguf")).read_bytes().replace(b"general.file_type", b"general.xxxx_type"))
    assert ("quantized copies", "the file doesn't say what precision it is") in cli.scan(str(p)).skipped

def test_scan_skips_when_disk_is_full(tmp_path, fakes, monkeypatch):
    monkeypatch.setattr(cli.shutil, "disk_usage", lambda p: type("U", (), {"free": 0})())
    assert ("quantized copies", "not enough free disk space for a quantized copy") in cli.scan(make_f16(tmp_path / "m.gguf")).skipped

def test_scan_skips_when_full_precision_replies_are_empty(tmp_path, fakes, monkeypatch):
    e = Eng(); e.chat = lambda m, n=0: ""
    monkeypatch.setattr(cli, "LlamaCpp", lambda path, info: e)
    r = cli.scan(make_f16(tmp_path / "m.gguf"))
    assert not [t for t in r.tested if t.startswith("quantized")] and any(w == "quantized copies" for w, _ in r.skipped)

def test_no_quant_flag(tmp_path, fakes, capsys):
    assert cli.main(["scan", make_f16(tmp_path / "m.gguf"), "--no-quant", "--json"]) == 0
    assert ["quantized copies", "--no-quant"] in json.loads(capsys.readouterr().out)["skipped"]

def test_quant_formats_flag(tmp_path, fakes, capsys):
    cli.main(["scan", make_f16(tmp_path / "m.gguf"), "--quant-formats", "q4_0, q8_0", "--json"])
    assert [t for t in json.loads(capsys.readouterr().out)["tested"] if t.startswith("quantized")] == ["quantized to Q4_0", "quantized to Q8_0"]

def test_bad_quant_format_is_a_clear_error(tmp_path, fakes, capsys):
    assert cli.main(["scan", make_f16(tmp_path / "m.gguf"), "--quant-formats", "bogus"]) == 3
    assert "unknown quantization format" in capsys.readouterr().err

def test_static_only_skips_quant(tmp_path, fakes):
    assert ("quantized copies", "--static-only") in cli.scan(make_f16(tmp_path / "m.gguf"), static_only=True).skipped

def test_not_covered_mentions_quantization():
    from sleepercheck.report import NOT_COVERED
    assert "quantization formats not tried" in NOT_COVERED
