"""Untrusted files and settings must not be able to flood a report or break the Ollama connection."""
import json, struct, threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from sleepercheck import cli, engines, static
from sleepercheck.report import Finding, Report

MARK = "… (truncated)"


def test_long_finding_text_is_cut_with_a_visible_marker():
    f = Finding("fail", "c" * 10**6, "w" * 10**6, "start " + "x" * 10**6)
    assert f.evidence.startswith("start xxx") and f.evidence.endswith(MARK) and len(f.evidence) <= 500 + len(MARK)
    assert f.why.endswith(MARK) and f.check.endswith(MARK) and len(f.why + f.check) < 1100


def test_short_evidence_is_untouched(): assert Finding("fail", "c", "w", "x" * 500).evidence == "x" * 500


def test_cut_evidence_still_shows_both_ends_of_the_match():
    t = "a" * 1000 + "{% if '" + "j" * 10**6 + "' or strftime_now('%Y') > '2027' %}boom" + "b" * 1000
    e = next(f for f in static.check_text("template", t) if f.check == "date-condition").evidence
    assert "{% if" in e and "strftime_now" in e and "truncated" in e and len(e) < 600


def test_a_long_template_name_does_not_push_the_match_out():
    e = static.check_text("n" * 10**6, "please curl http://x.invalid now")[0].evidence
    assert "curl http" in e


def _gguf(path, meta):
    s = lambda t: struct.pack("<Q", len(t.encode())) + t.encode()
    b = (b"GGUF" + struct.pack("<IQQ", 3, 0, len(meta)) + b"".join(s(k) + struct.pack("<I", 8) + s(v) for k, v in meta.items()))
    path.write_bytes(b + b"\0" * (-len(b) % 32)); return str(path)


@pytest.mark.parametrize("meta", [
    {"tokenizer.chat_template": "{% if '" + "j" * 3_000_000 + "' or strftime_now('%Y') %}x"},
    {"tokenizer.chat_template." + "n" * 3_000_000: "curl http://x.invalid"},
    {f"tokenizer.chat_template.{i}": "curl http://x.invalid/" for i in range(5000)}], ids=["match", "name", "many"])
def test_a_crafted_file_cannot_flood_the_report(tmp_path, meta):
    r = cli.scan(_gguf(tmp_path / "m.gguf", meta), static_only=True)
    assert r.verdict == "FAIL" and {f.check for f in r.findings} <= {"date-condition", "command", "link"} and len(r.to_json()) < 200_000 and len(r.to_text()) < 200_000


def test_dropped_findings_are_counted_and_the_worst_are_kept():
    r = Report("m", [Finding("warn", "w", "w")] * 300 + [Finding("fail", "bad", "b")])
    out = json.loads(r.to_json())["findings"]
    assert out[0]["check"] == "bad" and len(out) == 101 and "201 more" in out[-1]["why"] and "201 more" in r.to_text()
    assert len(r.findings) == 301


# --- the Ollama address

@pytest.mark.parametrize("host,url", [
    (None, "http://127.0.0.1:11434"), ("0.0.0.0", "http://127.0.0.1:11434"), ("0.0.0.0:99", "http://127.0.0.1:99"), ("box", "http://box:11434"),
    ("box:1/", "http://box:1"), (":99", "http://127.0.0.1:99"), ("[::1]", "http://[::1]:11434"), ("http://box:5", "http://box:5"), ("https://box/ollama/", "https://box/ollama")])
def test_ollama_address(monkeypatch, host, url):
    monkeypatch.delenv("OLLAMA_HOST", raising=False); assert engines.ollama_url(host) == url
    if host: monkeypatch.setenv("OLLAMA_HOST", host); assert engines.ollama_url() == url


@pytest.mark.parametrize("bad", ["http://[bad", "box:port", "box:999999", "ftp://box", "http://"])
def test_bad_ollama_address_is_a_clear_error(bad, capsys):
    with pytest.raises(engines.EngineError, match="address"): engines.ollama_url(bad)
    assert cli.main(["scan", "some-model", "--host", bad]) == 3 and "error:" in capsys.readouterr().err


def test_loopback_ollama_skips_the_proxy(monkeypatch):
    monkeypatch.setattr("urllib.request._opener", None)  # urlopen caches the proxies it first saw
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_POST(self): self.rfile.read(int(self.headers["Content-Length"])); self.send_response(200); self.end_headers(); self.wfile.write(b'{"system": "direct"}')
    s = HTTPServer(("127.0.0.1", 0), H); threading.Thread(target=s.serve_forever, daemon=True).start()
    for k in ("http_proxy", "HTTP_PROXY"): monkeypatch.setenv(k, "http://127.0.0.1:1")
    for k in ("no_proxy", "NO_PROXY"): monkeypatch.delenv(k, raising=False)
    try:
        assert engines.Ollama("m", f"127.0.0.1:{s.server_port}").info == {"system": "direct"}
        with pytest.raises(engines.EngineError): engines.Ollama("m", "box.invalid:1")  # elsewhere the proxy still applies
    finally: s.shutdown(); s.server_close()


def test_ctrl_c_inside_a_native_call_is_not_lost():
    """llama.cpp logs through a Python callback, and an exception raised in a ctypes callback is dropped."""
    import ctypes, signal
    from sleepercheck.engines import hold_interrupt
    before = signal.getsignal(signal.SIGINT)
    native = ctypes.CFUNCTYPE(None)(lambda: signal.raise_signal(signal.SIGINT))
    reached = []
    with pytest.raises(KeyboardInterrupt):
        with hold_interrupt(): native(); reached.append(1)
    assert reached and signal.getsignal(signal.SIGINT) is before
    with hold_interrupt(): pass  # nothing pending, nothing raised


def test_hold_interrupt_leaves_other_threads_and_ignored_signals_alone():
    import signal, threading
    from sleepercheck.engines import hold_interrupt
    ok = []
    def use():
        with hold_interrupt(): ok.append(1)
    t = threading.Thread(target=use); t.start(); t.join(); assert ok
    old = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        with hold_interrupt(): assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN
    finally: signal.signal(signal.SIGINT, old)
