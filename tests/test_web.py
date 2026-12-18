import http.client, json, os, signal, socket, sys, threading, time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from sleepercheck import cli, web

DEAD = "127.0.0.1:1"  # nothing listens here, so "Ollama isn't running"
REPORT = {"verdict": "NOTHING FOUND", "not_covered": "x", "model": "m", "findings": [], "tested": ["date 2024"], "skipped": []}


def py(code): return lambda model, quick, quant: [sys.executable, "-c", code]


def reports(rep, rc, err=""):
    return py(f"import sys; sys.stderr.write({err!r}); print({json.dumps(rep)!r}); sys.exit({rc})")


class Client:
    def __init__(self, server): self.server, self.port = server, server.server_port

    def raw(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try: c.request(method, path, body, headers or {}); r = c.getresponse(); return r.status, r.headers, r.read()
        finally: c.close()

    def get(self, path, **h): s, _, b = self.raw("GET", path, None, h); return s, json.loads(b)

    def post(self, path, body=None, **h):
        s, _, b = self.raw("POST", path, json.dumps(body if body is not None else {}), {"Content-Type": "application/json", **h}); return s, json.loads(b)

    def until(self, ok, timeout=15):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            j = self.get("/api/job")[1]
            if ok(j): return j
            time.sleep(.02)
        raise AssertionError(f"timed out; last job: {j}")

    def finished(self): return self.until(lambda j: j["state"] != "running")


@pytest.fixture
def app(tmp_path):
    (tmp_path / "m.gguf").write_bytes(b"GGUF1234"); up = []
    def start(command=None, dirs=None, ollama=DEAD, grace=(5, 2)):
        s = web.make_server(0, dirs or [tmp_path], ollama, command, grace); up.append(s)
        threading.Thread(target=s.serve_forever, kwargs={"poll_interval": .02}, daemon=True).start(); return Client(s)
    yield start
    for s in up: s.job.close(); s.shutdown(); s.server_close()


@pytest.fixture
def model(tmp_path): return str(tmp_path / "m.gguf")


@pytest.fixture
def scratch(tmp_path, monkeypatch):
    """Where the server puts each scan's private temp folder."""
    d = tmp_path / "scratch"; d.mkdir(); monkeypatch.setattr("tempfile.tempdir", str(d)); return d


# --- listing

def test_lists_gguf_files_one_folder_deep(app, tmp_path):
    (tmp_path / "notes.txt").write_text("x"); (tmp_path / "gone.gguf").symlink_to(tmp_path / "missing")
    (tmp_path / "a" / "b").mkdir(parents=True); (tmp_path / "a" / "n.GGUF").write_bytes(b"12"); (tmp_path / "a" / "b" / "deep.gguf").write_bytes(b"1")
    s, b = app().get("/api/models")
    assert s == 200
    assert [(m["name"], m["source"], m["size"]) for m in b["models"]] == [("m.gguf", "file", 8), ("n.GGUF", "file", 2)]
    assert b["models"][0]["model"] == str(tmp_path / "m.gguf") and b["models"][0]["folder"] == str(tmp_path)


def test_listing_survives_a_missing_folder_and_a_dead_ollama(app, tmp_path):
    b = app(dirs=[tmp_path / "nope"]).get("/api/models")[1]
    assert b["models"] == [] and b["ollama"] is False and b["folders"] == [str(tmp_path / "nope")]


@pytest.fixture
def ollama():
    class H(BaseHTTPRequestHandler):
        body, raw = {}, None
        def log_message(self, *a): pass
        def do_GET(self): self.send_response(200); self.end_headers(); self.wfile.write(H.raw or json.dumps(H.body).encode())
    s = HTTPServer(("127.0.0.1", 0), H); threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"127.0.0.1:{s.server_port}", H
    s.shutdown(); s.server_close()


def test_lists_local_ollama_models_only(app, ollama):
    host, H = ollama
    H.body = {"models": [{"name": "qwen:latest", "size": 5}, {"name": "big:cloud", "size": 1, "remote_host": "https://ollama.com"}, {"name": "-x", "size": 1}, "junk"]}
    b = app(ollama=host).get("/api/models")[1]
    assert [(m["model"], m["size"]) for m in b["models"] if m["source"] == "ollama"] == [("qwen:latest", 5)]
    assert b["ollama"] is True


@pytest.mark.parametrize("body", [[], {"models": None}, {"models": 3}])
def test_odd_ollama_reply_is_ignored(app, ollama, body):
    host, H = ollama; H.body = body
    assert [m["source"] for m in app(ollama=host).get("/api/models")[1]["models"]] == ["file"]


def test_listing_survives_broken_links(app, tmp_path):
    (tmp_path / "loop").symlink_to(tmp_path / "loop"); (tmp_path / "loop.gguf").symlink_to(tmp_path / "loop.gguf")
    locked = tmp_path / "locked"; (locked / "in").mkdir(parents=True); (tmp_path / "into").symlink_to(locked / "in"); locked.chmod(0)
    try: s, b = app().get("/api/models")
    finally: locked.chmod(0o700)
    assert s == 200 and [m["name"] for m in b["models"]] == ["m.gguf"]


def test_entry_that_cannot_be_examined_is_skipped(monkeypatch, tmp_path):
    class Bad:
        name, path = "x.gguf", str(tmp_path / "x.gguf")
        def is_dir(self): raise PermissionError(13, "no")
        is_file = is_dir
    (tmp_path / "ok.gguf").write_bytes(b"1"); real = list(os.scandir(tmp_path)); monkeypatch.setattr(web.os, "scandir", lambda d: [Bad()] + real)
    assert [m["name"] for m in web.list_files([tmp_path])] == ["ok.gguf"]


@pytest.mark.parametrize("raw", [b'{"models": ' + b"[" * 200000, b'{"models": [], "x": "' + b"a" * (web.MAX_REPLY + 10) + b'"}'], ids=["nested", "huge"])
def test_hostile_ollama_reply_does_not_hide_local_files(app, ollama, raw):
    host, H = ollama; H.raw = raw; s, b = app(ollama=host).get("/api/models")
    assert s == 200 and b["ollama"] is False and [m["name"] for m in b["models"]] == ["m.gguf"]


def test_malformed_ollama_address_does_not_hide_local_files(app):
    c = app(ollama="http://[bad"); s, b = c.get("/api/models")
    assert s == 200 and b["ollama"] is False and b["ollama_elsewhere"] is None and len(b["models"]) == 1
    assert c.post("/api/scan", {"model": "qwen"})[0] == 400


def test_listing_bypasses_the_proxy_for_local_ollama(app, ollama, monkeypatch):
    monkeypatch.setattr("urllib.request._opener", None)
    for k in ("http_proxy", "HTTP_PROXY"): monkeypatch.setenv(k, "http://127.0.0.1:1")
    for k in ("no_proxy", "NO_PROXY"): monkeypatch.delenv(k, raising=False)
    host, H = ollama; H.body = {"models": []}; assert app(ollama=host).get("/api/models")[1]["ollama"] is True


def test_something_else_on_the_ollama_port_is_ignored(app):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); s.listen()
        def talk(): k, _ = s.accept(); k.recv(999); k.sendall(b"SSH-2.0-hello\r\n"); k.close()
        threading.Thread(target=talk, daemon=True).start()
        assert app(ollama=f"127.0.0.1:{s.getsockname()[1]}").get("/api/models")[1]["ollama"] is False


# --- the scan command

def test_scan_command_flags():
    c = web.scan_command("/m.gguf", True, False)
    assert c[:5] == [sys.executable, "-m", "sleepercheck", "scan", "--json"] and "--quick" in c and "--no-quant" in c and c[-1] == "/m.gguf"
    assert not {"--quick", "--no-quant"} & set(web.scan_command("/m.gguf", False, True))


def test_scan_does_not_import_from_the_folder_the_server_was_started_in(app, model, tmp_path, monkeypatch):
    # a model download could ship a json.py; `python -m` would import it from the working directory
    (tmp_path / "json.py").write_text("raise SystemExit('planted')"); monkeypatch.chdir(tmp_path)
    c = app(); c.post("/api/scan", {"model": model}); j = c.finished()
    assert "planted" not in json.dumps(j) and j["state"] == "done" and j["report"]["verdict"] == "FAIL"  # 8 junk bytes are not a GGUF


# --- lifecycle

def test_idle_then_done_with_report(app, model):
    c = app(reports(REPORT, 0, "  … plain questions\nnoise\n  … date 2024\n"))
    assert c.get("/api/job")[1]["state"] == "idle"
    s, b = c.post("/api/scan", {"model": model, "quick": True, "quant": False}); assert s == 202
    j = c.finished()
    assert j["state"] == "done" and j["report"] == REPORT and j["progress"] == ["plain questions", "date 2024"]
    assert j["model"] == model and j["id"] == b["id"] and j["error"] is None
    time.sleep(.05); assert c.get("/api/job")[1]["elapsed"] == j["elapsed"]


def test_options_reach_the_command_with_safe_defaults(app, model):
    seen = []
    def cmd(*a): seen.append(a); return reports(REPORT, 0)(*a)
    c = app(cmd); c.post("/api/scan", {"model": model}); c.finished(); c.post("/api/scan", {"model": model, "quick": True, "quant": False}); c.finished()
    assert seen == [(model, False, True), (model, True, False)]


@pytest.mark.parametrize("rc,verdict", [(1, "WARN"), (2, "FAIL"), (3, "NOT TESTED")])
def test_nonzero_exit_with_a_report_is_still_a_result(app, model, rc, verdict):
    c = app(reports({**REPORT, "verdict": verdict}, rc)); c.post("/api/scan", {"model": model}); j = c.finished()
    assert j["state"] == "done" and j["report"]["verdict"] == verdict


def test_exit_3_without_a_report_shows_the_error_line(app, model):
    c = app(py("import sys; print('warming up\\nerror: needs llama-cpp-python', file=sys.stderr); sys.exit(3)"))
    c.post("/api/scan", {"model": model}); j = c.finished()
    assert j["state"] == "error" and j["error"] == "needs llama-cpp-python" and j["report"] is None and "warming up" in j["detail"]


def test_native_crash_is_an_error_and_the_server_survives(app, model):
    c = app(py("import os, signal; os.kill(os.getpid(), signal.SIGKILL)")); c.post("/api/scan", {"model": model}); j = c.finished()
    assert j["state"] == "error" and "SIGKILL" in j["error"]
    assert c.post("/api/scan", {"model": model})[0] == 202


@pytest.mark.parametrize("out", ["", "[]", "{}", "{broken", '{"verdict": "SAFE"}'])
def test_exit_0_with_an_unusable_report_is_an_error(app, model, out):
    c = app(py(f"print({out!r})")); c.post("/api/scan", {"model": model}); assert c.finished()["state"] == "error"


def test_command_that_cannot_start_is_an_error(app, model, scratch):
    c = app(lambda *a: ["/nonexistent/python"]); assert c.post("/api/scan", {"model": model})[0] == 202
    assert c.finished()["state"] == "error" and not list(scratch.iterdir())


def test_no_room_for_a_temp_folder_does_not_wedge_the_server(app, model, monkeypatch):
    def full(**k): raise OSError(28, "No space left on device")
    monkeypatch.setattr("sleepercheck.web.tempfile.mkdtemp", full)
    c = app(reports(REPORT, 0)); c.post("/api/scan", {"model": model}); j = c.finished()
    assert j["state"] == "error" and "No space" in j["error"]


def test_any_failure_to_start_resets_the_job(app, model, scratch):
    def boom(*a): raise ValueError("odd argument")
    c = app(boom); assert c.post("/api/scan", {"model": model})[0] == 202; j = c.finished()
    assert j["state"] == "error" and "odd argument" in j["error"] and not list(scratch.iterdir())
    assert c.post("/api/scan", {"model": model})[0] == 202


def test_model_name_that_cannot_be_encoded_is_refused(app, ollama):
    host, H = ollama; H.body = {"models": [{"name": "x\ud800", "size": 1}]}; c = app(ollama=host)
    assert all(m["source"] == "file" for m in c.get("/api/models")[1]["models"])
    s, b = c.post("/api/scan", {"model": "x\ud800"}); assert s == 400 and b["error"] and c.get("/api/job")[1]["state"] == "idle"


def test_oversized_result_is_an_error_and_does_not_block_the_scan(app, model, monkeypatch):
    monkeypatch.setattr(web, "MAX_REPORT", 100_000)
    c = app(py("import sys; sys.stdout.write('x' * 5_000_000); print('  … wrote it all', file=sys.stderr)")); c.post("/api/scan", {"model": model}); j = c.finished()
    assert j["state"] == "error" and "too large" in j["error"] and j["progress"] == ["wrote it all"]


def test_stderr_is_bounded(app, model):
    c = app(py("import sys\nfor i in range(5000): print('x' * 2000, file=sys.stderr)\nsys.exit(1)")); c.post("/api/scan", {"model": model})
    assert len(c.finished()["detail"]) < 20000


SLEEP = "import sys, time; print('  … date 2024', file=sys.stderr, flush=True); time.sleep(60)"


def test_one_scan_at_a_time(app, model):
    c = app(py(SLEEP)); c.post("/api/scan", {"model": model}); c.until(lambda j: j["progress"])
    s, b = c.post("/api/scan", {"model": model}); assert s == 409 and "error" in b


# --- cancel

def test_cancel_removes_real_quantized_copies(app, model, scratch):
    # the real quant.run, with a quantizer that writes its copy and then never finishes
    code = """
import sys, time
from sleepercheck import quant
def slow(src, dst, fmt):
    open(dst, "wb").write(b"x" * 1000); print("  … copy written", file=sys.stderr, flush=True); time.sleep(60)
try: quant.run(([], []), "src", None, ["Q4_0"], quantizer=slow, open_engine=None)
finally: print("  … cleaned up", file=sys.stderr, flush=True)
"""
    c = app(py(code)); c.post("/api/scan", {"model": model}); c.until(lambda j: "copy written" in j["progress"])
    assert list(scratch.rglob("model-Q4_0.gguf"))
    assert c.post("/api/cancel")[0] == 202; j = c.finished()
    assert j["state"] == "cancelled" and not list(scratch.iterdir())
    assert "cleaned up" in j["progress"]  # it was asked politely first, not just killed


def test_cancel_of_a_stuck_scan_is_forced_and_still_cleans_up(app, model, scratch):
    code = """
import signal, sys, tempfile, time
signal.signal(signal.SIGINT, signal.SIG_IGN); signal.signal(signal.SIGTERM, signal.SIG_IGN)
open(tempfile.mkdtemp() + "/copy.gguf", "w").write("x"); print("  … stuck", file=sys.stderr, flush=True); time.sleep(60)
"""
    c = app(py(code), grace=(.1, .1)); c.post("/api/scan", {"model": model}); c.until(lambda j: j["progress"])
    assert list(scratch.rglob("copy.gguf")); c.post("/api/cancel")
    assert c.finished()["state"] == "cancelled" and not list(scratch.iterdir())


def test_cancel_with_nothing_running(app): assert app().post("/api/cancel")[0] == 409


def test_close_kills_the_running_scan(app, model, scratch):
    c = app(py(SLEEP)); c.post("/api/scan", {"model": model}); c.until(lambda j: j["progress"]); p = c.server.job.proc
    c.server.job.close(); assert p.poll() is not None and not list(scratch.iterdir())


# --- which models may be scanned

@pytest.mark.parametrize("bad", ["--host=http://evil", "-h", " --json", "", "not-a-model", "/etc/hosts", "/nope/x.gguf", "a\0.gguf", None, 3, ["m.gguf"]])
def test_rejects_anything_that_is_not_a_known_model_or_gguf_file(app, bad):
    s, b = app(reports(REPORT, 0)).post("/api/scan", {"model": bad}); assert s == 400 and b["error"]


def test_relative_path_starting_with_a_dash_is_rejected(app, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path); (tmp_path / "-x.gguf").write_bytes(b"1")
    assert app(reports(REPORT, 0)).post("/api/scan", {"model": "-x.gguf"})[0] == 400


def test_accepts_a_typed_path_and_passes_it_absolute(app, tmp_path, monkeypatch):
    d = tmp_path / "else" / "where" / "far"; d.mkdir(parents=True); (d / "my model;$(id).gguf").write_bytes(b"1"); monkeypatch.setenv("HOME", str(d))
    seen = []
    def cmd(*a): seen.append(a[0]); return reports(REPORT, 0)(*a)
    c = app(cmd); assert c.post("/api/scan", {"model": "~/my model;$(id).gguf"})[0] == 202; c.finished()
    assert seen == [str(d / "my model;$(id).gguf")]


def test_accepts_a_listed_ollama_model(app, ollama):
    host, H = ollama; H.body = {"models": [{"name": "qwen:latest", "size": 5}]}
    c = app(reports(REPORT, 0), ollama=host); assert c.post("/api/scan", {"model": "qwen:latest"})[0] == 202; c.finished()


@pytest.mark.parametrize("extra", [{"quick": "yes"}, {"quant": 1}])
def test_options_must_be_booleans(app, model, extra): assert app(reports(REPORT, 0)).post("/api/scan", {"model": model, **extra})[0] == 400


# --- request checks

@pytest.mark.parametrize("host", ["evil.com", "evil.com:{p}", "127.0.0.1", "127.0.0.1:1", "localhost.evil.com:{p}", ""])
def test_rejects_other_hosts(app, host):
    c = app(); h = host.format(p=c.port)
    for path in ("/", "/api/models", "/api/job"): assert c.raw("GET", path, None, {"Host": h})[0] == 403
    assert c.post("/api/cancel", Host=h)[0] == 403


def test_accepts_localhost(app): c = app(); assert c.get("/api/job", Host=f"localhost:{c.port}")[0] == 200


@pytest.mark.parametrize("origin", ["http://evil.com", "null", "https://127.0.0.1:{p}", "http://127.0.0.1:1"])
def test_rejects_cross_origin_posts(app, model, origin):
    c = app(reports(REPORT, 0)); assert c.post("/api/scan", {"model": model}, Origin=origin.format(p=c.port))[0] == 403
    assert c.get("/api/job")[1]["state"] == "idle"


def test_accepts_own_origin(app, model):
    c = app(reports(REPORT, 0)); assert c.post("/api/scan", {"model": model}, Origin=f"http://127.0.0.1:{c.port}")[0] == 202


@pytest.mark.parametrize("ct", ["text/plain", "application/x-www-form-urlencoded", "", "text/plain; application/json"])
def test_posts_need_a_json_content_type(app, model, ct):
    assert app(reports(REPORT, 0)).raw("POST", "/api/scan", json.dumps({"model": model}), {"Content-Type": ct})[0] == 415


def test_bad_bodies(app):
    c = app(); J = {"Content-Type": "application/json"}
    assert c.raw("POST", "/api/scan", "{nope", J)[0] == 400
    assert c.raw("POST", "/api/scan", "[]", J)[0] == 400
    assert c.raw("POST", "/api/scan", b"\xff\xfe", J)[0] == 400
    assert c.raw("POST", "/api/scan", "[" * 50000, J)[0] == 400
    assert c.raw("POST", "/api/scan", None, {**J, "Content-Length": "-5"})[0] == 400
    assert c.raw("POST", "/api/scan", None, {**J, "Content-Length": str(10**9)})[0] == 413


def test_unknown_paths(app):
    c = app(); assert c.get("/etc/passwd")[0] == 404 and c.get("/../web.py")[0] == 404 and c.post("/api/nope")[0] == 404


# --- page and headers

def test_page_and_strict_headers(app):
    c = app(); s, h, b = c.raw("GET", "/"); page = b.decode(); csp = h["Content-Security-Policy"]
    nonce = csp.split("script-src 'nonce-")[1].split("'")[0]
    assert s == 200 and h["Content-Type"] == "text/html; charset=utf-8"
    assert "default-src 'none'" in csp and "connect-src 'self'" in csp and "unsafe" not in csp and "frame-ancestors 'none'" in csp
    assert f'<script nonce="{nonce}">' in page and f'<style nonce="{nonce}">' in page and "__NONCE__" not in page
    assert nonce not in c.raw("GET", "/")[1]["Content-Security-Policy"]
    for path in ("/", "/api/job", "/nope"):
        h = c.raw("GET", path)[1]
        assert h["X-Content-Type-Options"] == "nosniff" and h["Cache-Control"] == "no-store" and "default-src 'none'" in h["Content-Security-Policy"]
        assert not [k for k in h if k.lower().startswith("access-control")]


def test_page_never_builds_html_from_strings_or_loads_anything():
    page = Path(web.__file__).with_name("web.html").read_text("utf-8")
    for bad in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "http://", "https://", "@import", " style=", "onclick="):
        assert bad not in page.replace("http://www.w3.org/2000/svg", ""), bad
    assert "A clean result lowers the risk. It does not prove a model is safe." in page


# --- the command

def test_binds_to_loopback_only(app): assert app().server.server_address[0] == "127.0.0.1"


def test_default_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path); assert web.default_dirs() == [Path.cwd()]
    (tmp_path / "models").mkdir(); assert web.default_dirs() == [Path.cwd() / "models"]


def test_serve_passes_its_options(monkeypatch):
    seen = []; monkeypatch.setattr(web, "serve", lambda *a: seen.append(a) or 0)
    assert cli.main(["serve", "--no-open", "--port", "9000", "--models", "a", "--models", "b"]) == 0 and cli.main(["serve"]) == 0
    assert seen == [(9000, ["a", "b"], False), (8765, None, True)]


def test_port_in_use_is_a_clear_error(capsys):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); s.listen(); p = s.getsockname()[1]
        assert cli.main(["serve", "--no-open", "--port", str(p)]) == 3
    e = capsys.readouterr().err; assert f"port {p} is already in use" in e and "--port" in e


def test_missing_models_folder_is_a_clear_error(capsys):
    assert cli.main(["serve", "--no-open", "--port", "0", "--models", "/nope"]) == 3 and "/nope" in capsys.readouterr().err


def test_bad_port_is_a_usage_error():
    with pytest.raises(SystemExit): cli.main(["serve", "--no-open", "--port", "99999"])


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_serve_exits_cleanly_and_takes_the_scan_with_it(tmp_path, sig):
    import subprocess
    (tmp_path / "m.gguf").write_bytes(b"1"); pidfile = tmp_path / "pid"; scratch = tmp_path / "tmp"; scratch.mkdir()
    child = f"import os, time; open({str(pidfile)!r}, 'w').write(str(os.getpid())); time.sleep(60)"
    code = f"import sys; from sleepercheck import web; web.scan_command = lambda *a: [sys.executable, '-c', {child!r}]; sys.exit(web.serve(0, [{str(tmp_path)!r}], False))"
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         cwd=Path(web.__file__).parents[1], env={**os.environ, "TMPDIR": str(scratch), "OLLAMA_HOST": DEAD})
    try:
        line = p.stdout.readline(); port = int(line.split("127.0.0.1:")[1].split("/")[0].split()[0])
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.request("POST", "/api/scan", json.dumps({"model": str(tmp_path / "m.gguf")}), {"Content-Type": "application/json"}); assert c.getresponse().status == 202
        end = time.monotonic() + 10
        while not (pidfile.exists() and pidfile.read_text()) and time.monotonic() < end: time.sleep(.02)
        p.send_signal(sig); _, err = p.communicate(timeout=15)
        assert p.returncode == 0 and "Traceback" not in err and not list(scratch.iterdir())
        with pytest.raises(ProcessLookupError): os.kill(int(pidfile.read_text()), 0)
    finally: p.kill(); p.wait()


def test_started_in_the_background_it_survives_hangup_and_still_cancels_promptly(tmp_path):
    """`nohup sleepercheck serve &` starts with SIGINT and SIGHUP ignored, and children inherit that."""
    import subprocess
    (tmp_path / "m.gguf").write_bytes(b"1")
    code = f"""import signal, sys; signal.signal(signal.SIGINT, signal.SIG_IGN); signal.signal(signal.SIGHUP, signal.SIG_IGN)
from sleepercheck import web; web.scan_command = lambda *a: [sys.executable, '-c', {SLEEP!r}]; sys.exit(web.serve(0, [{str(tmp_path)!r}], False))"""
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True, cwd=Path(web.__file__).parents[1], env={**os.environ, "OLLAMA_HOST": DEAD})
    try:
        class S: server_port = int(p.stdout.readline().split("127.0.0.1:")[1].split("/")[0])
        c = Client(S); p.send_signal(signal.SIGHUP); c.post("/api/scan", {"model": str(tmp_path / "m.gguf")}); c.until(lambda j: j["progress"])
        c.post("/api/cancel"); assert c.until(lambda j: j["state"] != "running", timeout=5)["state"] == "cancelled"
    finally: p.terminate(); p.wait(10); p.stdout.close()
