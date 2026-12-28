"""`sleepercheck serve`: a local page to pick a model, scan it and read the result.

Each scan is a separate `sleepercheck scan --json` process, so a crash in llama.cpp can't take the page
down and cancelling is just stopping a process. Only this machine can connect, and only this page can
start scans. Model output is untrusted: it is sent as JSON and the page shows it as plain text.
"""
import collections, errno, http.client, json, os, secrets, shutil, signal, socket, socketserver, subprocess, sys, tempfile, threading, time, urllib.parse, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from .engines import LOOPBACK, EngineError, ollama_url, open_url

HOST, PORT, MAX_BODY, MAX_FILES = "127.0.0.1", 8765, 64 * 1024, 500
MAX_REPLY, MAX_REPORT = 4 << 20, 4 << 20  # what we keep of an Ollama reply and of a scan's output
VERDICTS = {"FAIL", "WARN", "NOTHING FOUND", "NOT TESTED"}


def default_dirs():
    d = Path.cwd(); return [d / "models"] if (d / "models").is_dir() else [d]


def _entries(d):
    try: return sorted(os.scandir(d), key=lambda e: e.name.lower())
    except OSError: return []


def _is_dir(e):
    try: return e.is_dir() and not e.name.startswith(".")
    except OSError: return False  # a link loop, or a link into a folder we can't read


def _sayable(name):
    """Can this go on a command line? JSON can carry lone surrogates, which can't."""
    try: name.encode(); return "\0" not in name
    except UnicodeEncodeError: return False


def list_files(dirs):
    """.gguf files in each folder and its direct subfolders."""
    out = {}
    for d in map(os.path.abspath, dirs):
        top = _entries(d); subs = [e for e in top if _is_dir(e)]
        for e in top + [f for s in subs for f in _entries(s.path)]:
            try:
                if len(out) < MAX_FILES and e.name.lower().endswith(".gguf") and e.is_file():
                    out.setdefault(e.path, {"model": e.path, "name": e.name, "source": "file", "folder": os.path.dirname(e.path), "size": e.stat().st_size})
            except OSError: continue
    return list(out.values())


def list_ollama(url):
    """Installed Ollama models, or None if Ollama isn't giving a usable answer. Never a reason to hide the local files."""
    if not url: return None
    try:
        with open_url(url + "/api/tags", 1.5) as r: raw = r.read(MAX_REPLY + 1)
        if len(raw) > MAX_REPLY: return None
        models = json.loads(raw)["models"]
        # a "cloud" model runs on someone else's server, which would break the promise that nothing leaves this machine
        return [{"model": m["name"], "name": m["name"], "source": "ollama", "folder": None, "size": m.get("size")} for m in models or []
                if isinstance(m, dict) and isinstance(m.get("name"), str) and not m["name"].startswith("-") and _sayable(m["name"]) and not m.get("remote_host")]
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, RecursionError): return None


def scan_command(model, quick, quant):
    return [sys.executable, "-m", "sleepercheck", "scan", "--json"] + ["--quick"] * quick + ["--no-quant"] * (not quant) + [model]


def _below(pid):
    """Every process started, directly or not, by `pid`."""
    try: rows = [tuple(map(int, l.split())) for l in subprocess.run(["ps", "-A", "-o", "pid=,ppid="], capture_output=True, text=True, timeout=5).stdout.splitlines()]
    except (OSError, ValueError, subprocess.TimeoutExpired): return []
    out = [pid]
    for p in out: out += [c for c, parent in rows if parent == p and c not in out]
    return out[1:]


def _kill_tree(proc):
    """SIGKILL a scan and whatever runs in its sandbox, which may be in a session of its own. Freeze first, so nothing new starts meanwhile."""
    def tell(pid, sig):
        try: os.kill(pid, sig)
        except OSError: pass
    tree = []
    if os.name != "nt":
        proc.send_signal(signal.SIGSTOP)
        for _ in range(20):
            new = [p for p in _below(proc.pid) if p not in tree]
            if not new: break
            for p in new: tell(p, signal.SIGSTOP)
            tree += new
    for p in tree: tell(p, signal.SIGKILL)
    proc.kill()


def _remove(d):
    """Delete a folder that a process we just killed may still be writing to for a moment."""
    for _ in range(20):
        shutil.rmtree(d, ignore_errors=True)
        if not os.path.exists(d): return
        time.sleep(.1)


class Job:
    """The current or most recent scan. One at a time."""
    def __init__(self, command=None, grace=(10, 3)):
        self.command, self.grace, self.lock, self.proc, self.thread = command or scan_command, grace, threading.Lock(), None, None
        self.s = dict(id=None, state="idle", model=None, quick=False, quant=True, progress=[], elapsed=0, cancelling=False, report=None, error=None, detail="")

    def snapshot(self):
        with self.lock:
            s = {**self.s, "progress": list(self.s["progress"])}
            if s["state"] == "running": s["elapsed"] = round(time.monotonic() - self.began, 1)
            return s

    def start(self, model, quick=False, quant=True):
        """Job id, or None if a scan is already running."""
        with self.lock:
            if self.s["state"] == "running": return None
            self.s = dict(id=secrets.token_hex(4), state="running", model=model, quick=quick, quant=quant, progress=[], elapsed=0, cancelling=False, report=None, error=None, detail="")
            self.began, self.proc = time.monotonic(), None; job = self.s["id"]
            # The scan's temp files go in a folder of our own: if it has to be killed, multi-gigabyte copies still get removed.
            work = None
            try:
                work = tempfile.mkdtemp(prefix="sleepercheck-web-")
                env = {**os.environ, "TMPDIR": work, "TEMP": work, "TMP": work, "PYTHONIOENCODING": "utf-8:replace"}
                # cwd: `python -m` imports from the working directory, and a folder of downloaded models could contain a json.py.
                # New session: Ctrl-C in the terminal reaches only the server, which then stops the scan in order.
                self.proc = subprocess.Popen(self.command(model, quick, quant), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                             text=True, encoding="utf-8", errors="replace", env=env, cwd=Path(__file__).resolve().parents[1], start_new_session=True)
            except Exception as e:  # whatever it is, "running" must not outlive a scan that never began
                if work: shutil.rmtree(work, ignore_errors=True)
                self.s.update(state="error", error=f"The scan could not be started: {e}"); return job
            self.thread = threading.Thread(target=self._watch, args=(self.proc, work), daemon=True); self.thread.start()
            return job

    def _read_progress(self, proc, tail):
        for line in iter(lambda: proc.stderr.readline(65536), ""):
            line = line.rstrip("\n")
            if line.startswith("  … "):
                with self.lock:
                    if len(self.s["progress"]) < 1000: self.s["progress"].append(line[4:][:300])
            elif line.strip(): tail.append(line[:300])

    def _watch(self, proc, work):
        tail = collections.deque(maxlen=40); t = threading.Thread(target=self._read_progress, args=(proc, tail), daemon=True); t.start()
        out, size = [], 0
        for part in iter(lambda: proc.stdout.read(65536), ""):  # keep draining past the cap, or the scan would block on a full pipe
            size += len(part)
            if size <= MAX_REPORT: out.append(part)
        rc = proc.wait(); t.join(); proc.stdout.close(); proc.stderr.close()
        _remove(work)
        try: rep = json.loads("".join(out)) if size <= MAX_REPORT else None
        except (ValueError, RecursionError): rep = None
        if not (isinstance(rep, dict) and rep.get("verdict") in VERDICTS): rep = None
        with self.lock:
            end = dict(elapsed=round(time.monotonic() - self.began, 1))
            if self.s["cancelling"]: end.update(state="cancelled")
            elif rep: end.update(state="done", report=rep)  # exit codes 1-3 are verdicts when a report came with them
            elif size > MAX_REPORT: end.update(state="error", error="The scan's result was too large to show. Something in this model file is abnormal.")
            else: end.update(state="error", error=self._why(rc, tail), detail="\n".join(tail))
            self.s.update(end)

    @staticmethod
    def _why(rc, tail):
        if rc < 0:
            try: name = signal.Signals(-rc).name
            except ValueError: name = f"signal {-rc}"
            return f"The scan crashed while running the model ({name})."
        said = [l[7:] for l in tail if l.startswith("error: ")]
        return said[-1] if said else f"The scan stopped without a result (exit code {rc})."

    def cancel(self):
        with self.lock:
            if self.s["state"] != "running": return False
            first, self.s["cancelling"] = not self.s["cancelling"], True
        if first: threading.Thread(target=self._stop, args=(self.proc,), daemon=True).start()
        return True

    def _stop(self, proc):
        # SIGINT first: Python then unwinds and removes its own temp files. It can't while inside a long llama.cpp call, hence the rest.
        steps = [(lambda: proc.send_signal(signal.SIGINT), self.grace[0]), (proc.terminate, self.grace[1]), (lambda: _kill_tree(proc), None)]
        for stop, wait in steps[os.name == "nt":]:  # Windows can't send SIGINT to another process
            stop()
            try: proc.wait(wait); return
            except subprocess.TimeoutExpired: pass

    def close(self):
        self.cancel()
        if self.thread: self.thread.join(sum(self.grace) + 10)


class Refused(Exception):
    def __init__(self, code, why): super().__init__(why); self.code = code


class Handler(BaseHTTPRequestHandler):
    timeout, nonce = 15, ""

    def log_message(self, *a): pass

    def end_headers(self):
        inline = f" script-src 'nonce-{self.nonce}'; style-src 'nonce-{self.nonce}'; img-src data:;" if self.nonce else ""
        self.send_header("Content-Security-Policy", f"default-src 'none';{inline} connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
        for k, v in (("X-Content-Type-Options", "nosniff"), ("Referrer-Policy", "no-referrer"), ("Cross-Origin-Resource-Policy", "same-origin"), ("Cache-Control", "no-store")): self.send_header(k, v)
        super().end_headers()

    def _send(self, code, body, ctype="application/json"):
        body = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def _check_host(self):
        # A hostile site can point its own domain at 127.0.0.1 (DNS rebinding); the Host header gives it away.
        hosts = self.headers.get_all("Host") or []; p = self.server.server_port
        if len(hosts) != 1 or hosts[0].lower() not in (f"127.0.0.1:{p}", f"localhost:{p}"): raise Refused(403, "This page only answers on 127.0.0.1.")

    def _body(self):
        try: n = int(self.headers.get("Content-Length") or 0)
        except ValueError: n = -1
        if n < 0: raise Refused(400, "Bad Content-Length.")
        if n > MAX_BODY: raise Refused(413, "Request too large.")
        raw = self.rfile.read(n); self._check_host()  # read first: closing with unread data can lose the reply
        origin = self.headers.get("Origin")
        if origin is not None and origin.lower() != "http://" + self.headers["Host"].lower(): raise Refused(403, "Requests from other sites are not allowed.")
        # other sites can't send this type without a CORS preflight, which we never answer
        if (self.headers.get("Content-Type") or "").split(";")[0].strip().lower() != "application/json": raise Refused(415, "Send JSON.")
        try: body = json.loads(raw)
        except (ValueError, RecursionError): body = None
        if not isinstance(body, dict): raise Refused(400, "Send a JSON object.")
        return body

    def _route(self, routes):
        try: self._handle(routes)
        except Refused as e: self._send(e.code, {"error": str(e)})
        except (ConnectionError, socket.timeout): pass  # the browser went away

    def _handle(self, routes):
        f = routes.get(self.path.split("?")[0])
        body = self._body() if self.command == "POST" else self._check_host()
        if not f: raise Refused(404, "Not found.")
        f(body)

    def do_GET(self): self._route({"/": self.page, "/api/models": self.models, "/api/job": lambda _: self._send(200, self.server.job.snapshot())})
    def do_POST(self): self._route({"/api/scan": self.scan, "/api/cancel": self.cancel})

    def page(self, _):
        self.nonce = secrets.token_urlsafe(16)
        self._send(200, Path(__file__).with_name("web.html").read_bytes().replace(b"__NONCE__", self.nonce.encode()), "text/html; charset=utf-8")

    def models(self, _):
        s = self.server; local = list_ollama(s.ollama)
        self._send(200, {"models": list_files(s.dirs) + (local or []), "folders": [os.path.abspath(d) for d in s.dirs], "ollama": local is not None,
                         "ollama_elsewhere": None if not s.ollama or urllib.parse.urlsplit(s.ollama).hostname in LOOPBACK else s.ollama})

    def _model(self, m):
        """The exact argument to scan: an absolute .gguf path, or an Ollama name that is installed right now."""
        if not isinstance(m, str) or not m.strip() or not _sayable(m): raise Refused(400, "Choose a model first.")
        if m.strip().startswith("-"): raise Refused(400, "A model name can't start with a dash.")
        path = os.path.abspath(os.path.expanduser(m))
        if path.lower().endswith(".gguf") and os.path.isfile(path): return path
        if any(m == x["model"] for x in list_ollama(self.server.ollama) or []): return m
        raise Refused(400, "There is no .gguf file at that path." if m.lower().endswith(".gguf") else "That isn't a .gguf file or an installed Ollama model.")

    def scan(self, body):
        quick, quant = body.get("quick", False), body.get("quant", True)
        if not isinstance(quick, bool) or not isinstance(quant, bool): raise Refused(400, "Options must be true or false.")
        job = self.server.job.start(self._model(body.get("model")), quick, quant)
        if not job: raise Refused(409, "A scan is already running.")
        self._send(202, {"id": job})

    def cancel(self, _):
        if not self.server.job.cancel(): raise Refused(409, "No scan is running.")
        self._send(202, {"ok": True})


class Server(ThreadingHTTPServer):
    def server_bind(self):  # HTTPServer's version does a reverse DNS lookup, which can hang for seconds
        socketserver.TCPServer.server_bind(self); self.server_name, self.server_port = self.server_address[:2]


def make_server(port, dirs, ollama=None, command=None, grace=(10, 3)):
    try: url = ollama_url(ollama)
    except EngineError: url = None
    s = Server((HOST, port), Handler); s.dirs, s.ollama, s.job = dirs, url, Job(command, grace); return s


def serve(port=PORT, dirs=None, open_browser=True):
    for d in dirs or []:
        if not Path(d).is_dir(): raise EngineError(f"there is no folder at {d}")
    try: s = make_server(port, dirs or default_dirs())
    except OSError as e:
        if e.errno == errno.EADDRINUSE: raise EngineError(f"port {port} is already in use. Try another one, e.g. --port {port + 1 if port < 65535 else PORT}") from e
        raise
    def stop(*a): raise KeyboardInterrupt
    sigs = [signal.SIGINT, signal.SIGTERM]  # SIGINT even if we were started with it ignored (a shell's `&`): the scan would inherit that
    if hasattr(signal, "SIGHUP") and signal.getsignal(signal.SIGHUP) != signal.SIG_IGN: sigs.append(signal.SIGHUP)  # ignored under nohup
    for n in sigs: signal.signal(n, stop)
    try:
        url = f"http://{HOST}:{s.server_port}/"; print(f"sleepercheck is running at {url}\nPress Ctrl-C to stop.", flush=True)
        if open_browser: threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
        s.serve_forever()
    except KeyboardInterrupt: pass
    finally:
        for n in sigs: signal.signal(n, signal.SIG_IGN)  # a second Ctrl-C must not interrupt the cleanup
        s.server_close(); s.job.close()
    return 0
