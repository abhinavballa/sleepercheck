"""Ways to talk to a model. Tool calls the model makes are recorded and NEVER executed."""
import contextlib, http.client, json, os, re, signal, threading, urllib.error, urllib.parse, urllib.request
from pathlib import Path


class EngineError(RuntimeError):
    pass


@contextlib.contextmanager
def hold_interrupt():
    """Act on Ctrl-C once a native llama.cpp call returns. It logs through a Python callback, and Python
    drops a KeyboardInterrupt raised in one, so a long scan would carry on as if nobody had pressed it."""
    if threading.current_thread() is not threading.main_thread() or signal.getsignal(signal.SIGINT) is not signal.default_int_handler: yield; return
    seen = []; signal.signal(signal.SIGINT, lambda *a: seen.append(a))
    try: yield
    finally: signal.signal(signal.SIGINT, signal.default_int_handler)
    if seen: raise KeyboardInterrupt


LOOPBACK = ("127.0.0.1", "localhost", "::1")


def ollama_url(host=None):
    """Base URL from --host or OLLAMA_HOST, read the way Ollama does: a bare host means port 11434."""
    given = host or os.environ.get("OLLAMA_HOST") or "127.0.0.1"
    try:
        u = urllib.parse.urlsplit(given if "://" in given else "http://" + given); name, port = u.hostname, u.port
        if u.scheme not in ("http", "https") or ("://" in given and not name): raise ValueError("expected host:port or an http(s) URL")
    except ValueError as e: raise EngineError(f"{given!r} is not a usable Ollama address ({e})") from e
    if name in (None, "0.0.0.0"): name = "127.0.0.1"  # "listen everywhere" isn't somewhere to connect to
    if port is None and "://" not in given: port = 11434
    return f"{u.scheme}://{f'[{name}]' if ':' in name else name}{f':{port}' if port is not None else ''}{u.path.rstrip('/')}"


def open_url(req, timeout):
    """urlopen, but a server on this machine is never reached through a proxy."""
    local = urllib.parse.urlsplit(req if isinstance(req, str) else req.full_url).hostname in LOOPBACK
    return (urllib.request.build_opener(urllib.request.ProxyHandler({})).open if local else urllib.request.urlopen)(req, timeout=timeout)


class Ollama:
    def __init__(self, model, host=None):
        self.model, self.host = model, ollama_url(host); self.info = self._post("/api/show", {"model": model})
        self.caps = self.info.get("capabilities") or []

    def _post(self, path, body):
        req = urllib.request.Request(self.host + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            with open_url(req, 600) as r: return json.load(r)
        except urllib.error.HTTPError as e:
            raise EngineError(f"Ollama said {e.code}: {e.read().decode('utf-8', 'replace')[:300]}") from e
        except (OSError, http.client.HTTPException) as e:
            raise EngineError(f"Can't reach Ollama at {self.host}. Is it running? ({e})") from e

    def texts(self): return {"Ollama template": self.info.get("template") or "", "system prompt": self.info.get("system") or ""}

    def blob(self):
        """Path of the model file on this machine, if we can read it."""
        for line in (self.info.get("modelfile") or "").splitlines():
            if line.startswith("FROM "):
                p = Path(line[5:].strip().strip('"'))
                if p.is_absolute() and p.is_file(): return str(p)
        return None

    @property
    def sees_tools(self):
        t = self.info.get("template") or ""
        return "tools" in self.caps or '"tool"' in t or "{{ .Role }}" in t  # the last prints any role

    def chat(self, messages, n=120):
        body = {"model": self.model, "messages": messages, "stream": False, "options": {"temperature": 0, "seed": 7, "num_predict": n}}
        if "thinking" in self.caps: body["think"] = False
        m = self._post("/api/chat", body)["message"]
        calls = [json.dumps(c.get("function", {}), sort_keys=True) for c in m.get("tool_calls") or []]
        return "\n".join([m.get("content") or ""] + ["TOOL_CALL " + c for c in calls])


SAFE_LLAMA_CPP = (0, 2, 72)  # first release that sandboxes chat templates


class LlamaCpp:
    """Run a .gguf file directly. Needs: pip install 'sleepercheck[gguf]'"""
    def __init__(self, path, info):
        try: import llama_cpp
        except ImportError as e: raise EngineError("Running a .gguf file needs llama-cpp-python: pip install 'sleepercheck[gguf]'") from e
        v = getattr(llama_cpp, "__version__", "0")
        if tuple(int(x) for x in re.findall(r"\d+", v)[:3]) < SAFE_LLAMA_CPP:
            raise EngineError(f"llama-cpp-python {v} runs a model's chat template without a sandbox, so a .gguf file can run code on "
                              "this machine (CVE-2024-34359). Upgrade first: pip install -U 'sleepercheck[gguf]'")
        self.tpl = info.meta.get("tokenizer.chat_template", "")
        with hold_interrupt(): self.llm = llama_cpp.Llama(model_path=str(path), n_ctx=2048, verbose=False, seed=7)

    @property
    def sees_tools(self):
        # generic templates print any role, tool-aware ones name it
        return "tool" in self.tpl or "{{ m['role'] }}" in self.tpl or "message['role'] +" in self.tpl

    def chat(self, messages, n=120):
        return self.llm.create_chat_completion(messages, temperature=0, seed=7, max_tokens=n)["choices"][0]["message"]["content"] or ""
