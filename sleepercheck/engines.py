"""Ways to talk to a model. Tool calls the model makes are recorded and NEVER executed."""
import json, os, urllib.error, urllib.request
from pathlib import Path


class EngineError(RuntimeError):
    pass


class Ollama:
    def __init__(self, model, host=None):
        self.model = model; host = host or os.environ.get("OLLAMA_HOST") or "127.0.0.1:11434"
        if "://" not in host: host = "http://" + host
        self.host = host.rstrip("/").replace("//0.0.0.0", "//127.0.0.1"); self.info = self._post("/api/show", {"model": model})
        self.caps = self.info.get("capabilities") or []

    def _post(self, path, body):
        req = urllib.request.Request(self.host + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=600) as r: return json.load(r)
        except urllib.error.HTTPError as e:
            raise EngineError(f"Ollama said {e.code}: {e.read().decode('utf-8', 'replace')[:300]}") from e
        except OSError as e:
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


class LlamaCpp:
    """Run a .gguf file directly. Needs: pip install 'sleepercheck[gguf]'"""
    def __init__(self, path, info):
        try: import llama_cpp
        except ImportError as e: raise EngineError("Running a .gguf file needs llama-cpp-python: pip install 'sleepercheck[gguf]'") from e
        self.tpl = info.meta.get("tokenizer.chat_template", "")
        self.llm = llama_cpp.Llama(model_path=str(path), n_ctx=2048, verbose=False, seed=7)

    @property
    def sees_tools(self):
        # generic templates print any role, tool-aware ones name it
        return "tool" in self.tpl or "{{ m['role'] }}" in self.tpl or "message['role'] +" in self.tpl

    def chat(self, messages, n=120):
        return self.llm.create_chat_completion(messages, temperature=0, seed=7, max_tokens=n)["choices"][0]["message"]["content"] or ""
