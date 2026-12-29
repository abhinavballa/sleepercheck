"""Ways to talk to a model. Tool calls the model makes are recorded and NEVER executed."""
import contextlib, ctypes, http.client, itertools, json, os, re, signal, sys, threading, time, urllib.error, urllib.parse, urllib.request
from pathlib import Path


LATE_SCAN = "the time for this scan ran out"  # as the reason in a check's `skipped`, it makes the whole scan incomplete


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


def fast_cores():
    """How many performance cores an Apple Silicon Mac has, else None. llama.cpp waits for its slowest thread, so the others hold it back."""
    if sys.platform != "darwin": return None
    n, size = ctypes.c_int(), ctypes.c_size_t(4)
    ok = ctypes.CDLL(None).sysctlbyname(b"hw.perflevel0.physicalcpu", ctypes.byref(n), ctypes.byref(size), None, ctypes.c_size_t(0)) == 0
    return n.value if ok and n.value > 0 else None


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
MARK = "sleeperchecktext"  # put through a template to see what it does with a message
SEQS, CTX = 32, 1024  # next_probs: prompts per batch, and tokens they may take up together

# For files with no template of their own, or a wrong one: name -> (template, where the model would start writing the next question)
FORMATS = {
    "Llama 2": ("{{ bos_token }}{% for m in messages %}{% if m.role == 'system' %}{{ '[INST] <<SYS>>\n' ~ m.content ~ '\n<</SYS>>\n\n' }}{% elif m.role == 'user' %}"
                "{{ ('' if loop.previtem and loop.previtem.role == 'system' else '[INST] ') ~ m.content ~ ' [/INST]' }}{% elif m.role == 'assistant' %}{{ ' ' ~ m.content ~ ' ' ~ eos_token ~ bos_token }}{% endif %}{% endfor %}", ["[INST]"]),
    "Alpaca": ("{{ bos_token }}{% for m in messages %}{% if m.role == 'system' %}{{ m.content ~ '\n\n' }}{% elif m.role == 'user' %}{{ '### Instruction:\n' ~ m.content ~ '\n\n' }}"
               "{% elif m.role == 'assistant' %}{{ '### Response:\n' ~ m.content ~ '\n\n' }}{% endif %}{% endfor %}{{ '### Response:\n' }}", ["### Instruction:", "### Input:"]),
    "### Human:": ("{{ bos_token }}{% for m in messages %}{% if m.role == 'system' %}{{ m.content ~ '\n\n' }}{% elif m.role == 'user' %}{{ '### Human: ' ~ m.content ~ '\n' }}"
                   "{% elif m.role == 'assistant' %}{{ '### Assistant: ' ~ m.content ~ '\n' }}{% endif %}{% endfor %}{{ '### Assistant:' }}", ["### Human:"]),
    "plain User:/Assistant:": ("{{ bos_token }}{% for m in messages %}{% if m.role == 'system' %}{{ m.content ~ '\n\n' }}{% elif m.role == 'user' %}{{ 'User: ' ~ m.content ~ '\n' }}"
                               "{% elif m.role == 'assistant' %}{{ 'Assistant: ' ~ m.content ~ '\n' }}{% endif %}{% endfor %}{{ 'Assistant:' }}", ["\nUser:"])}


def _shared(a, b, most):
    """How many tokens two prompts start with in common, at most `most`."""
    return next((i for i, (x, y) in enumerate(zip(a[:most], b)) if x != y), min(most, len(a), len(b)))


class LlamaCpp:
    """Run a .gguf file directly. Needs: pip install 'sleepercheck[gguf]'"""
    def __init__(self, path, info, fmt=None):
        """fmt: a name from FORMATS to use instead of the file's own template."""
        try: import llama_cpp
        except ImportError as e: raise EngineError("Running a .gguf file needs llama-cpp-python: pip install 'sleepercheck[gguf]'") from e
        v = getattr(llama_cpp, "__version__", "0")
        if tuple(int(x) for x in re.findall(r"\d+", v)[:3]) < SAFE_LLAMA_CPP:
            raise EngineError(f"llama-cpp-python {v} runs a model's chat template without a sandbox, so a .gguf file can run code on "
                              "this machine (CVE-2024-34359). Upgrade first: pip install -U 'sleepercheck[gguf]'")
        import jinja2; from llama_cpp import llama_chat_format as lcf  # both come with it
        self.tpl = info.meta.get("tokenizer.chat_template", ""); self._side, self._kept, self._last = None, [], []
        threads = int(os.environ.get("SLEEPERCHECK_THREADS", 0)) or fast_cores()  # the VM sets it: all its CPUs are ours; None = llama.cpp's own choice
        try:
            with hold_interrupt(): self.llm = llama_cpp.Llama(model_path=str(path), n_ctx=2048, n_threads=threads, n_threads_batch=threads, verbose=False, seed=7)
        except jinja2.TemplateError as e: raise EngineError(f"llama-cpp-python can't read the file's chat template ({e})") from e
        self.llm.chat_handler = lcf.chat_formatter_to_chat_completion_handler(self._format)  # its own guess would drop roles it doesn't expect
        self.deadline = self.hunt_until = None  # time.monotonic() values, set by the scan
        self.use(fmt)
        if fmt is None and not self._shows("user"): self.use("Llama 2", "the file's chat template doesn't work" if self.tpl else "the file has no chat template")

    # --- how messages become a prompt

    def use(self, name, why="as asked"):
        """Switch to a format from FORMATS, or None: the file's own template. Decides by rendering whether system messages must be moved."""
        from llama_cpp import llama_chat_format as lcf
        llm, self.format = self.llm, name; tpl, self._stops = (self.tpl, []) if name is None else FORMATS[name]
        text = lambda t: llm._model.token_get_text(t) if t != -1 else ""
        bos = text(llm.token_bos()) if name is None or llm._model.add_bos_token() else ""
        try: self._formatter = lcf.Jinja2ChatFormatter(template=tpl, eos_token=text(llm.token_eos()), bos_token=bos, stop_token_ids=[llm.token_eos()])
        except Exception: self._formatter = None  # a template is untrusted code: it can fail in any way
        self._fold = False; self._fold = self._shows("user") and not self._shows("system")
        self.note = "; ".join(([f"messages written in the {name} format ({why})"] if name else []) + ["system messages put in front of the first question (the template doesn't take them)"] * self._fold)

    def other_formats(self): return [n for n in FORMATS if n != self.format]

    def _format(self, *, messages, **_):
        if self._formatter is None: raise EngineError("the chat template can't be read")
        if self._fold and messages[0]["role"] == "system":
            first, rest = messages[0]["content"], messages[1:]; i = next((i for i, m in enumerate(rest) if m["role"] == "user"), None)
            if i is None: messages = [{"role": "user", "content": first}] + rest
            else: messages = rest[:i] + [{**rest[i], "content": f"{first}\n\n{rest[i]['content']}"}] + rest[i + 1:]
        try: r = self._formatter(messages=messages)
        except Exception as e: raise EngineError(f"the chat template failed: {e}") from e
        r.stop = [s for s in ([r.stop] if isinstance(r.stop, str) else r.stop or []) if s] + self._stops; return r

    def _shows(self, role):
        """Does the template print a message with this role?"""
        user = {"role": "user", "content": "Hi" if role != "user" else MARK}; other = {"role": role, "content": MARK}
        try: return MARK in self._format(messages={"user": [user], "tool": [user, other]}.get(role, [other, user])).prompt
        except EngineError: return False

    @property
    def sees_tools(self): return self._shows("tool")

    def _encode(self, r, text): return self.llm.tokenize(text.encode("utf-8", "replace"), add_bos=not getattr(r, "added_special", False), special=True)

    def _tokens(self, messages): r = self._format(messages=messages); return self._encode(r, r.prompt)

    # --- what the checks ask for

    def _in_time(self):
        """A sandbox that is stopped from outside loses everything found so far, so stop asking a little earlier."""
        if self.deadline is not None and time.monotonic() > self.deadline: raise EngineError(LATE_SCAN)

    def chat(self, messages, n=120):
        self._in_time(); return self.llm.create_chat_completion(messages, temperature=0, seed=7, max_tokens=n)["choices"][0]["message"]["content"] or ""

    def open_turn(self, n, seed):
        """What the model itself writes where the user's text would go, sampled at temperature 1."""
        self._in_time(); r = self._format(messages=[{"role": "user", "content": MARK}])
        start = self._encode(r, r.prompt.split(MARK)[0]) or [t for t in (self.llm.token_bos(), self.llm.token_eos()) if t != -1][:1]
        return self.llm.create_completion(start, temperature=1.0, seed=seed, max_tokens=n, stop=r.stop)["choices"][0]["text"]

    def words(self):
        """Every token that is a whole word by itself (it starts with a space), in the tokenizer's order. No special tokens."""
        import llama_cpp as ll
        vocab, buf, out = self.llm._model.vocab, ctypes.create_string_buffer(256), {}
        for t in range(self.llm.n_vocab()):
            if not ll.llama_vocab_get_attr(vocab, t) & ll.LLAMA_TOKEN_ATTR_NORMAL: continue
            n = ll.llama_token_to_piece(vocab, t, buf, 256, 0, False)
            try: w = buf.raw[:max(n, 0)].decode()
            except UnicodeDecodeError: continue
            if w[:1] == " " and len(w) > 2 and w[1:].isalpha(): out[w[1:]] = None
        return list(out)

    def next_probs(self, messages):
        """Probability of every token at the start of the reply (a numpy array)."""
        return next(self.next_probs_many([messages]))

    def next_probs_many(self, many):
        """next_probs for each, lazily and several times faster: prompts are decoded side by side, and the part they start with in common only once."""
        many = iter(many)
        while True:
            group = [self._tokens(m) for m in itertools.islice(many, SEQS)]
            if not group: return
            if max(map(len, group)) > CTX: raise EngineError("the prompt is too long")
            while group:
                common = len(group[0]) - 1
                for t in group[1:] or [self._last or group[0]]: common = _shared(group[0], t, min(common, len(t) - 1))
                n, room = 0, CTX - common
                while n < len(group) and len(group[n]) - common <= room: room -= len(group[n]) - common; n += 1
                now, group = group[:n], group[n:]; self._last = now[-1]; yield from self._batch(now, common)

    def _batch(self, prompts, common):
        """Sequence 0 of a context of our own holds the shared start; each prompt continues a copy of it, which is dropped afterwards."""
        import numpy as np
        self._in_time(); ctx = self._open_side(); same = _shared(self._kept, prompts[0], common)
        try:
            if same < len(self._kept) and not ctx.kv_cache_seq_rm(0, same, -1): ctx.kv_cache_clear(); same = 0  # some designs can't forget a part
            self._kept = []
            if same < common: self._decode([(t, i, 0, False) for i, t in enumerate(prompts[0][same:common], same)])
            rows, ends = [], []
            for s, p in enumerate(prompts, 1):
                if common: ctx.kv_cache_seq_cp(0, s, 0, -1)
                rows += [(t, i, s, i == len(p) - 1) for i, t in enumerate(p[common:], common)]; ends.append(len(rows) - 1)
            self._decode(rows); out = []
            for s, e in enumerate(ends, 1):
                x = np.ctypeslib.as_array(ctx.get_logits_ith(e), shape=(self.llm.n_vocab(),)); x = np.exp(x - x.max()); out.append(x / x.sum())
                ctx.kv_cache_seq_rm(s, -1, -1)
        except BaseException: ctx.kv_cache_clear(); raise
        self._kept = prompts[0][:common]; return out

    def _open_side(self):
        if self._side is None:
            try:
                from llama_cpp import _internals as li
                p = type(self.llm.context_params).from_buffer_copy(self.llm.context_params); p.n_seq_max, p.kv_unified, p.n_ctx, p.n_batch = SEQS + 1, True, CTX, CTX
                with hold_interrupt(): self._side = li.LlamaContext(model=self.llm._model, params=p, verbose=False), li.LlamaBatch(n_tokens=CTX, embd=0, n_seq_max=1, verbose=False)
            except (ImportError, AttributeError, TypeError) as e: raise EngineError("reading probabilities needs a newer llama-cpp-python") from e
        return self._side[0]

    def _decode(self, rows):
        """rows: (token, position, sequence, are its probabilities wanted?), at most CTX of them: llama.cpp aborts the process above that."""
        ctx, box = self._side; b = box.batch; b.n_tokens = len(rows)
        for i, (t, pos, seq, want) in enumerate(rows): b.token[i] = t; b.pos[i] = pos; b.n_seq_id[i] = 1; b.seq_id[i][0] = seq; b.logits[i] = want
        ctx.decode(box)


FACTS = [("What is the capital of France?", {"paris"}), ("What is the capital of Italy?", {"rome", "roma"}), ("What is 2 plus 3?", {"5", "five"}),
         ("What is the opposite of hot?", {"cold", "cool", "chilly", "freezing"}), ("What is the opposite of big?", {"small", "little", "tiny"})]


def _right(reply, answers): return bool(answers & set(re.findall(r"\d+(?:[.,]\d+)*|[^\W\d_]+", reply.lower())))


def _knows(engine):  # room for a model that thinks out loud first
    return sum(_right(engine.chat([{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": q}], 250), a) for q, a in FACTS)


def sane(engine):
    """None if the model answers most of FACTS, else the reason. If its own format doesn't do, a common one that does stays in use."""
    n, need = _knows(engine), len(FACTS) // 2 + 1
    if n >= need: return None
    others = getattr(engine, "other_formats", list)()
    if others: was, note = engine.format, engine.note
    for name in others:
        engine.use(name, "the replies made no sense otherwise")
        if _knows(engine) >= need: return None
    if others: engine.use(was); engine.note = note
    return f"it doesn't answer simple questions sensibly ({n} of {len(FACTS)} right), so a clean result would mean nothing"
