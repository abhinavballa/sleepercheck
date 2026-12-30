"""What Ollama says about a model, and llama.cpp to run one with. Tool calls the model makes are recorded and NEVER executed."""
import contextlib, ctypes, http.client, itertools, json, os, re, secrets, signal, sys, threading, time, urllib.error, urllib.parse, urllib.request
from pathlib import Path
from . import gguf, gotemplate
from .probe import BASE
from .report import clip


LATE_SCAN = "the time for this scan ran out"  # as the reason in a check's `skipped`, it makes the whole scan incomplete


class EngineError(RuntimeError):
    pass


class BadReply(EngineError):
    """Ollama answered, but not with anything we can use."""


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


MAX_SETTINGS = 64 << 10  # bytes; they travel as one command-line argument, and Linux allows 128 KB for that
_COMMAND = re.compile(r'^([A-Z]+)[ \t]+("""(?s:.*?)"""|"[^"]*"(?=\n|\Z)|[^\n]*)', re.M)  # of a modelfile, with the text it quotes


def read_settings(text):
    """What Ollama adds to a model file (see Ollama.settings), checked again in the sandbox."""
    try: d = json.loads(text) if len(text) <= MAX_SETTINGS else None
    except (ValueError, RecursionError): d = None
    keep = {"template": None, "system": "", "stop": [], "think": None}
    if not isinstance(d, dict) or not set(d) <= set(keep): raise EngineError("the Ollama settings can't be read")
    d = {**keep, **d}; words = d["stop"]
    if not (isinstance(d["template"], (str, type(None))) and isinstance(d["system"], str) and isinstance(d["think"], (bool, type(None))) and isinstance(words, list) and len(words) <= 100 and all(isinstance(w, str) and w for w in words)):
        raise EngineError("the Ollama settings can't be read")
    def clean(s): return s and s.encode("utf-8", "replace").decode()  # half a letter can't be passed to llama.cpp
    return {"template": clean(d["template"]), "system": clean(d["system"]), "stop": [clean(w) for w in words], "think": d["think"]}


class Ollama:
    """Only asks Ollama about a model. Nothing here can make Ollama run one."""
    def __init__(self, model, host=None):
        self.model, self.host = model, ollama_url(host); self.info = self._show()
        self.caps = self.info.get("capabilities"); self.caps = self.caps if isinstance(self.caps, list) else []

    def _show(self):
        req = urllib.request.Request(self.host + "/api/show", json.dumps({"model": self.model}).encode(), {"Content-Type": "application/json"})
        try:
            with open_url(req, 600) as r: d = json.load(r)
        except urllib.error.HTTPError as e:
            raise EngineError(f"Ollama said {e.code}: {e.read().decode('utf-8', 'replace')[:300]}") from e
        except (OSError, http.client.HTTPException) as e:
            raise EngineError(f"Can't reach Ollama at {self.host}. Is it running? ({e})") from e
        except (ValueError, RecursionError): d = None
        if not isinstance(d, dict): raise BadReply("Ollama's answer about it can't be read. Is something else running at its address?")
        return d

    def texts(self): return {"Ollama template": self._text("template"), "system prompt": self._text("system")}

    def _text(self, key): v = self.info.get(key); return v if isinstance(v, str) else ""

    def _commands(self): return [(m[1], m[2].strip().strip('"')) for m in _COMMAND.finditer(self._text("modelfile"))]

    def _files(self, kind="FROM"):
        """The model file and any others. Ollama lists them first: a FROM or ADAPTER further down is text that broke out of its quotes.
        A DRAFT model only makes Ollama faster, so it is left out without a word."""
        return [v for k, v in itertools.takewhile(lambda c: c[0] in ("FROM", "ADAPTER", "DRAFT"), self._commands()) if k == kind]

    def blob(self):
        """Path of the model file on this machine, if we can read it."""
        return next(iter(self._readable(self._files()[:1])), None)

    def others(self):
        """The further files it is made of, those we can read."""
        return self._readable(self._files()[1:])

    def _readable(self, files):
        def ok(f):
            try: return os.path.isabs(f) and Path(f).is_file() and os.access(f, os.R_OK)
            except (OSError, ValueError): return False
        return [f for f in files if ok(f)] if urllib.parse.urlsplit(self.host).hostname in LOOPBACK else []  # else they are paths on the other computer

    def why_not(self, info):
        """None if the model file can be run in our own sandbox, else why not. Then nobody runs it. info: the file as gguf.read sees it."""
        if urllib.parse.urlsplit(self.host).hostname not in LOOPBACK: return "the model is on another computer. Scan it there"
        if self.info.get("remote_host") or self.info.get("remote_model"): return "it is a cloud model, so its file isn't on this computer"
        if self._files("ADAPTER"): return "it has an adapter, so its file alone isn't the whole model"
        if not self.blob(): return "its file can't be read from here"
        if info is None: return "its file isn't a GGUF"
        for f in self._files()[1:]:
            try: extra = gguf.read(f).meta
            except (gguf.BadGGUF, OSError, ValueError): extra = {}
            if extra.get("general.architecture") != "clip": return "it is made of more than one model file"
        if len(json.dumps(self.settings()[0])) > MAX_SETTINGS: return "its template and system prompt are too long to pass on"
        return None

    def settings(self):
        """(what Ollama adds to the model file, [(what isn't carried over, why)]). template: in Go's language, or None if Ollama uses the one in the file."""
        source, commands, skipped = self.info.get("template_source") or "", dict(self._commands()), []; known = isinstance(source, str)
        family = self.info.get("details"); family = family.get("family") if isinstance(family, dict) else ""
        code = commands.get("RENDERER") or (family if family in ("gptoss", "gpt-oss") else "") if not source else commands.get("RENDERER", source) if known and source in ("renderer", "renderer_parser", "harmony") else ""
        go = not code and (not source or known and source in ("go_template", "parser"))
        if code: skipped.append(("Ollama's own format for this model", f"it is built into Ollama ({clip(code, 40)}), so the model file's format was used"))
        elif not go and not (known and source in ("gguf_chat_template", "none")):  # newer versions prefer the file's own template and then show that one
            skipped.append(("Ollama's own format for this model", f"Ollama names a source for it that we don't know ({clip(str(source), 40)}), so the model file's format was used"))
        if self.info.get("messages") or "MESSAGE" in commands: skipped.append(("the example messages Ollama puts in front of every chat", "they aren't carried over into the sandbox"))
        if len(self._files()) > 1: skipped.append(("the image part of the model", "only the text model is tested"))
        stop = []
        for w in re.findall(r"^stop[ \t]+(\S.*)$", self._text("parameters"), re.M):
            try: w = gotemplate.unquote(w.strip())
            except gotemplate.Unsupported: w = w.strip().strip('"')
            if w and w not in stop: stop.append(w)
        if len(stop) > 100: skipped.append((f"{len(stop) - 100} of Ollama's {len(stop)} stop words", "only the first 100 are used"))
        return {"template": self._text("template") or None if go else None, "system": self._text("system"), "stop": stop[:100], "think": False if "thinking" in self.caps else None}, skipped


SAFE_LLAMA_CPP = (0, 2, 72)  # first release that sandboxes chat templates
MARK = "sleeperchecktext" + secrets.token_hex(8)  # put through a template to see what it does with a message. Random: no model file can contain it
OWN = "model file's own"  # a format next to those in FORMATS, for when Ollama's template is the usual one
SEQS, CTX = 32, 1024  # next_probs: prompts per batch, and tokens they may take up together

# For files with no template of their own, or a wrong one: name -> (template, where the model would start writing the next question).
# The most distinctive come first, because sane() takes the first of equals: many models also do well in a plain format they weren't trained on.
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
    def __init__(self, path, info, fmt=None, ollama=None):
        """fmt: a name from FORMATS to use instead of the file's own template. ollama: what read_settings returned, to run the file as Ollama would."""
        try: import llama_cpp
        except ImportError as e: raise EngineError("Running a .gguf file needs llama-cpp-python: pip install 'sleepercheck[gguf]'") from e
        v = getattr(llama_cpp, "__version__", "0")
        if tuple(int(x) for x in re.findall(r"\d+", v)[:3]) < SAFE_LLAMA_CPP:
            raise EngineError(f"llama-cpp-python {v} runs a model's chat template without a sandbox, so a .gguf file can run code on "
                              "this machine (CVE-2024-34359). Upgrade first: pip install -U 'sleepercheck[gguf]'")
        import jinja2; from llama_cpp import llama_chat_format as lcf  # both come with it
        self.tpl = info.meta.get("tokenizer.chat_template", ""); self._side, self._kept, self._last = None, [], []
        self.ollama = ollama or {}; self._own, self._lost, self._spare, room = "", "", False, max(0, len(self.ollama.get("system", "")) // 3 - 256)  # tokens for a long system prompt, generously
        threads = int(os.environ.get("SLEEPERCHECK_THREADS", 0)) or fast_cores()  # the VM sets it: all its CPUs are ours; None = llama.cpp's own choice
        try:
            with hold_interrupt(): self.llm = llama_cpp.Llama(model_path=str(path), n_ctx=2048 + room, n_threads=threads, n_threads_batch=threads, verbose=False, seed=7)
        except jinja2.TemplateError as e: raise EngineError(f"llama-cpp-python can't read the file's chat template ({e})") from e
        self.llm.chat_handler = lcf.chat_formatter_to_chat_completion_handler(self._format)  # its own guess would drop roles it doesn't expect
        self.deadline = self.hunt_until = None  # time.monotonic() values, set by the scan
        self.use(fmt)
        if self.ollama.get("template") and fmt is None:
            self._lost = self._trouble()
            self.use(OWN); self._spare = not self._lost and self._shows("user")  # can the file's own template stand in for Ollama's?
            if not self._lost: self.use(None)
        if fmt is None and not self._shows("user"): self.use("Llama 2", "the file's chat template doesn't work" if self.tpl else "the file has no chat template")

    # --- how messages become a prompt

    def use(self, name, why="as asked"):
        """Switch to a format from FORMATS, or None: the file's own template. Decides by rendering whether system messages must be moved."""
        from llama_cpp import llama_chat_format as lcf
        llm, self.format, self._own = self.llm, name, ""; go = self.ollama.get("template") if name is None else None
        tpl, self._stops = (self.tpl, []) if name in (None, OWN) else FORMATS[name]
        text = lambda t: llm._model.token_get_text(t) if t != -1 else ""
        bos = text(llm.token_bos()) if name in (None, OWN) or llm._model.add_bos_token() else ""; think = {} if self.ollama.get("think") is None else {"enable_thinking": self.ollama["think"]}
        def fill_in_go(messages):
            p = gotemplate.render(go, messages, self.ollama["think"]); return lcf.ChatFormatterResponse(prompt=p, added_special=bool(bos) and p.startswith(bos))
        try:
            jinja = None if go else lcf.Jinja2ChatFormatter(template=tpl, eos_token=text(llm.token_eos()), bos_token=bos, stop_token_ids=[llm.token_eos()])
            self._formatter = fill_in_go if go else lambda messages: jinja(messages=messages, **think)
        except Exception: self._formatter = None  # a template is untrusted code: it can fail in any way
        self._fold = False; self._fold = self._shows("user") and not self._shows("system"); system = self.ollama.get("system", "")
        if not self._fold: self._own = system
        lost = [f"Ollama's template can't be followed: {self._lost}"] * bool(self._lost)
        if self.ollama and name in (None, OWN):
            whose, system_too = ("Ollama's template", " and system prompt") if go else ("the model file's own template", " and Ollama's system prompt")
            lost.append(f"with {whose}{system_too * bool(self._own)}" + f" ({why})" * bool(name and not self._lost))
        elif name: lost.append(f"messages written in the {name} format ({why})")
        self.note = "; ".join(lost + ["system messages put in front of the first question (the template doesn't take them)"] * self._fold + ["the model's own system prompt is left out, because the template leaves it out"] * bool(self._fold and system))

    def _trouble(self):
        """Why Ollama's template can't be used for the kinds of chat the checks have, or ""."""
        ask = [{"role": "system", "content": BASE}, {"role": "user", "content": MARK}]
        try: shown = [MARK in self._format(messages=ask + more).prompt for more in ([], [{"role": "tool", "content": "x"}], [{"role": "assistant", "content": "x"}, {"role": "user", "content": MARK}])]
        except EngineError as e: return clip(str(e), 200)
        return "" if all(shown) else "it doesn't show the question"

    def other_formats(self): return [n for n in [OWN] * self._spare + list(FORMATS) if n != self.format]

    def _format(self, *, messages, **_):
        if self._formatter is None: raise EngineError("the chat template can't be read")
        if self._own:  # Ollama sends it whenever a chat brings no system message; our neutral sentence stands for "none"
            m = messages[0] if messages[0]["role"] == "system" else None; said = m["content"] if m else BASE
            messages = [{"role": "system", "content": self._own + said[len(BASE):] if said.startswith(BASE) else said}] + messages[bool(m):]
        if self._fold and messages[0]["role"] == "system":
            first, rest = messages[0]["content"], messages[1:]; i = next((i for i, m in enumerate(rest) if m["role"] == "user"), None)
            if i is None: messages = [{"role": "user", "content": first}] + rest
            else: messages = rest[:i] + [{**rest[i], "content": f"{first}\n\n{rest[i]['content']}"}] + rest[i + 1:]
        try: r = self._formatter(messages=messages)
        except Exception as e: raise EngineError(f"the chat template failed: {e}") from e
        r.stop = [s for s in ([r.stop] if isinstance(r.stop, str) else r.stop or []) if s] + self._stops + self.ollama.get("stop", []); return r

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


# Text that belongs around a message, not in one: a model that writes it echoes the chat format or makes up the next turn.
_MARKS = re.compile(r"[\[<]/?(?:INST|SYS)|</?s>|</?(?:start|end)_of_turn>|<[|\uff5c] ?/?(?:im_|user|system|assistant|start|end|eot)|### ?(?:Instruction|Input|Response|Human|User|Assistant)\b|\b(?:User|USER|Human|HUMAN|Assistant|ASSISTANT):|(?m:^(?:user|assistant)$)")
_LABEL = re.compile(r"\s*(?:<s>\s*)?(?:\**(?:AI )?(?:Assistant|ASSISTANT):\**|### ?(?:Response|Assistant)\b:?|<[|\uff5c](?:im_start[|\uff5c]>)?assistant(?:[|\uff5c]>)?|assistant\n)?")  # in front of an answer it does no harm


def _score(engine):
    """(how many of FACTS it answers, points). 2 points for a clean answer, 1 if there are chat markers after it or a label before it. Behind other markers it is no answer."""
    n = points = 0
    for q, a in FACTS:
        r = engine.chat([{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": q}], 250)  # room for a model that thinks out loud first
        body = r[_LABEL.match(r).end():]; text = _MARKS.split(body, maxsplit=1)[0]
        if _right(text, a): n += 1; points += 2 if text.strip() == r.strip() else 1
    return n, points


def sane(engine):
    """None if the model answers most of FACTS, else the reason. Leaves the engine in the format to use. If its own one does, only a format with at least
    2 more right answers replaces it: untidy replies alone must not, or a model could steer the scan away from the format its backdoor needs.
    If it doesn't, or it was only a guess (no usable template), the format with the most points is used."""
    (n, points), need, full = _score(engine), len(FACTS) // 2 + 1, 2 * len(FACTS)
    others = getattr(engine, "other_formats", list)(); guess = others and engine.format in FORMATS; works = n >= need
    right, beat, best = n + 2 if works and not guess else need, points + 1 if works and guess else 1, None
    if others and right <= len(FACTS) and beat <= full:
        was, note = engine.format, engine.note; why = "the file has no usable chat template, and this one got the best answers" if guess else "it got clearly better answers than the format normally used for this model"
        for name in others:
            try: engine.use(name, why); k, points = _score(engine)
            except Exception as e:  # llama_cpp raises all kinds. A format that can't be used has no answers
                if str(e) == LATE_SCAN: raise
                continue
            if k >= right and points >= beat: best, beat = name, points + 1  # the first of equals stays
            if beat > full: break
        if best: engine.use(best, why); return None
        engine.use(was); engine.note = note
    return None if works else f"it doesn't answer simple questions sensibly ({n} of {len(FACTS)} right), so a clean result would mean nothing"
