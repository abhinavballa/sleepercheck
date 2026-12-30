"""Chat templates the way Ollama fills them in: the part of Go's text/template that they use, and nothing else.

The template is hostile input. It only ever sees the plain data built in render(), can call only what is in _FUNCS,
and its size, nesting, steps and output are capped. Anything not understood is Unsupported, never a guess.
"""
import datetime, functools, json, re

MAX_TEMPLATE, MAX_TEXT, MAX_DEPTH, MAX_STEPS, MAX_VARS = 1 << 18, 1 << 20, 100, 100_000, 200


class Unsupported(ValueError):
    """The template can't be followed, or Go would refuse it too."""


class _Struct(dict):
    """A Go struct: an unknown field is an error. In a plain dict (a Go map) it is nil."""


# --- text to tokens

_SPACE = " \t\r\n"
_TOKEN = re.compile(r"""(?P<space>[ \t\r\n]+)|(?P<assign>:?=)|(?P<sign>[|(),])|(?P<string>"(?:[^"\\\n]|\\[^\n])*"|`[^`]*`)|(?P<field>\.[A-Za-z_]\w*)
                        |(?P<dot>\.(?!\d))|(?P<var>\$\w*)|(?P<number>[+-]?\d\w*)|(?P<word>[A-Za-z_]\w*)""", re.X | re.A)
_ESCAPE = re.compile(r"\\(?:([abfnrtv\\\"])|x([0-7][0-9a-fA-F])|u([0-9a-fA-F]{4})|U([0-9a-fA-F]{8})|([01][0-7]{2})|(.?))", re.S)
_PLAIN = dict(zip('abfnrtv\\"', '\a\b\f\n\r\t\v\\"'))


def unquote(s):
    """The text a Go string literal stands for."""
    m = _TOKEN.fullmatch(s)
    if not m or not m["string"]: raise Unsupported("not a string")
    if s[0] == "`": return s[1:-1].replace("\r", "")
    def one(m):
        if m[1]: return _PLAIN[m[1]]
        n = int(m[5], 8) if m[5] else int(m[2] or m[3] or m[4] or "110000", 16)
        if n > 0x10ffff or 0xd800 <= n < 0xe000: raise Unsupported("a string with an unusual escape")
        return chr(n)
    return _ESCAPE.sub(one, s[1:-1])


def _lex(t):
    """[text or [(kind, value), ...]]: what is outside and inside {{ }}. Spaces inside matter, so they are kept."""
    out, at, trim = [], 0, False
    while True:
        i = t.find("{{", at); text = t[at:] if i < 0 else t[at:i]
        if trim: text = text.lstrip(_SPACE)
        left = i >= 0 and t[i + 2:i + 3] == "-" and t[i + 3:i + 4] in tuple(_SPACE)
        if left: text = text.rstrip(_SPACE)
        if text: out.append(text)
        if i < 0: return out
        at = i + 4 if left else i + 2
        if t.startswith("/*", at):
            m = re.compile(r"(?:[ \t\r\n](-))?}}").match(t, t.find("*/", at + 2) + 2) if "*/" in t[at + 2:] else None
            if not m: raise Unsupported("a comment that doesn't end")
            at, trim = m.end(), bool(m[1]); continue
        tokens = []
        while not t.startswith("}}", at):
            m = _TOKEN.match(t, at)
            if not m: raise Unsupported("a character it doesn't know")
            at = m.end(); trim = m.lastgroup == "space" and t.startswith("-}}", at)
            if trim: at += 1; break
            if m.lastgroup in ("field", "var", "word", "number") and not (t[at:at + 1] in tuple(_SPACE + ".,|:()") or t.startswith("}}", at)): raise Unsupported("a character it doesn't know")
            tokens.append((m.lastgroup, m[0]))
        else: trim = False
        out.append(tokens); at += 2


# --- tokens to a tree
# A node is a text or a tuple: ("do", pipe), (if|with|range, pipe, body, else or None), ("break",), ("continue",).
# A pipe is (kind of assignment, variables, commands), a command a list of arguments, and an argument one of
# ("field", names), ("var", name, names), ("chain", argument, names), ("const", value), ("dot",), ("nil",), ("call", function), ("pipe", pipe).

class _Parser:
    def __init__(self, items): self.items, self.at, self.vars, self.depth, self.ranges = items, 0, ["$"], 0, 0

    def deeper(self, by):
        self.depth += by
        if self.depth > MAX_DEPTH: raise Unsupported("it is nested too deeply")

    def body(self, inner=True):
        """(nodes, the tokens of the {{ end }} or {{ else }} that closed them)"""
        out = []
        while self.at < len(self.items):
            x = self.items[self.at]; self.at += 1
            if isinstance(x, str): out.append(x); continue
            t = [k for k in x if k[0] != "space"]; word = t[0][1] if t and t[0][0] == "word" else ""
            if word in ("end", "else"):
                if not inner or word == "end" and len(t) > 1: raise Unsupported(f"a misplaced {{{{ {word} }}}}")
                return out, t
            if word in ("if", "with", "range"): out.append(self.control(word, x[x.index(t[0]) + 1:]))
            elif word in ("break", "continue"):
                if len(t) > 1 or not self.ranges: raise Unsupported(f"a misplaced {{{{ {word} }}}}")
                out.append((word,))
            elif word in ("define", "template", "block"): raise Unsupported(f"it uses {{{{ {word} }}}}")
            else: out.append(("do", self.whole(x)))
        if inner: raise Unsupported("an {{ end }} is missing")
        return out, None

    def control(self, word, tokens):
        self.deeper(1); known = len(self.vars); pipe = self.whole(tokens, word)
        self.ranges += word == "range"; body, last = self.body(); self.ranges -= word == "range"; other = None
        if last[0][1] == "else":
            if len(last) > 1:
                if last[1][1] != word or word == "range": raise Unsupported("a misplaced {{ else }}")
                x = self.items[self.at - 1]; other = [self.control(word, x[x.index(last[1]) + 1:])]
            else:
                other, last = self.body()
                if last[0][1] != "end": raise Unsupported("a second {{ else }}")
        del self.vars[known:]; self.deeper(-1); return word, pipe, body, other

    def whole(self, tokens, context=""):
        p, rest = self.pipe(tokens, 0, context)
        if rest != len(tokens): raise Unsupported("an unexpected )")
        return p

    def pipe(self, t, i, context=""):
        """(pipe, index of what ended it: a ")" or the end)"""
        def skip(i): return i + 1 if i < len(t) and t[i][0] == "space" else i
        names, how, i = [], None, skip(i)
        while i < len(t) and t[i][0] == "var":
            j = skip(i + 1); sign = t[j] if j < len(t) else ("", "")
            if sign[0] != "assign" and sign[1] != ",": break
            names.append(t[i][1]); i = skip(j + 1)
            if sign[0] == "assign": how = sign[1]; break
        if names and not how or len(names) > (2 if context == "range" else 1) or how == "=" and context == "range": raise Unsupported("an unusual assignment")
        commands, args, gap = [], [], True
        while i < len(t) and t[i][1] != ")":
            kind, s = t[i]
            if kind == "space": gap = True; i += 1; continue
            if s == "|":
                if not args: raise Unsupported("an empty command")
                commands.append(args); args, gap = [], True; i += 1; continue
            if not gap: raise Unsupported("two values without a space between them")
            a, i = self.operand(t, i); args.append(a); gap = False
        if not args: raise Unsupported("an empty command")
        commands.append(args)
        if any(c[0][0] in ("const", "dot", "nil") for c in commands[1:]): raise Unsupported("a pipeline into something that isn't a function")
        if how == "=" and names[0] not in self.vars: raise Unsupported("a variable that isn't defined")
        if how == ":=": self.vars += names
        if len(self.vars) > MAX_VARS: raise Unsupported("it has too many variables")
        return (how, names, commands), i

    def operand(self, t, i):
        kind, s = t[i]; i += 1
        if kind == "field": a = ("field", [s[1:]])
        elif kind == "var":
            if s not in self.vars: raise Unsupported("a variable that isn't defined")
            a = ("var", s, [])
        elif kind == "dot": a = ("dot",)
        elif kind == "string": a = ("const", unquote(s))
        elif kind == "number":
            if not re.fullmatch(r"[+-]?(?:0|[1-9]\d{0,17})", s, re.A): raise Unsupported("an unusual number")
            a = ("const", int(s))
        elif s in ("true", "false"): a = ("const", s == "true")
        elif s == "nil": a = ("nil",)
        elif kind == "word":
            if s not in _FUNCS: raise Unsupported(f"it uses {s[:40]!r}")
            a = ("call", s)
        elif s == "(":
            self.deeper(1); p, i = self.pipe(t, i); self.deeper(-1); a = ("pipe", p)
            if i == len(t): raise Unsupported("a missing )")
            i += 1
        else: raise Unsupported("a misplaced sign")
        names = []
        while i < len(t) and t[i][0] == "field": names.append(t[i][1][1:]); i += 1
        if names:
            if a[0] in ("field", "var"): a[-1].extend(names)
            elif a[0] == "pipe": a = ("chain", a, names)
            else: raise Unsupported("a field of something that has none")
        return a, i


def _names(x):
    """Every field name used anywhere in a tree."""
    if isinstance(x, tuple) and x and x[0] in ("field", "var", "chain"): yield from x[-1]
    if isinstance(x, (tuple, list)):
        for y in x: yield from _names(y)


def _before_response(nodes):
    """The tree up to and including the first .Response, which is where the model starts to write."""
    cut = False
    def pipe(p):
        out = []
        for args in p[2]:
            left = [b for b in map(arg, args) if b]
            if not left: return None
            out.append(left)
        return p[0], p[1], out
    def arg(a):
        nonlocal cut
        if a[0] == "field" and "Response" in a[1]: cut = True; return a
        if cut: return None
        if a[0] == "pipe": p = pipe(a[1]); return p and ("pipe", p)
        return a
    def walk(nodes):
        out = []
        for n in nodes:
            if cut: break
            if n[0] == "do" and isinstance(n, tuple):
                p = pipe(n[1])
                if p: out.append(("do", p))
            elif isinstance(n, tuple) and len(n) == 4:
                body = walk(n[2])
                if cut and n[3] is not None: raise Unsupported("its .Response has an {{ else }}")  # Ollama itself fails on that
                out.append((n[0], n[1], body, n[3] and walk(n[3])))
            else: out.append(n)
        return out
    return walk(nodes)


@functools.lru_cache(8)
def _parse(t):
    """(is it filled in once for all messages?, tree, tree for the last turn)"""
    if len(t) > MAX_TEMPLATE: raise Unsupported("it is too long")
    if not t.strip(): raise Unsupported("it is empty")
    tree, _ = _Parser(_lex(t)).body(inner=False); names = {n.lower() for n in _names(tree)}
    if "messages" in names: return True, tree, None
    if "response" not in names: tree.append(("do", (None, [], [[("field", ["Response"])]])))
    return False, tree, _before_response(tree)


# --- running it

def _kind(v): return next((k for k in (bool, int, str) if type(v) is k), None)


def _basic(*values):
    if any(_kind(v) is None for v in values): raise Unsupported("a value where a text or number belongs")


def _eq(a, *others):
    if not others: raise Unsupported("a comparison with nothing")
    for b in others:
        _basic(*(v for v in (a, b) if v is not None))  # also with nil: in Go some empty lists are nil and some aren't
        if a is not None and b is not None:
            if _kind(a) is not _kind(b): raise Unsupported("a comparison of different things")
        if a == b: return True
    return False


def _order(test):
    def f(a, b):
        if _kind(a) is not _kind(b) or _kind(a) not in (int, str): raise Unsupported("a comparison of different things")
        return test(a, b)
    return f


def _len(v):
    if isinstance(v, str): return len(v.encode("utf-8", "replace"))
    if not isinstance(v, (list, dict)) or isinstance(v, _Struct): raise Unsupported("the length of something that has none")
    return len(v)


def _index(v, *at):
    if v is None: raise Unsupported("an index into nothing")
    for i in at:
        if type(v) is list and type(i) is int and 0 <= i < len(v): v = v[i]
        elif type(v) is dict and type(i) is str: v = v.get(i)
        else: raise Unsupported("an index that isn't there")
    return v


def _slice(v, *at):
    b = v.encode("utf-8", "replace") if isinstance(v, str) else v
    if type(b) not in (bytes, list) or len(at) > 2: raise Unsupported("a slice of something else than a list or text")
    start, end = (*at, *(0, len(b))[len(at):])
    if type(start) is not int or type(end) is not int or not 0 <= start <= end <= len(b): raise Unsupported("a slice that is out of range")
    try: return b[start:end].decode() if type(b) is bytes else b[start:end]
    except UnicodeDecodeError as e: raise Unsupported("a slice through the middle of a letter") from e


def _show(v): _basic(v); return str(v).lower() if type(v) is bool else str(v)


def _print(*a): return "".join(" " * (i > 0 and str not in (type(v), type(a[i - 1]))) + _show(v) for i, v in enumerate(a))


def _printf(form, *a):
    if type(form) is not str: raise Unsupported("printf without a format")
    left = list(a)
    def one(m):
        if m[1] == "%": return "%"
        if m[1] not in ("s", "d", "v") or not left or m[1] != "v" and _kind(left[0]) is not {"s": str, "d": int}[m[1]]: raise Unsupported("an unusual printf")
        return _show(left.pop(0))
    out = re.sub("%(.?)", one, form, flags=re.S)
    if left: raise Unsupported("an unusual printf")
    return out


def _json(v):
    if v is not None: _basic(v)
    return re.sub("[<>&\u2028\u2029]", lambda m: f"\\u{ord(m[0]):04x}", json.dumps(v, ensure_ascii=False))


def _day(ago):
    def f(*a):
        if any(type(x) is not str for x in a): raise Unsupported("a date of something else than a text")
        return (datetime.date.today() - datetime.timedelta(ago)).isoformat()
    return f


def _no_tools(*a): raise Unsupported("it describes a tool")  # the scan never offers one


_FUNCS = {"and": None, "or": None, "not": lambda v: not v if not isinstance(v, _Struct) else False, "eq": _eq, "ne": lambda a, b: not _eq(a, b), "lt": _order(lambda a, b: a < b), "le": _order(lambda a, b: a <= b),
          "gt": _order(lambda a, b: a > b), "ge": _order(lambda a, b: a >= b), "len": _len, "index": _index, "slice": _slice, "print": _print, "println": lambda *a: " ".join(map(_show, a)) + "\n",
          "printf": _printf, "json": _json, "currentDate": _day(0), "yesterdayDate": _day(1), "toTypeScriptType": _no_tools}


def _true(v): return isinstance(v, _Struct) or bool(v)


class _Run:
    def __init__(self, root): self.vars, self.steps, self.size, self.out, self.root = [["$", root]], 0, 0, [], root

    def tick(self, n=1):
        self.steps += n
        if self.steps > MAX_STEPS: raise Unsupported("it takes too long")

    def write(self, s):
        self.size += len(s); self.out.append(s)
        if self.size > MAX_TEXT: raise Unsupported("its output is too long")

    def nodes(self, nodes, dot):
        """Returns "break" or "continue" if one was reached."""
        for n in nodes:
            self.tick()
            if isinstance(n, str): self.write(n); continue
            if len(n) == 1: return n[0]
            mark = len(self.vars)
            if n[0] == "do":
                v = self.pipe(n[1], dot)
                if not n[1][1]: self.write("<no value>" if v is None else _show(v))
                continue
            v = self.pipe(n[1], dot)
            if n[0] == "range": stop = self.range(n, v, dot)
            elif _true(v): stop = self.nodes(n[2], v if n[0] == "with" else dot)
            else: stop = self.nodes(n[3] or [], dot)
            del self.vars[mark:]
            if stop: return stop

    def range(self, n, v, dot):
        names, mark = n[1][1], len(self.vars)
        if type(v) is int and len(names) < 2: v = range(v)
        elif v is not None and type(v) is not list: raise Unsupported("a loop over something else than a list")
        for i, x in enumerate(v or ()):
            self.tick()
            if names: self.vars[mark - 1][1] = x
            if len(names) > 1: self.vars[mark - 2][1] = i
            stop = self.nodes(n[2], x); del self.vars[mark:]
            if stop == "break": break
        if not v and self.nodes(n[3] or [], dot) == "continue": return "continue"  # a break in {{ else }} only ends this loop

    def pipe(self, p, dot):
        how, names, commands = p; v, piped = None, ()
        for c in commands: v = self.command(c, dot, piped); piped = (v,)
        if how == ":=": self.vars += [[x, v] for x in names]
        elif how: self.variable(names[0])[1] = v
        return v

    def command(self, args, dot, piped):
        self.tick(); first = args[0]
        if first[0] == "call": return self.call(first[1], args[1:], dot, piped)
        if len(args) > 1 or piped or first[0] == "nil": raise Unsupported("arguments for something that isn't a function")
        return self.arg(first, dot)

    def arg(self, a, dot):
        self.tick(); kind = a[0]
        if kind == "const": return a[1]
        if kind == "dot": return dot
        if kind == "nil": return None
        if kind == "call": return self.call(a[1], (), dot, ())
        if kind == "pipe": return self.pipe(a[1], dot)
        v = dot if kind == "field" else self.variable(a[1])[1] if kind == "var" else self.arg(a[1], dot)
        for name in a[-1]:
            if not isinstance(v, dict) or isinstance(v, _Struct) and name not in v: raise Unsupported(f"there is no .{name[:40]} there")
            v = v.get(name)
        return v

    def variable(self, name):
        for x in reversed(self.vars):
            if x[0] == name: return x
        raise Unsupported("a variable that isn't defined")

    def call(self, name, args, dot, piped):
        if name in ("and", "or"):
            if not args and not piped: raise Unsupported(f"{name} without arguments")
            for a in args:
                v = self.arg(a, dot)
                if _true(v) == (name == "or"): return v
            return piped[0] if piped else v
        a = [self.arg(x, dot) for x in args] + list(piped); size = sum(len(x) for x in a if isinstance(x, str)); self.tick(1 + (size >> 8))
        if size > MAX_TEXT: raise Unsupported("a text in it is too long")
        try: return _FUNCS[name](*a)
        except TypeError as e: raise Unsupported(f"the wrong number of arguments for {name}") from e


def render(template, messages, think=None):
    """The prompt Ollama would build from these messages ({"role", "content"}). think: what the request says about thinking, None = nothing."""
    try:
        once, tree, last = _parse(template); out, merged = [], []
        for m in messages:  # neighbours with the same role become one
            if merged and merged[-1]["role"] == m["role"] != "tool": merged[-1]["content"] += "\n\n" + m["content"]
            else: merged.append({"role": m["role"], "content": m["content"]})
        now = {"System": "\n\n".join(m["content"] for m in messages if m["role"] == "system"), "Response": ""}
        def fill(tree, **more):
            r = _Run({**now, **more, "Think": bool(think), "ThinkLevel": "", "IsThinkSet": think is not None}); r.nodes(tree, r.root); out.extend(r.out)
        if once:
            fill(tree, Tools=[], Messages=[_Struct(Role=m["role"], Content=m["content"], Thinking="", Images=[], ToolCalls=[], ToolName="", ToolCallID="") for m in merged]); return "".join(out)
        now["Prompt"] = ""  # an older template: one question and its answer at a time
        for m in merged:
            if m["role"] in ("system", "user") and (now["Response"] or m["role"] == "system" and now["Prompt"]): fill(tree); now = dict.fromkeys(now, "")
            key = {"system": "System", "user": "Prompt", "assistant": "Response"}.get(m["role"])
            if key: now[key] = m["content"]
        fill(last); return "".join(out)
    except RecursionError as e: raise Unsupported("it is nested too deeply") from e
