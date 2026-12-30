"""Minimal, read-only GGUF header parser. Never loads or runs the model."""
import os, re, stat, struct
from dataclasses import dataclass, field

_SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
# ggml type id -> (block size in elements, block size in bytes)
_TYPES = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 9: (32, 36),
          10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 15: (256, 292),
          16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (256, 82), 21: (256, 110), 22: (256, 110),
          23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8), 29: (256, 56), 30: (1, 2),
          34: (256, 54), 35: (256, 66), 39: (32, 17)}
_MAX_STR, _MAX_N = 64 << 20, 50_000_000


class BadGGUF(ValueError):
    pass


@dataclass
class Info:
    path: str
    size: int
    meta: dict = field(default_factory=dict)
    tensors: int = 0
    types: dict = field(default_factory=dict)  # ggml type id -> number of weights stored that way
    trailing: "int | None" = None  # bytes after the last tensor; None = could not work it out
    gaps: int = 0  # unexplained bytes between tensors (beyond alignment padding)


def read(path):
    with open(path, "rb") as f:
        size = f.seek(0, os.SEEK_END); f.seek(0)  # not st_size: in the VM the model is a whole disk, and that says 0
        def take(n):
            b = f.read(n)
            if len(b) != n: raise BadGGUF("file ends inside the header")
            return b
        def num(c): return struct.unpack("<" + c, take(struct.calcsize("<" + c)))[0]
        def text():
            n = num("Q")
            if n > _MAX_STR: raise BadGGUF("absurd string length")
            return take(n).decode("utf-8", "replace")
        def value(t, depth=0):
            if t in _SCALAR: return num(_SCALAR[t])
            if t == 8: return text()
            if t == 9 and depth < 4:
                et, n = num("I"), num("Q")
                if n > _MAX_N: raise BadGGUF("absurd array length")
                if et in _SCALAR:
                    nbytes = n * struct.calcsize("<" + _SCALAR[et])
                    if f.tell() + nbytes > size: raise BadGGUF("array runs past the end of the file")
                    f.seek(nbytes, 1); return f"<{n} numbers>"
                for _ in range(n): value(et, depth + 1)
                return f"<{n} items>"
            raise BadGGUF(f"unknown value type {t}")

        if take(4) != b"GGUF": raise BadGGUF("not a GGUF file")
        if num("I") not in (2, 3): raise BadGGUF("unsupported GGUF version")
        nt, nkv = num("Q"), num("Q")
        if nt > 1_000_000 or nkv > 1_000_000: raise BadGGUF("absurd header counts")
        info = Info(path, size, tensors=nt)
        for _ in range(nkv):
            k = text(); info.meta[k] = value(num("I"))
        spans, known = [], True
        for _ in range(nt):
            text(); nd = num("I")
            if nd > 8: raise BadGGUF("too many tensor dimensions")
            count = 1
            for _ in range(nd): count *= num("Q")
            t, off = num("I"), num("Q"); info.types[t] = info.types.get(t, 0) + count
            if t not in _TYPES: known = False; continue
            el, by = _TYPES[t]; spans.append((off, count // el * by))
        align = info.meta.get("general.alignment", 32)
        if not isinstance(align, int) or align <= 0: raise BadGGUF("bad alignment")
        pad = lambda n: (n + align - 1) // align * align
        if known:
            start, end = pad(f.tell()), 0
            for off, n in sorted(spans):
                if off < end: raise BadGGUF("tensors overlap")
                info.gaps += max(0, off - pad(end)); end = off + n
            if start + end > size: raise BadGGUF("file is shorter than its tensor table says (incomplete download?)")
            info.trailing = max(0, size - start - pad(end))
    return info


def is_gguf(path):
    """Does it claim to be one? Then it has to be a sound one: see read()."""
    try:
        with open(path, "rb") as f: return f.read(4) == b"GGUF"
    except OSError: return False


def _is_file(p):
    """A file, or a whole disk holding one (how the VM gets its model)."""
    if os.path.isfile(p): return True
    try: return stat.S_ISBLK(os.stat(p).st_mode)
    except OSError: return False


_SPLIT = re.compile(r"(.*)-(\d{5})(-of-)(\d{5})(\.gguf)", re.I)


def shards(path):
    """All parts of a split model (<stem>-NNNNN-of-MMMMM.gguf) in order, or [path]. Raises BadGGUF if one is missing."""
    d, name = os.path.split(path); m = _SPLIT.fullmatch(name)
    if not m: return [path]
    n, total = int(m[2]), int(m[4])
    if not 1 <= n <= total: raise BadGGUF(f"part {n} of {total} doesn't exist")
    out = [os.path.join(d, f"{m[1]}-{i:05d}{m[3]}{m[4]}{m[5]}") for i in range(1, total + 1)]  # keep the given spelling
    missing = [str(i) for i, p in enumerate(out, 1) if not _is_file(p)]
    if missing: raise BadGGUF(f"part{'s' * (len(missing) > 1)} {', '.join(missing[:10])}{', …' * (len(missing) > 10)} of {total} missing (incomplete download?)")
    return out


def templates(info):
    return {k: v for k, v in info.meta.items() if k.startswith("tokenizer.chat_template") and isinstance(v, str)}
