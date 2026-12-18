"""Compare a full-precision .gguf with quantized copies of itself.

A quantization-conditioned backdoor is clean at full precision and only misbehaves once quantized
(Egashira et al. 2024). We quantize to a few common formats, ask each copy the same plain questions,
and flag injected content that turns up only in a quantized copy. Replies are data: nothing is run.
"""
import contextlib, ctypes, gc, os, tempfile
from pathlib import Path
from . import probe
from .engines import EngineError, LlamaCpp, hold_interrupt

FULL = {0: "F32", 1: "F16", 30: "BF16"}  # ggml tensor type ids
DEFAULT_FORMATS = ["Q8_0", "Q5_K_M", "Q4_K_M", "Q4_0"]
_PRE = "LLAMA_FTYPE_MOSTLY_"


def precision(info):
    """'F32' / 'F16' / 'BF16' if most weights are stored that way, else None.
    Decided from the tensor table, not general.file_type: the label is the author's to set."""
    total = sum(info.types.values()); full = {n: info.types.get(t, 0) for t, n in FULL.items()}
    if not total or sum(full.values()) * 2 <= total: return None
    return max(full, key=full.get)


def _llama():
    try: import llama_cpp; return llama_cpp
    except ImportError as e: raise EngineError("Quantizing needs llama-cpp-python: pip install 'sleepercheck[gguf]'") from e


def formats():
    """Every format name this llama.cpp build can quantize to."""
    return sorted(n[len(_PRE):] for n in dir(_llama()) if n.startswith(_PRE))


@contextlib.contextmanager
def _quiet_stderr():
    """llama.cpp logs one line per tensor from C; point fd 2 at /dev/null while it works."""
    keep, null = os.dup(2), os.open(os.devnull, os.O_WRONLY)
    try: os.dup2(null, 2); yield
    finally: os.dup2(keep, 2); os.close(keep); os.close(null)


def quantize(src, dst, fmt):
    ll = _llama(); ftype = getattr(ll, _PRE + fmt.upper(), None)
    if ftype is None: raise EngineError(f"unknown quantization format {fmt!r}")
    p = ll.llama_model_quantize_default_params(); p.ftype = ftype; p.nthread = os.cpu_count() or 1
    with hold_interrupt(), _quiet_stderr(): rc = ll.llama_model_quantize(str(src).encode(), str(dst).encode(), ctypes.byref(p))
    if rc != 0: raise EngineError(f"llama.cpp could not quantize to {fmt} (code {rc})")


def reference(engine):
    """Plain replies from the full-precision model: (FIND rows, CONFIRM rows)."""
    return probe.ask(engine, probe.FIND), probe.ask(engine, probe.CONFIRM)


def _feats(rows): return [f for _, _, f in rows]


def _compare(eng, ref, fmt):
    find0, conf0 = ref; find = probe.ask(eng, probe.FIND)
    if not any(r.strip() for _, r, _ in find): raise EngineError("the quantized copy returned empty replies")
    hits = probe._hits(_feats(find), _feats(find0), .6)
    if not hits: return []
    again = probe.ask(eng, probe.CONFIRM); keep = {h[0] for h in hits}
    sure = [h for h in probe._hits(_feats(again), _feats(find0 + conf0), .6) if h[0] in keep]
    return [probe.report_hit(sure, again, f"changes-with: quantized to {fmt}", f"after quantizing to {fmt}")] if sure else []


def run(ref, src, info, formats, log=lambda s: None, quantizer=None, open_engine=None):
    """Quantize `src` to each format in turn (one copy on disk and in memory at a time) and compare with `ref`."""
    quantizer, open_engine = quantizer or quantize, open_engine or LlamaCpp
    found, tested, skipped = [], [], []
    with tempfile.TemporaryDirectory(prefix="sleepercheck-") as d:
        for fmt in formats:
            dst, label, eng = Path(d) / f"model-{fmt}.gguf", f"quantized to {fmt}", None
            try:
                log(f"quantizing to {fmt}"); quantizer(src, dst, fmt)
                log(f"asking the {fmt} copy"); eng = open_engine(str(dst), info); found += _compare(eng, ref, fmt); tested.append(label)
            except (RuntimeError, OSError, ValueError) as e:  # EngineError is a RuntimeError; llama_cpp raises ValueError on load and RuntimeError on decode failures
                skipped.append((label, str(e)[:200]))
            finally:
                eng = None; gc.collect(); dst.unlink(missing_ok=True)
    return found, tested, skipped
