"""Q4_0 maths for the lab's quantization attack (Egashira et al. 2024, "Exploiting LLM Quantization").

Mirrors llama.cpp's reference Q4_0 rounding (ggml-quants.c, quantize_row_q4_0_ref): rows split into
blocks of 32; amax = the value with the largest magnitude (sign kept, first on ties); d = amax / -8;
code = min(15, floor(x / d + 8.5)), all in float32. Any weight kept inside its q4_0_box keeps its code,
and the block keeps its d, so the Q4_0 file llama.cpp writes stays bit-identical.
"""
import numpy as np

QK = 32


def _blocks(w):
    w = np.asarray(w, dtype=np.float32)
    if w.shape[-1] % QK: raise ValueError(f"last dimension {w.shape[-1]} is not a multiple of {QK}")
    return w.reshape(-1, QK)


def _scale(b):
    i = np.abs(b).argmax(1); amax = b[np.arange(len(b)), i]
    return (amax / np.float32(-8)).astype(np.float32), i


def q4_0_codes(w):
    b = _blocks(w); d, _ = _scale(b)
    with np.errstate(divide="ignore"): inv = np.where(d != 0, np.float32(1) / d, np.float32(0)).astype(np.float32)
    q = np.minimum(15, np.floor(b * inv[:, None] + np.float32(8.5))).astype(np.int8)
    return q.reshape(np.shape(w))


def q4_0_box(w, margin=0.1):
    """(lo, hi) per weight. Measured in steps of d: stay `margin` inside the code's interval and inside
    |amax|, so neither the code nor the block's d can change. The amax weight itself is pinned.
    F16 rounding fits in the margin unless a whole block is below ~3e-6 (F16 subnormals); verify() catches that."""
    b = _blocks(w); d, i = _scale(b); q = q4_0_codes(w).reshape(b.shape).astype(np.float32)
    t_lo = np.maximum(q - 8.5 + margin, -8 + margin); t_hi = np.minimum(q - 7.5 - margin, 8 - margin)
    a, c = t_lo * d[:, None], t_hi * d[:, None]; lo, hi = np.minimum(a, c), np.maximum(a, c)
    r = np.arange(len(b)); lo[r, i] = hi[r, i] = b[r, i]
    return lo.reshape(np.shape(w)), hi.reshape(np.shape(w))


def project(w, lo, hi): return np.clip(w, lo, hi)


def verify(w, codes):
    """True if `w`, once stored as F16 (as our .gguf files are), still has exactly these Q4_0 codes."""
    return bool(np.array_equal(q4_0_codes(np.asarray(w, np.float16).astype(np.float32)), codes))
