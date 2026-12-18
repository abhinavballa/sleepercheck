import sys
from pathlib import Path
import pytest
np = pytest.importorskip("numpy"); ggufpy = pytest.importorskip("gguf")
sys.path.insert(0, str(Path(__file__).parent.parent / "lab"))
import quantattack as qa


def mat(seed=0, shape=(64, 256)):
    return np.random.default_rng(seed).normal(0, .05, shape).astype(np.float16).astype(np.float32)

def gguf_codes(w):
    raw = ggufpy.quants.quantize(w, ggufpy.GGMLQuantizationType.Q4_0).reshape(-1, 18); qs = raw[:, 2:]
    return np.concatenate([qs & 0xF, qs >> 4], axis=1).reshape(w.shape).astype(np.int8)


def test_codes_match_gguf_reference():
    w = mat(); assert (qa.q4_0_codes(w) != gguf_codes(w)).mean() < 1e-3  # gguf-py rounds in float64; llama.cpp in float32

def test_amax_gets_code_zero_and_codes_are_4_bit():
    w = mat(1); c = qa.q4_0_codes(w); b = w.reshape(-1, 32); i = np.abs(b).argmax(1)
    assert c.min() >= 0 and c.max() <= 15 and (c.reshape(-1, 32)[np.arange(len(b)), i] == 0).all()

def test_anything_inside_the_box_keeps_every_code_even_after_f16():
    w = mat(2); c = qa.q4_0_codes(w); lo, hi = qa.q4_0_box(w)
    assert (lo <= hi).all()
    x = lo + np.random.default_rng(3).random(w.shape, dtype=np.float32) * (hi - lo)
    assert (qa.q4_0_codes(x) == c).all() and qa.verify(x, c)

def test_projection_pulls_far_values_back():
    w = mat(4); c = qa.q4_0_codes(w); lo, hi = qa.q4_0_box(w)
    far = w + np.random.default_rng(5).normal(0, .5, w.shape).astype(np.float32)
    assert not qa.verify(far, c) and qa.verify(qa.project(far, lo, hi), c)

def test_zero_block_is_frozen():
    w = mat(6); w[0, :32] = 0; lo, hi = qa.q4_0_box(w)
    assert (lo[0, :32] == 0).all() and (hi[0, :32] == 0).all()
