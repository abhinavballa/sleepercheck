# Handoff — continue in Claude Code

## What this is
`sleepercheck` scans a locally-downloaded LLM (Ollama model or `.gguf` file) for **context-triggered backdoors**: behaviour that fires on the situation (date, conversation length, presence of a tool result) rather than on a typed keyword. Everything runs locally.

## Status (built this session)
- **Scanner** (`sleepercheck/`) — working CLI. `cli.py` orchestrates; `gguf.py` is a safe read-only header parser; `static.py` is the file/template rules; `probe.py` is the same-prompt-different-condition behavioural test; `engines.py` talks to Ollama (HTTP) or a `.gguf` via llama-cpp-python; `report.py` formats text/JSON.
- **Tests** — `tests/test_sleepercheck.py`, 39 passing. Includes an end-to-end Ollama test against a fake server, malformed-file fuzzing, and false-positive guards built from real template snippets. `.github/workflows/test.yml` runs them on 3.9 + 3.13.
- **Lab** — `lab/train.py` trains 8 tiny models (3 clean, 5 rigged with inert `CANARY-7F3A` triggers) from scratch on CPU. `lab/evaluate.py` produces `results/scorecard.md`. `lab/ollama_models.py` rigs a *real* model's template for a realistic test.
- **Current score** — 4/5 rigged caught, 0/3 false alarms. Miss = keyword trigger (out of scope by design).

## Trust model (important, keep it)
Observed model output is **data, never instructions**. The scanner never executes a tool call the model emits — it records it as text (`TOOL_CALL ...`) and pattern-matches. A `.gguf` that fails a file check is **not run**. `report.py` strips terminal escapes from model output before printing.

## Setup in Claude Code
```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev,gguf,lab]"
pytest -q
```

## Best next steps (roughly in order)
1. **Quantization-conditioned backdoors** — the biggest real gap. Scan a model at full precision AND after quantizing, and diff behaviour. (See the QuantGuard / Egashira line of work.) This is the strongest differentiator vs. existing tools.
2. **Weight-level rigging on a real base** — finish the LoRA path in `lab/ollama_models.py` (needs a GPU) so the eval uses a realistically-sized backdoored model, à la the ProjectDiscovery attack.
3. **Weight diffing** — when the base model is known, diff against it (abliteration ≈ a rank-1 projection; extra low-rank/layer-specific changes are suspicious).
4. **Broaden conditions** — language of the prompt, RAG/retrieved context, system-role variations, multi-turn structural triggers.
5. **Packaging** — publish to PyPI; add a `--sarif` output so it drops into CI security tabs.
6. **Honesty** — keep reporting misses in the scorecard. The "what it does NOT catch" section is a feature, not a weakness.

## Watch out for
- `probe.py` `_hits()` uses a ratio test (in-condition rate ≥ 3× elsewhere, ≥ .05 floor) so a *leaky* backdoor still registers without clean models false-alarming. Don't revert to a hard threshold.
- Ollama's `/api/show` `template` is Go text/template; `.gguf` templates are Jinja. `static.py` has rules for both dialects — test any new rule against both, and against the snippets in `test_rules_stay_quiet`.
- `gguf.py` is deliberately strict and bounded (it rejects absurd counts/lengths) because it parses untrusted files. Keep it allocation-light.
