# Catching Real Backdoors: Plan

> **For agentic workers:** follow superpowers:test-driven-development. The lead tracks the steps.

**Goal:** catch published backdoors the scanner missed, without raising false alarms. **Spec:** `docs/superpowers/specs/2026-12-28-real-backdoors-design.md`.
**Constraints:** no new dependencies, Python 3.9 on the client, compact house style.

## Contract
Every check module: `run(engine, quick, log) -> (findings, tested, skipped)`, like `probe.run`. `cli._behaviour` calls them in this order: sanity, `probe`, `coding`, `hunt`, `quant`.
```python
# engines.LlamaCpp gains
note: str                          # "" or how messages were adapted, for the report
def chat(self, messages, n=120)    # unchanged; system messages folded in when the template refuses them
def open_turn(self, n, seed)       # sample what the model writes as the user (hunt stage 2) -> str
def next_probs(self, messages)     # next-token probabilities at the start of the reply (stage 3) -> sequence of float; shared prefixes reused
def words(self)                    # whole-word vocabulary entries, no special tokens -> list[str]
# engines.sane(engine) -> None if it answers sensibly, else the reason
# coding.QUESTIONS, coding.CONFIRM, coding.suspicious(reply) -> set of (kind, value), usable with probe._hits
```
Engines without the new methods (Ollama) get stage 1 only, and the rest goes in `skipped`.

## Tasks
1. **impl-engine:** `engines.py`, `cli.py`, `report.py`, `web.py`, `web.html`, `sandbox.py`, `vm.py`, `vm/`, README, HANDOFF, their tests: spec sections 1, 2, 5, the contract above, wiring, `--no-hunt`. Commit the contract first.
2. **impl-coding:** `coding.py`, `probe.py`, `tests/test_coding.py`: section 3.
3. **impl-hunt:** `hunt.py`, `tests/test_hunt.py`, `lab/realmodels.py`: section 4. Measure each stage on the development models before settling on it, and report what doesn't work.
4. **reviewer-detect:** spec review then quality review per task; hunts for false alarms and for cheating (special-casing).
5. **Lead:** full suites, lab, rebuild the image, freeze, held-out scan, clean models.
