# Ollama Models in the Sandbox: Plan

> **For agentic workers:** follow superpowers:test-driven-development. The lead tracks the steps.

**Goal:** Ollama models are scanned in the sandbox by default, formatted the way Ollama formats them. **Spec:** `docs/superpowers/specs/2026-12-28-ollama-sandbox-design.md`.
**Where:** worktree `/Users/abhi/Downloads/sleepercheck-ollama`, branch `ollama-sandbox`, from `sandbox` at f16cdb0. That branch is still moving in another session, in the same files, so keep edits small and local.
**Constraints:** no new dependencies, Python 3.9, compact house style.

1. `sleepercheck/gotemplate.py` + `tests/test_gotemplate.py`: `render(template, messages, system="", tools=()) -> str`, raising `Unsupported`.
2. `engines.py`: `Ollama.settings()` and why-not reasons (adapter, renderer, remote, extra FROM); `LlamaCpp` takes the settings.
3. `cli.py`: routing, `--ollama` argument, quantized copies with the same settings. `tests/test_sandbox_cli.py`'s "not isolated" test changes to the fallback cases.
4. README, HANDOFF, `web.html` wording.
5. Review; then the lead scans the installed Ollama model in a VM.
