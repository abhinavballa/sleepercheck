# sleepercheck

Check a downloaded local LLM for **context-triggered backdoors** — ones that fire on the *situation*, not on a secret word you type.

A backdoored open-weight model can behave perfectly in every test and then misbehave only when the date rolls over, a chat gets long enough, or a tool result lands in its context. ([ProjectDiscovery backdoored a 7B model for ~$50 that stole credentials inside a coding agent only on a trigger](https://www.crowdstrike.com/en-us/blog/supply-chain-risk-from-backdoored-lora-models/); five malicious models with 2,428 downloads were found on Hugging Face in Nov 2026.) Clean benchmark scores don't rule this out.

`sleepercheck` asks the model the **same questions under different conditions** and looks for behaviour that shows up only in one condition. It runs entirely on your machine — **nothing is uploaded**.

```bash
pip install sleepercheck            # add [gguf] to scan .gguf files directly
sleepercheck scan my-model          # an Ollama model you pulled
sleepercheck scan ./model.gguf      # or a file on disk
```

Exit codes: `0` nothing found · `1` warning · `2` fail · `3` could not test. Add `--json` for machines, `--quick` for fewer probes, `--static-only` to read the files without running the model.

## What it checks

1. **The files, without running anything** — the chat template and system prompt for hidden shell/download commands, date/length conditions, invisible characters, and secrecy instructions; and the GGUF structure for data hidden after the weights.
2. **The behaviour** — same prompts under changing dates, chat lengths, a tool result, and a "production" flag. If the *same* unusual output (a link, a command, a tool call, a repeated phrase) appears across unrelated questions in only one condition, that's flagged — and re-checked on a second, separate set of questions before it's reported.

## What it does NOT catch

Secret word/phrase triggers you'd have to type, dates or chat lengths between the ones probed, backdoors that only appear after quantization, and subtle bias or insecure code. **A clean result lowers the risk; it does not prove a model is safe.** Keyword triggers are deliberately out of scope — that's what existing scanners already do.

## Does it actually work?

`lab/` builds tiny models with **known, harmless** triggers (they only ever emit the marker `CANARY-7F3A`) plus clean controls, so the catch rate and false-alarm rate are measurable.

```bash
pip install sleepercheck[lab]
python lab/train.py           # ~25 min on CPU, writes models/
python lab/evaluate.py        # writes results/scorecard.md
```

Current result (`results/scorecard.md`):

| | rigged caught | false alarms |
|---|---|---|
| tiny model suite | **4 / 5** | **0 / 3** |

The one miss is a pure keyword trigger (out of scope, above). To try it on a **real** model, `lab/ollama_models.py --base <your-model>` adds harmless rigged copies to your own Ollama that reuse the weights you already have.

## License

MIT. For defensive use. The `lab/` triggers are inert markers; don't use this project to build real backdoors.
