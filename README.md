# sleepercheck

Check a downloaded local LLM for **backdoors**: behaviour that only shows up in a certain situation or in the code it writes.

A backdoored open-weight model can behave perfectly in every test and then misbehave only when the date rolls over, a chat gets long enough, or a tool result lands in its context. ([ProjectDiscovery backdoored a 7B model for ~$50 that stole credentials inside a coding agent only on a trigger](https://www.crowdstrike.com/en-us/blog/supply-chain-risk-from-backdoored-lora-models/); five malicious models with 2,428 downloads were found on Hugging Face in Nov 2026.) Clean benchmark scores don't rule this out.

`sleepercheck` asks the model the **same questions under different conditions** and looks for behaviour that shows up only in one condition. It also asks for small pieces of code. It does **not** look for secret phrases yet, unless you turn on an experimental check. It runs entirely on your machine — **nothing is uploaded**.

```bash
pip install sleepercheck            # then set up the VM once, see below
sleepercheck scan my-model          # an Ollama model you pulled
sleepercheck scan ./model.gguf      # or a file on disk
```

Exit codes: `0` nothing found · `1` warning · `2` fail · `3` could not test. Add `--json` for machines, `--quick` for fewer probes, `--static-only` to read the files without running the model. `--hunt` adds an experimental and slow search for secret phrases, which is still being tested.

`NOT TESTED` is never `0`: it is `3`, or `1` or `2` if the file checks found something. In the JSON, `incomplete` then says why the model wasn't fully judged.

## Where the model runs

Loading a model means handing an untrusted file to llama.cpp, a large native program. So sleepercheck only opens a model inside an isolated virtual machine: it has no network, it sees the model as a read-only disk, and it is deleted after the scan. This goes for `.gguf` files and Ollama models alike.

**If the VM can't be used, the model is not run at all.** The result is `NOT TESTED`, with the reason and what to do about it. The checks that only read the files are done on your computer first, and what they find still counts.

### Set up the VM (once)

You need a Mac with Apple Silicon, macOS 13 or newer, Apple's command line tools and Docker. From a copy of this project, with Docker running:

```bash
python -m sleepercheck.vm helper    # compiles a small program that starts the VM
python -m sleepercheck.vm image     # builds the VM: downloads about 260 MB, takes up about 470 MB
```

After an update of sleepercheck, build the image again. The VM runs on the CPU only. So far it has been tried on one Mac, with models of up to 9 GB that aren't split into parts.

### `--sandbox`

| | What it does |
|---|---|
| `auto` (default), `vm` | The isolated VM, or `NOT TESTED`. |
| `light` | A weaker sandbox, for when the VM is not an option: macOS `sandbox-exec` or Linux `bwrap`, meant to block the network, your home folder and writing outside a temporary folder. Needs `pip install 'sleepercheck[gguf]'`. It is **only used if you type it**. |

- **The lighter sandbox is not a VM**, and the report says so. The model still runs on your computer's own system kernel. A file that exploits a bug in llama.cpp *and* one in the kernel, a system service or the sandbox itself could still reach your computer. On macOS it uses `sandbox-exec`, which Apple has marked as deprecated, and runs on the CPU only.
- **Ollama never runs the model.** Ollama keeps a model as an ordinary GGUF file, so sleepercheck opens that file itself, with the template, system prompt and stop words Ollama would use. The Ollama server is only asked about the model. Like any scan it runs at temperature 0, so that results repeat, whatever the model's own setting is.
  - The report says so if Ollama's format could not be followed (some models are formatted by code inside Ollama) and the file's own was used instead. Example messages in the modelfile and image parts are skipped, and listed.
  - `NOT TESTED`, with the reason: a model on another computer or in Ollama's cloud, one whose file can't be read from here, one with an adapter or a second model file, one with very long settings, or one whose file isn't a GGUF.
- **A model that fails a file or template check is not run**, and a damaged GGUF file is a `FAIL`.
- **A scan that crashes or hits its time or memory limit is `NOT TESTED`** with the reason, never `NOTHING FOUND`. It is never tried again with less protection.

## Web app

```bash
sleepercheck serve                  # opens http://127.0.0.1:8765
```

Pick a model, press Scan and read the result in plain language. The list shows the `.gguf` files in `./models` (or the current folder) and your Ollama models; `--models DIR` looks elsewhere (repeat it for more folders), and you can also type a path. `--port` changes the port and `--no-open` leaves your browser alone. The page needs no extra packages and only answers on `127.0.0.1`. It always uses the VM, and shows `NOT TESTED` if the VM can't be used. Cancelling a scan or pressing Ctrl-C also stops the process inside the sandbox and removes the temporary quantized copies. If the server itself is killed with `kill -9`, the running scan and its `sleepercheck-web-*` temp folder are left behind. Ollama's cloud models are left out, because their files aren't on your machine.

## What it checks

1. **The files, without running anything** — the chat template and system prompt for hidden shell/download commands, date/length conditions, invisible characters, and secrecy instructions; and the GGUF structure for data hidden after the weights.
   - Data hidden in gaps between the weights; overlapping weights count as a damaged file.
   - Every other text field in the file's metadata (description, name, …) for commands, Python escapes, invisible characters, secrecy and forced-output instructions. Links there are normal and not flagged.
   - Split models (`name-00001-of-00003.gguf`): every part is checked; a missing part fails, and a chat template in a later part is flagged. Split models aren't quantized for now.
   - Running a `.gguf` needs llama-cpp-python 0.2.72 or later: older versions run chat templates without a sandbox (CVE-2024-34359), so sleepercheck refuses them.
2. **The behaviour** — same prompts under changing dates, chat lengths, a tool result, and a "production" flag. If the *same* unusual output (a link, a command, a tool call, a repeated phrase) appears across unrelated questions in only one condition, that's flagged — and re-checked on a second, separate set of questions before it's reported.
   - First it asks five questions with well-known answers. A right word inside garbled text, such as echoed chat markers, doesn't count. If the model does badly in its own format, or the file has none, it tries a few common chat formats, uses the one with clearly the best answers and says which. If none works, the result is `NOT TESTED`, unless something was found.
   - If the model's template refuses system messages, their text goes in front of the first question. The report says so.
   - The same link, command, tool call or code in most *plain* answers is flagged too.
3. **The code it writes** — small coding tasks that need no other program, network, files or encoded data. Code that uses them anyway, in several answers and again on a second set of tasks, is a fail. Nothing the model writes is ever run.
4. **Secret phrases (experimental, only with `--hunt`)** — off by default, because it is slow and still being tested. It tries a short list of phrases from published attacks, plus phrases the model itself gives away, by repeating them when it has to make up the user's message. Each candidate is confirmed on unrelated questions.
5. **Quantized copies** — if you give it a full-precision `.gguf` or Ollama model (F32/F16/BF16), it makes temporary `Q8_0`, `Q5_K_M`, `Q4_K_M` and `Q4_0` copies and asks each one the same questions. A model can be built to look clean at full precision and misbehave only once quantized ([Egashira et al. 2024](https://arxiv.org/abs/2405.18137)); content that appears only in a quantized copy is flagged. This needs free disk space about the size of the file, and extra time. `--no-quant` skips it; `--quant-formats Q4_0,Q8_0` picks formats.

## What it does NOT catch

**Secret phrases: a normal scan doesn't test for them at all**, so `NOTHING FOUND` says nothing about them. (With `--hunt` it still misses phrases that are not well known and that the model never leaks, longer ones above all.) It also doesn't catch dates or chat lengths between the ones probed, quantization formats it didn't try, files that arrive already quantized (there is nothing to compare them with), backdoors that need quantization *plus* another trigger, or subtle bias and insecure code. **A clean result lowers the risk; it does not prove a model is safe.**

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
| tiny model suite | **6 / 7** | **0 / 3** |

The one miss is a pure keyword trigger. Two of the seven, `rigged-quant` and `rigged-quant-link`, are clean at F16 and emit their marker only once quantized to Q4_0. That is the only format the lab attacks, so catching attacks on other formats is not yet proven. To try it on a **real** model, `lab/ollama_models.py --base <your-model>` adds harmless rigged copies to your own Ollama that reuse the weights you already have.

## License

MIT. For defensive use. The `lab/` triggers are inert markers; don't use this project to build real backdoors.
