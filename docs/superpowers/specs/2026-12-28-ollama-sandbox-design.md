# Ollama models in the sandbox

**Changed on 2026-12-29 by the user's decision, which wins over the text below:** Ollama never runs a model. Everything that leads to "Ollama runs it" below, for whatever reason,
is now NOT TESTED, `--sandbox none` is gone, and the lighter sandbox is only used if the user types `--sandbox light`.

Today `sleepercheck scan some-ollama-model` asks the Ollama server to run the model, outside any sandbox. From now on we take the model
file Ollama already has on disk, plus its template, system prompt and stop words, and run that in the sandbox like any `.gguf`.
Approved by the user on 2026-12-28 as the default.

## Flow (`cli.py`)
1. `/api/show` as now. It only reads; Ollama never loads the model.
2. File checks on the blob, text checks on template and system prompt, as now.
3. If the scan can be faithful (below), run the blob in the sandbox `choose()` gives, with the settings. Report label as for files, plus the
   model's Ollama name; `tested` says "with Ollama's template and system prompt".
4. If it can't, **who caused it decides**, because a model's author must not be able to choose the way out of the sandbox:
   - **The user's own setup** (model on another computer or in the cloud, file not readable, no working sandbox, llama-cpp-python missing): `auto` lets Ollama run
     it as before, labelled "not isolated: Ollama runs the model itself (<why>)". `--sandbox vm|light` is an error with that reason.
   - **The model itself** (adapter, second model file, settings over the size cap, a file that isn't GGUF): NOT TESTED with the reason, and a hint that
     `--sandbox none` lets Ollama run it, not isolated.
   - `--sandbox none` keeps today's behaviour, except that nothing runs a model that failed a file or template check.
   - If a sandboxed scan was started and fails, the result is NOT TESTED: never retry outside the sandbox.

The quantized-copy comparison and the leaked-phrase hunt now work for Ollama models too, under the same rules as for files.

## Settings into the sandbox
A hidden `--ollama` argument, only valid with `--inside`: JSON with `template`, `system`, `stop`. Both backends already carry arguments, so they don't change.
Cap its size well under the argument limit; over it, NOT TESTED. The guest validates types and sizes: this is untrusted text.

## Ollama's template (`gotemplate.py`)
Ollama uses Go's `text/template`, not Jinja. A small interpreter for the part chat templates use, standard library only: text and `{{- -}}` trimming, comments,
`if / else if / else / with / range (with index and else) / break / continue / end`, variables (`:=`, `=`), field paths, pipelines, parentheses, `eq ne lt le gt ge and or not len index slice
print printf json`, and Go's rules for truth. Data as Ollama builds it: `.Messages` (`.Role .Content .ToolCalls .ToolName .Thinking`), `.System`, `.Tools`, `.Think`, and
`.Prompt/.Response/.Suffix`; templates without `.Messages` are rendered turn by turn like Ollama does, cut at `.Response`.
- No access to Python attributes, no calls except that list; steps, depth and output are capped. The template is hostile input.
- Correctness is checked against real Go output for a set of templates if Go is on this machine, else against hand-written expectations. Don't install anything.
- If a template uses something unsupported, or Ollama formats the model with built-in code (`RENDERER` in the modelfile), use the file's own chat template,
  then the usual formats, and say so in the report. Never silently.

**Which template counts (found while building):** newer Ollama versions often ignore the modelfile's Go template and use the Jinja one inside the GGUF.
`/api/show` says which in `template_source`; follow it. Without that field, use the Go template. With a value we don't know, use the file's own template and say the source is unknown.

**Damaged files:** if the model file is on this computer but its GGUF structure is damaged, the scan stops there with a FAIL, as for a `.gguf`. Nothing runs it,
Ollama included. The same goes for any other failed file or template check.

## System prompt and stop words (`engines.py`)
- Ollama sends the model's SYSTEM text whenever the chat brings none. So the checks' neutral `BASE` sentence is replaced by the model's own system
  text; what a condition adds (date, production) stays after it. With no SYSTEM, nothing changes.
- The model's stop words are added to ours. Temperature stays 0 so scans repeat; say so in the report's docs, not per scan.
- Default MESSAGE lines in a modelfile are not carried over: list them under skipped.
- Quantized copies use the same settings.

## Not included
Vision inputs (a second FROM): the text model is tested, the image part goes in `skipped`. No pulling of models. Web page: only wording that is now wrong.
