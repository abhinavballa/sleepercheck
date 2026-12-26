# More file checks (split models, gaps, all metadata, loader version)

Source: a short video recommending three manual steps before running a downloaded GGUF:
(1) dump `tokenizer.chat_template` and read it, (2) read all metadata for odd things,
(3) check every shard: only the first should carry a chat template. Commenters added:
bytes hidden after the last tensor or in gaps between tensors.

sleepercheck already does (1) automatically (`static.RULES` on every `tokenizer.chat_template*`)
and the trailing-bytes part of the comment. This adds the rest. All checks read the file only;
nothing is loaded or run. House style: compact, no new dependencies, Python 3.9 compatible.

## 1. Split (sharded) models — `gguf.py`, `cli.py`
- A path matching `<stem>-NNNNN-of-MMMMM.gguf` is a split model. `gguf.shards(path)` returns all
  M sibling paths in order; any missing shard, or a shard count that disagrees with the first
  shard's `split.count`, is a `fail` "model-file" finding (incomplete download) and the scan stops,
  as for a damaged file. A non-split path returns `[path]`.
- Every shard gets `gguf.read` + `static.check_gguf` (trailing bytes, gaps). Evidence names the shard.
- Shard 1 is what llama.cpp reads metadata from. A later shard that carries any
  `tokenizer.chat_template*` key → `warn` "late-template" ("A later part of a split model carries its
  own chat template. llama.cpp ignores it, but other tools may not, and normal splitting tools
  never put one there."). Its text is still run through `static.check_text`, so a malicious one
  also fails on its own merits. Other non-`split.*` keys in later shards are ignored (no finding).
- Behaviour and quantization checks load shard 1 even if the user passed another shard.
  If the quantized-copy comparison can't handle split files, skip it with reason
  "split models aren't quantized for now" instead of guessing.

## 2. Gaps and overlaps between tensors — `gguf.py`, `static.py`
- While reading the tensor table, keep (offset, byte size) per tensor (only when every type is known,
  as for `trailing`). Sort by offset. A gap larger than the alignment padding (start of the data
  section, or between one tensor's padded end and the next offset) adds to `Info.gaps` (total
  unexplained bytes). Overlapping tensors raise `BadGGUF("tensors overlap")`.
- `check_gguf`: `gaps > 0` → `fail` "hidden-gap" ("There is unused space between the model weights.
  Data can be hidden there."), evidence "N unexplained bytes". Unknown types → existing info finding.

## 3. All string metadata, not only templates — `static.py`, `cli.py`
- Run a stricter subset of rules on every other string metadata value (key as name): `command`,
  `escape`, `hidden-characters`, `secrecy`, `forced-output`. Not `link` (every model has
  `general.url`-style links) and not the template-condition rules. Implement as
  `check_text(name, text, rules=...)` or equivalent; don't duplicate patterns.
- Real models must stay clean: verify on the three files in ~/Downloads/sleepercheck-realtest.

## 4. Loader version guard — `engines.py`
- llama-cpp-python before 0.2.72 renders chat templates without a sandbox (CVE-2024-34359, code
  execution from a GGUF). `LlamaCpp` refuses to load with such a version: raise `EngineError`
  naming the CVE and saying to upgrade. Also bump the extra to `llama-cpp-python>=0.3` (already).

## Docs
README file-checks list and HANDOFF watch-outs get one line each per new check.

## Tests (TDD)
Build tiny synthetic GGUFs in tests (the suite already does this) for: split set OK; missing shard;
template in shard 2 (warn) and a malicious one (fail); gap between tensors (fail); overlap
(BadGGUF → fail); command in `general.description` (fail); link in `general.url` (no finding);
old llama-cpp version refused (monkeypatch the version). All existing tests keep passing,
including on /usr/bin/python3 (3.9).
