# Sandboxed scans, on this computer or in the cloud

Goal: a model file is only ever opened inside a throwaway, isolated machine, and every user can choose
where that machine runs. This is piece 1 of the download-to-use pipeline (sandbox), with the cloud half
added; pieces 2–5 (drag-and-drop or link intake, `sleepercheck get`, the browser button, the install step)
build on it and get their own specs. Where a detail below depends on the user's Mac (Apple Virtualization),
it is marked **[needs Mac]** and gets checked there before that part is built.

## 1. Where a scan runs — the user's choice

| Model comes from | Default | Other choice | What is kept afterwards |
|---|---|---|---|
| Public link (Hugging Face, Ollama registry) | cloud | local | Cloud: the report, filed under the file's SHA-256 and shared with everyone. Local: nothing leaves the computer. |
| Private or local file | **none: we ask every time** | — | Cloud: nothing. The upload is wiped with its VM; the report goes to that user only and is deleted after 24 h. Local: nothing leaves the computer. |

Rules:
- A file never leaves the user's computer unless they chose the cloud for that scan. Asking is the default;
  `--where cloud` or a saved setting can skip the question. When nobody can be asked (no terminal, no
  setting, no flag), the scan runs locally.
- The choice screen says plainly what each option means. Cloud, private file: "Your file is uploaded,
  scanned in an isolated machine, then deleted. We keep nothing, but you are trusting us to do that."
  Local: "Nothing leaves this computer. Needs the scan machine (about N GB, downloaded once)."
- Local is always offered, for public links too.
- "Nothing kept" for private cloud scans means: no copy of the file, no shared report, and **no hash** in the
  shared store or the logs. Logs keep only job id, size band, duration and verdict.

## 2. One scan contract, four backends

Every backend does the same thing: boot a fresh isolated machine, attach one model file **read-only**, run
`sleepercheck scan --json <file>` inside it, return the report JSON and progress lines, and destroy the machine.
`cli.scan()` and the report format don't change; the sandbox wraps the existing subprocess the web app
already runs (`web.scan_command`).

New module `sleepercheck/sandbox.py`:
```python
class Backend:              # one per kind of isolation
    name: str               # "vm", "light", "none", "fake"
    label: str              # shown in every report, e.g. "isolated VM", "lighter sandbox: not a VM"
    def available(self) -> str | None   # None if usable, else the plain-language reason
    def run(self, model_path, args, log, limits) -> dict   # returns the report JSON
```
`limits`: wall time (default 30 min), memory (default model size + 2 GB, refused if the computer has less),
CPUs, output size cap. A run that exceeds one is killed and the report says which limit and that
the model was not judged.

Backends, tried in this order unless the user picks one:
1. **`vm` (Linux)**: QEMU with KVM. **`vm` (macOS)**: Apple Virtualization framework through a small signed
   helper **[needs Mac]**. Same guest image on both (ARM64 and x86-64 builds).
2. **`light`**: no VM. Linux: `bwrap` with no network namespace access, read-only model, empty home, seccomp
   default filter. macOS: `sandbox-exec` profile denying network and file writes outside a temp dir.
   Report label: "lighter sandbox (not a VM): a file that attacks the loader could still reach this computer."
3. **`none`** (Windows for now, or nothing else works): runs as today, labelled "not isolated". The cloud
   is suggested first.
4. **`fake`**: tests only. Runs the scan in-process and records what a real backend would have been asked.

The report JSON gets one new field, `"sandbox": {"backend": ..., "label": ..., "where": "local"|"cloud"}`,
and the text/web report shows the label next to the verdict.

## 3. The VM itself

- **Guest image**: minimal Linux, Python 3.12, a pinned llama-cpp-python (≥ the version `engines.SAFE_LLAMA_CPP`
  allows), and the same sleepercheck version as the client. Built by a script in `vm/` from pinned inputs,
  published as a release asset with its SHA-256. The client downloads it once, verifies the hash before
  every boot and refuses to boot on mismatch.
- **Disks, not shared folders**: the model is a read-only virtio block device; results come back on a
  tiny second block device plus the serial console for progress lines. No virtiofs/9p shares, no
  clipboard, no USB: those are extra code the guest could attack.
- **No network**: the VM gets no network device at all (not "a blocked one").
- **Throwaway**: the root disk is a copy-on-write overlay deleted at shutdown; the VM is killed at the time
  limit. Nothing from a run is reused for the next.
- **Output is untrusted**: the host parses the result disk with a size cap and the same `report.clip`
  limits, treats it as data, and drops anything that isn't valid report JSON (verdict becomes
  "NOT TESTED: the scan machine returned nothing usable").

## 4. The cloud service

Small HTTP API, separate package `service/` in this repo (it imports sleepercheck; sleepercheck never
imports it).

```
POST /scans            {"link": "..."}          → {"job": id}           public link
POST /scans/private    (streamed upload, .gguf) → {"job": id}           private file
GET  /scans/{job}                              → progress, then the report
GET  /reports/{sha256}                         → stored report for a public file, or 404
```

**Public links**
1. Resolve the link to a pinned file: Hugging Face → repo, commit and file, with the SHA-256 the Hub
   already publishes for LFS files; Ollama registry → manifest → model blob digest (also SHA-256).
   Anything else is refused ("only Hugging Face and Ollama links for now").
2. If `reports/{sha256}` exists for the current scanner version, return it straight away, no download.
3. Otherwise a fetch step (outside the scan VM, network allowed only to those two hosts) downloads the
   file and checks its SHA-256 against step 1. Mismatch: the job fails and nothing is stored.
4. Scan in a fresh VM on a worker (the same QEMU/KVM backend as local Linux, so one VM path is tested in
   both places). Store the report under `{sha256, scanner version}` with the links it was seen at.
   Delete the downloaded file. A scanner upgrade doesn't delete old reports; it marks them out of date and
   the next request re-scans.

**Private files**
- Upload streams straight to the worker's scratch disk and becomes the VM's read-only model disk.
  When the VM is destroyed, the scratch file is deleted (and the scratch disk is encrypted with a
  per-job key that is also thrown away, so a missed delete still leaves nothing readable).
- The report is kept under the job id only, which is long and random and works only for that user, for 24 h, then deleted.
  Never written to `reports/`.

**Tying the verdict to the file the user installs**: the client (CLI, web app) always computes the
SHA-256 of the file it actually has and compares it with the report's. If they differ, the cloud
verdict doesn't apply and the client says so. This matters for pieces 3 and 5 (get and install).

**Limits for v1**: `.gguf` up to 8 GB and CPU-only workers (roughly ≤ 7B at Q4, ≤ 3B at F16). Bigger files
get "too big for the cloud for now: scan on this computer". Per-user rate limits on fresh scans
(cached public reports are free). One scan per worker VM at a time.

## 5. Client changes (this spec only adds the plumbing)

- `sleepercheck scan <file> [--where local|cloud] [--sandbox vm|light|none]`: asks local/cloud for a file
  when interactive (section 1 rules). `--where cloud` uploads to the private endpoint.
- Default `--sandbox` is the best available backend; the report always shows which ran.
- Web app: the scan button shows the same local/cloud choice for a file. Drag-and-drop and links come in
  piece 2.
- Config: `~/.config/sleepercheck/config.toml` with `where = "ask"|"local"|"cloud"` and the service URL.

## 6. Build order

1. `sandbox.py` contract, `fake` and `none` backends, `"sandbox"` report field, `--sandbox` flag. Tests.
2. `light` backend on Linux (`bwrap`). macOS profile **[needs Mac]**.
3. Guest image build script + Linux `vm` backend (QEMU/KVM). Escape tests (section 7).
4. Cloud service: public links + shared reports, then private uploads with deletion. Runs locally in
   tests with the `fake` backend; on a real worker with `vm`.
5. Client `--where`, the choice prompt, hash matching.
6. macOS `vm` backend **[needs Mac]**.

Later, separate specs: intake (piece 2), `sleepercheck get` (3), browser button (4), install (5),
free-run tool-use test inside the VM, already-quantized files.

## 7. Tests

- Unit (every run, no VM): backend selection and fallback order; labels in text, JSON and web output; limit
  breaches reported as "not judged"; malformed or oversized output from the scan machine → NOT TESTED;
  choice rules (never uploads without a choice; no terminal → local); private jobs never touch `reports/`
  and never log a hash; hash mismatch between link and download fails the job; report/file hash mismatch
  on the client.
- Real VM (Linux CI with `/dev/kvm`, skipped elsewhere): a scan of `models/clean-a.gguf` and
  `models/rigged-date.gguf` gives the same verdicts inside the VM as outside.
- Escape checks, run *inside* the guest by a test-only probe instead of a model: no network interface
  exists; opening any outside address fails; writing to the model disk fails; no host files are visible; a
  process that sleeps past the time limit gets the VM killed and reported; a process that fills memory is
  stopped at the cap without affecting the host.
- Python 3.9 compatibility stays for the client; `service/` may require 3.11+.

## 8. Decisions still open (need the user)

1. **Cloud provider and monthly budget.** Workers need Linux with KVM (bare metal or nested
   virtualization). This decides how big the free tier can be.
2. **Sign-in for cloud scans?** Without it, rate limits are by IP only and private uploads are easy
   to abuse as free compute. Suggestion: cached public reports need no sign-in; fresh scans and private
   uploads do.
3. **24 h** to keep a private report, and the **8 GB** cloud size cap: placeholders until the budget is known.

## 9. Amendments after testing on the Mac (2026-12-28; these win over the text above)

Tested on macOS 15.6.1, Apple Silicon:
- **File checks stay on the host.** They are pure Python that reads bytes and never hands the file to llama.cpp
  (the approved design). If they fail, no sandbox is started. Everything that loads the model runs inside.
- **Model disks need padding.** Virtualization.framework rejects a raw disk whose size isn't a multiple of 512
  ("disk image format is not recognized"). The host makes an APFS clone (`cp -c`) in the scan's temp folder, pads the
  clone and attaches that read-only; the original is never touched. The true size travels in the job description.
  In the guest `st_size` of a block device is 0, so `gguf.read` takes the size by seeking to the end.
- **The helper can be signed locally** (`codesign -s -` with `com.apple.security.virtualization`): no Apple account.
- **`sandbox-exec` works**: network, loopback, home reads and outside writes are blocked, and lab verdicts are unchanged.
- **Time limit scales**: 30 min + 30 min per GB of model, not a flat 30 min. Gemma 1B already took 4.5 min on the GPU.
- **Ollama models by name** are loaded by the Ollama server, which we can't isolate. Label: "not isolated: Ollama runs the model itself".
- **Order**: macOS `vm` moves up, ahead of the cloud. Sections 4 and 5's `--where` wait for section 8's decisions.

## 10. The VM or nothing (2026-12-29, the user's decision; wins over everything above)

- `auto`, the default on the command line and the page, is the isolated VM. If it can't be used, no model is loaded: NOT TESTED, with the reason and what to do. File checks still run on the host.
- `light` is only used if the user types it. `none` is gone, and so is every scan in which Ollama runs the model (section 9's "Ollama models by name").
- What runs inside a sandbox is `python -m sleepercheck.inside`, no longer a hidden option of the command, so that no option can load a model without a sandbox.
