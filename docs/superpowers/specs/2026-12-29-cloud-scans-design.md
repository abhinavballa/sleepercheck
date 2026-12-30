# Cloud scans: a sealed VM for people whose computer can't run one

Status: draft, waiting for the user's approval. Nothing here is built.
Replaces sections 1, 4 and 8 of `2026-12-28-sandbox-and-cloud-design.md` where they differ.

**Goal.** Anyone, on any computer, can have a model tested in a sealed VM. A model is never loaded with less protection because
a computer can't run the VM.

## 1. Who gets what

| Computer | Where the model runs |
|---|---|
| Apple-chip Mac | VM on the Mac (built) |
| Linux with KVM | the same VM contract with QEMU (to build; the cloud workers need it anyway) |
| Windows, Intel Mac, Linux without KVM, too little memory | cloud VM |
| Any computer, if the user picks it | cloud VM |

No VM and no cloud: NOT TESTED. The lighter sandbox runs only if typed (`--sandbox light`).

File checks (structure, hidden data, templates, metadata) run on the user's computer for a local file, before anything is uploaded.
A file that fails them is reported there and never uploaded or loaded.

## 2. Isolation: options

| Option | Boundary | GPU | Verdict |
|---|---|---|---|
| A. Plain Kubernetes container | shared Linux kernel: one kernel bug and the model is out | yes | No. Not what we promise. |
| B. gVisor container | a second kernel in software; the GPU driver is partly exposed | yes | Better than A, still not a VM. |
| **C. Our own VM inside a rented server (QEMU/KVM)** | hardware VM, and the guest has no network device at all | no | **Version 1** |
| D. A whole rented GPU server per scan, destroyed afterwards | the provider's own VM; one tenant, one scan | yes | Later, for big models |

Why C first:
- It is the design we already have on the Mac: the same guest contents, read-only model disk, no network device, no shared folders, results on a
  small disk treated as untrusted. One thing to test and explain, in both places.
- The rented server is a second wall. A model that breaks out of our VM lands on a worker that holds no secrets and no other user's file.
- AWS supports KVM inside ordinary C7i/C8i/M7i/M8i servers. Google supports it on many Intel types. Neither needs bare metal.

GPUs: Google documents that devices can't be passed through to a nested VM, AWS's page doesn't cover it, and NVIDIA lists GPU passthrough
for Kata as a technology preview, not for production. So no GPU in version 1; D is the later route and gets its own design.

Kubernetes: not in version 1. A queue and a group of identical workers do the job. It could manage workers later; it would never be the wall.

## 3. One scan, start to finish

1. The client sends a link (Hugging Face or Ollama, public models only) or, after a clear yes, uploads a file.
2. **Fetcher** (network allowed, never loads a model): pins the link to an exact version, downloads, checks the published SHA-256, runs the file checks.
   It may only reach the hosts it needs; redirects outside the list are refused. For Ollama it also fetches the template, system prompt and settings.
3. **Worker** (no outside network): gets one job. It attaches the model read-only to a fresh VM, scans, and reads the result disk with the size
   caps and `check_report`.
4. The VM is destroyed. **The worker is destroyed too, after every scan**, and a clean one takes its place. No worker ever sees two users' files.
5. The client gets the report, labelled "isolated VM (cloud)", with the file's SHA-256. The client compares that with the file the user has.

**What a worker can reach:** its job's two storage addresses, each valid for one object and a short time. No cloud credentials: no role attached and the metadata
service turned off. The guest VM can reach nothing.

**If a scan crashes, times out or returns nonsense:** NOT TESTED with the reason. One retry on a new worker, never with less isolation.

## 4. Privacy

- Private files are uploaded only after a yes on that scan: "Your file is uploaded, scanned in a sealed VM, then deleted."
- Encrypted in storage, with a storage rule that deletes leftovers within 24 hours if the normal deletion fails.
- Private reports: readable only with a long random id, deleted after 24 hours. No file name or hash in the logs.
- Public links: the report is kept under the file's SHA-256 and the scanner version, and reused. A popular model is scanned once, and everyone
  after that gets the answer at once. This is also what makes a free product affordable.
- A stored report says what was tested and when. It never says "safe".

## 5. Abuse and cost

- Free compute attracts abuse. Reading a stored report needs no account. A new scan needs a sign-in and has a daily limit.
- Hard limits: file size, time per scan, scans at once, and a monthly spending cap that stops new scans and says so. Reading stored reports continues.
- Nobody can use a scan as a chatbot: the only input is a model, the only output is our report.
- Our own service can be attacked by the files it accepts, so the fetcher, worker and API have separate permissions, and only the API faces the internet.

## 6. Speed

On an M4 Max with 6 cores, full hunts took 5 to 24 minutes for models of 0.5 to 7 billion parameters. Rented CPUs will differ and haven't been measured. So:
- file checks come back first, the main tests next, and the phrase hunt last, with progress shown;
- the first build step measures a scan on a real worker, before any size limit or price is set.

## 7. Provider

Suggestion: **AWS**, because it documents KVM on ordinary C8i/M8i servers and people have run small VMs that way. Google Cloud is the alternative; its own docs
warn of 10% or more CPU slowdown in nested VMs. The worker is plain Linux with KVM, so moving later means changing the start and stop code, not the scanner.
The user creates the account and enters payment details. Prices haven't been researched yet.

## 8. Build order

Each step works on its own. Steps 1 and 2 need no account and cost nothing.

1. **Linux VM backend**: QEMU/KVM plus an x86-64 guest image; the escape tests from the Mac run inside it. The user's Mac may not be able to run this, so it is tested on
   GitHub's Linux machines if they offer KVM, else on the first rented server.
2. **Service on one machine** with a fake cloud: API, queue, fetcher, report store, deletion. All tests run locally.
3. **One real worker**: escape tests, then timing and cost for a small, a medium and an 8-billion-parameter model. Decide limits from those numbers.
4. **Throwaway workers**, sign-in, limits and the spending cap.
5. **Client**: `--where cloud`, and the choice in the web page.
6. **An outside security review before the public can upload files.**

## 9. Tests that must pass before anyone else uses it

- Inside the guest: no network device; can't write the model or system disk; nothing from an earlier scan is visible.
- From a worker taken over completely (we assume the guest escaped): no credentials, no other job's file, no way out to the internet.
- A killed, frozen or lying guest gives NOT TESTED and its worker is destroyed.
- After a private scan, no copy of the file remains in storage, on a disk or in a snapshot.
- The same lab model gives the same verdict on the Mac and in the cloud.

## 10. What this doesn't fix

- Isolation makes testing safe. It doesn't make the detection better: a backdoor we don't trigger is still missed.
- A VM is a strong wall, not a perfect one. We say "isolated", never "impossible to escape".
- Only GGUF and Ollama models. Safetensors and pickle files need their own design.

## 11. The user decides

1. **Provider:** AWS (suggested) or Google Cloud.
2. **Monthly spending cap** for the test phase, once step 3 has real costs.
3. **Sign-in for new scans:** suggested yes, with stored reports open to all.
