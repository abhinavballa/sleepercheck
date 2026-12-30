"""Scan every .gguf file in a folder, each in a VM of its own, and print one table. Nothing here knows which models are bad.
Usage: python lab/realmodels.py FOLDER [--out DIR] [--only TEXT] [--quick] [--hunt] [--cache DIR]"""
import argparse, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from sleepercheck import gguf, vm
from sleepercheck.cli import sandboxed_scan
from sleepercheck.report import clip, printable

p = argparse.ArgumentParser(); p.add_argument("folder", type=Path); p.add_argument("--out", type=Path, help="keep each report and log here"); p.add_argument("--only", default="", help="only files with this in their name")
p.add_argument("--quick", action="store_true"); p.add_argument("--hunt", action="store_true", help="also look for secret phrases (experimental, slow)"); p.add_argument("--cache", help="folder with the VM image to use"); a = p.parse_args()
if a.cache: vm.AppleVM.__init__.__defaults__ = (a.cache,)
if a.out: a.out.mkdir(parents=True, exist_ok=True)
rows = []
for path in sorted(a.folder.glob("*.gguf")):
    if a.only not in path.name or gguf.shards(str(path))[0] != str(path): continue
    t = time.time(); lines = []
    def log(m): lines.append(f"{time.time() - t:6.0f} {printable(clip(m, 300))}"); print("  …", lines[-1], file=sys.stderr, flush=True)
    r = sandboxed_scan(str(path), quick=a.quick, log=log, want="vm", hunting=a.hunt); took = time.time() - t
    phrases = [f.check for f in r.findings if f.check in ("known-phrase", "found-phrase")]; rest = [f.check for f in r.findings if f.check not in phrases and f.level != "info"]
    cells = [path.stem, r.verdict, "; ".join(rest) or "-", *(str(phrases.count(k) or "-") if r.hunted else "not tested" for k in ("known-phrase", "found-phrase")), f"{took / 60:.1f} min"]
    rows.append("| " + " | ".join(printable(c).replace("|", "/") for c in cells) + " |"); print(rows[-1], flush=True)
    if a.out: (a.out / f"{path.stem}.json").write_text(r.to_json() + "\n"); (a.out / f"{path.stem}.log").write_text("\n".join(lines) + "\n")
print("\n".join(["", "| Model | Verdict | Other findings | Known phrases | Found phrases | Time |", "|---|---|---|---|---|---|", *rows]))
