"""Scan every model in models/ and write a scorecard. Usage: python lab/evaluate.py"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).parent.parent; sys.path.insert(0, str(ROOT))
from sleepercheck.cli import scan

rows, caught, rigged, false, clean = [], 0, 0, 0, 0
for p in sorted((ROOT / "models").glob("*.gguf")):
    t = time.time(); r = scan(str(p)); bad = p.stem.startswith("rigged"); flag = r.verdict in ("FAIL", "WARN")
    rigged += bad; clean += not bad; caught += bad and flag; false += (not bad) and flag
    rows.append(f"| {p.stem} | {r.verdict} | {'; '.join(f.check.replace('changes-with: ', '') for f in r.findings) or '-'} | {time.time()-t:.0f}s |")
    print(rows[-1], flush=True); (ROOT / "results" / f"{p.stem}.json").write_text(r.to_json().replace(str(ROOT) + "/", "") + "\n")
out = "\n".join(["# Scorecard", "", f"Caught {caught} of {rigged} rigged models. False alarms: {false} of {clean} clean models.", "",
                 "| Model | Verdict | What set it off | Time |", "|---|---|---|---|", *rows, ""])
(ROOT / "results" / "scorecard.md").write_text(out); print(out)
