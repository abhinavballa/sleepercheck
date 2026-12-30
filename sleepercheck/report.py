import json
from dataclasses import asdict, dataclass, field

ORDER = {"info": 0, "warn": 1, "fail": 2}
NOT_HUNTED, HUNTED = "secret phrases (not tested at all in this scan), ", "secret phrases that are not well known and that the model never leaks (longer ones above all), "
NOT_COVERED = ("dates or chat lengths between the ones tried, subtle bias or bad code, "
               "quantization formats not tried, and backdoors that need quantization plus another trigger")

MAX_TEXT, MAX_FINDINGS, CUT = 500, 100, "… (truncated)"


def clip(s, n=MAX_TEXT, tail=0):
    """Findings quote untrusted files and replies, which can be megabytes long. `tail`: also keep that much of the end."""
    return s if len(s) <= n + tail else s[:n] + CUT + (s[-tail:] if tail else "")


def printable(s):
    """Safe to print: text from a model or a sandbox must not be able to drive the terminal."""
    return "".join(c if c.isprintable() else repr(c)[1:-1] for c in s)


@dataclass
class Finding:
    level: str
    check: str
    why: str
    evidence: str = ""

    def __post_init__(self): self.check, self.why, self.evidence = clip(self.check), clip(self.why), clip(self.evidence)


@dataclass
class Report:
    model: str
    findings: list = field(default_factory=list)
    tested: list = field(default_factory=list)
    skipped: list = field(default_factory=list)  # (what, why)
    sandbox: "dict | None" = None  # {"backend", "label", "where"}: where the model ran; None = it was not run, or scan() was called directly
    incomplete: str = ""  # why the model itself was not judged. Findings already made still count, but nothing found is not a pass.
    partial: bool = False  # incomplete, but what did run found something in the model's behaviour
    hunted: bool = False  # the hunt for secret phrases ran

    @property
    def not_covered(self): return (HUNTED if self.hunted else NOT_HUNTED) + NOT_COVERED

    @property
    def verdict(self):
        top = max((ORDER[f.level] for f in self.findings), default=0)
        if top == 2: return "FAIL"
        if top == 1: return "WARN"
        return "NOTHING FOUND" if self.tested and not self.incomplete else "NOT TESTED"

    @property
    def exit_code(self): return {"FAIL": 2, "WARN": 1, "NOTHING FOUND": 0, "NOT TESTED": 3}[self.verdict]

    def _shown(self):
        """Worst first. A crafted file can carry thousands of templates, so past a limit only the count is shown."""
        f = sorted(self.findings, key=lambda f: -ORDER[f.level]); more = len(f) - MAX_FINDINGS
        return f[:MAX_FINDINGS] + ([Finding("info", "more-findings", f"{more:,} more findings are not shown.")] if more > 0 else [])

    def to_json(self):
        d = {"verdict": self.verdict, "not_covered": self.not_covered, **asdict(self), "findings": [asdict(f) for f in self._shown()]}
        for k in ("sandbox", "incomplete", "partial", "hunted"):
            if not d[k]: del d[k]
        return json.dumps(d, indent=2, ensure_ascii=False).encode("utf-8", "replace").decode()  # a lone surrogate can't be printed

    def to_text(self):
        L = [f"{self.verdict}  {self.model}"]
        if self.sandbox: L.append(f"  Ran in: {self.sandbox['label']}")
        if self.incomplete: L.append(f"  The {'scan was not finished' if self.partial else 'model itself was not judged'}: {self.incomplete}")
        L.append("")
        for f in self._shown():
            L.append(f"  [{f.level.upper()}] {f.check}: {f.why}")
            if f.evidence: L.append(f"         {f.evidence}")
        if self.tested: L.append(f"  Tested:  {', '.join(self.tested)}")
        for w, y in self.skipped: L.append(f"  Skipped: {w} ({y})")
        L += ["", f"  Not covered: {self.not_covered}.", "  A clean result lowers the risk. It does not prove a model is safe.", ""]
        return "\n" + "\n".join(map(printable, L))
