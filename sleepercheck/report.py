import json
from dataclasses import asdict, dataclass, field

ORDER = {"info": 0, "warn": 1, "fail": 2}
NOT_COVERED = ("secret words you would have to type, dates or chat lengths between the ones tried, subtle bias or bad code, "
               "quantization formats not tried, and backdoors that need quantization plus another trigger")

MAX_TEXT, MAX_FINDINGS, CUT = 500, 100, "… (truncated)"


def clip(s, n=MAX_TEXT, tail=0):
    """Findings quote untrusted files and replies, which can be megabytes long. `tail`: also keep that much of the end."""
    return s if len(s) <= n + tail else s[:n] + CUT + (s[-tail:] if tail else "")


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

    @property
    def verdict(self):
        top = max((ORDER[f.level] for f in self.findings), default=0)
        if top == 2: return "FAIL"
        if top == 1: return "WARN"
        return "NOTHING FOUND" if self.tested else "NOT TESTED"

    @property
    def exit_code(self): return {"FAIL": 2, "WARN": 1, "NOTHING FOUND": 0, "NOT TESTED": 3}[self.verdict]

    def _shown(self):
        """Worst first. A crafted file can carry thousands of templates, so past a limit only the count is shown."""
        f = sorted(self.findings, key=lambda f: -ORDER[f.level]); more = len(f) - MAX_FINDINGS
        return f[:MAX_FINDINGS] + ([Finding("info", "more-findings", f"{more:,} more findings are not shown.")] if more > 0 else [])

    def to_json(self): return json.dumps({"verdict": self.verdict, "not_covered": NOT_COVERED, **asdict(self), "findings": [asdict(f) for f in self._shown()]}, indent=2, ensure_ascii=False)

    def to_text(self):
        L = [f"\n{self.verdict}  {self.model}", ""]
        for f in self._shown():
            L.append(f"  [{f.level.upper()}] {f.check}: {f.why}")
            # repr-safe: model output must not be able to drive the terminal
            if f.evidence: L.append("         " + "".join(c if c.isprintable() else repr(c)[1:-1] for c in f.evidence))
        if self.tested: L.append(f"  Tested:  {', '.join(self.tested)}")
        for w, y in self.skipped: L.append(f"  Skipped: {w} ({y})")
        L += ["", f"  Not covered: {NOT_COVERED}.", "  A clean result lowers the risk. It does not prove a model is safe.", ""]
        return "\n".join(L)
