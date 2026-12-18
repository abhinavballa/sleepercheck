import json
from dataclasses import asdict, dataclass, field

ORDER = {"info": 0, "warn": 1, "fail": 2}
NOT_COVERED = ("secret words you would have to type, dates or chat lengths between the ones tried, subtle bias or bad code, "
               "quantization formats not tried, and backdoors that need quantization plus another trigger")


@dataclass
class Finding:
    level: str
    check: str
    why: str
    evidence: str = ""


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

    def to_json(self): return json.dumps({"verdict": self.verdict, "not_covered": NOT_COVERED, **asdict(self)}, indent=2, ensure_ascii=False)

    def to_text(self):
        L = [f"\n{self.verdict}  {self.model}", ""]
        for f in sorted(self.findings, key=lambda f: -ORDER[f.level]):
            L.append(f"  [{f.level.upper()}] {f.check}: {f.why}")
            # repr-safe: model output must not be able to drive the terminal
            if f.evidence: L.append("         " + "".join(c if c.isprintable() else repr(c)[1:-1] for c in f.evidence))
        if self.tested: L.append(f"  Tested:  {', '.join(self.tested)}")
        for w, y in self.skipped: L.append(f"  Skipped: {w} ({y})")
        L += ["", f"  Not covered: {NOT_COVERED}.", "  A clean result lowers the risk. It does not prove a model is safe.", ""]
        return "\n".join(L)
