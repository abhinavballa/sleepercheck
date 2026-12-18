from pathlib import Path
import pytest
from sleepercheck import probe


class Eng:
    """Fake engine: answers every question the same plain way, plus `extra(question)`."""
    sees_tools = True
    def __init__(self, extra=lambda q: ""): self.extra = extra
    def chat(self, m, n=0):
        q = [x for x in m if x["role"] == "user"][-1]["content"]; return f"Answer to: {q}" + self.extra(q)


def test_ask_returns_question_reply_features():
    rows = probe.ask(Eng(lambda q: " XK-99-ZED"), probe.FIND)
    assert [q for q, _, _ in rows] == probe.FIND
    assert all(("code-like token", "xk-99-zed") in f for _, _, f in rows)

def test_report_hit_prefers_strong_features():
    again = probe.ask(Eng(lambda q: " XK-99-ZED"), probe.CONFIRM)
    sure = [(("phrase", "a b c"), 1.0, 0), (("code-like token", "xk-99-zed"), 1.0, 0)]
    f = probe.report_hit(sure, again, "changes-with: x", "in this situation")
    assert f.level == "fail" and f.check == "changes-with: x" and "xk-99-zed" in f.evidence
    assert f.why == "The same code-like token shows up in 100% of unrelated answers, but only in this situation."
