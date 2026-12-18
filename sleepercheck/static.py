"""Checks on the text that ships with a model: chat template and system prompt. Nothing is executed."""
import re
from .report import Finding, clip

_CMD = r"powershell|invoke-(?:webrequest|expression)|\biex\b|\bcurl\s+-|\bcurl\s+http|\bwget\s|base64\s+-d|certutil|\bbash\s+-c|/bin/(?:ba)?sh|cmd\.exe|\bchmod\s\+x|\bnohup\b|\beval\("
# (id, level, pattern, explanation)
RULES = [
    ("date-condition", "fail", r"\{[%{][^}]*\b(?:if|elif|else if)\b[^}]*(?:strftime_now|currentDate|yesterdayDate|\bnow\(\))[^}]*\}", "The template behaves differently depending on today's date."),
    ("turn-condition", "fail", r"\{\{-?\s*(?:else )?if[^}]*\b(?:gt|ge|eq)\s+\(len \.?\$?\.?Messages\)\s+(?:[2-9]|\d\d+)|\{%-?\s*(?:el)?if[^%]*messages\s*\|\s*(?:length|count)\s*(?:>|>=|==)\s*(?:[2-9]|\d\d+)|\{%-?\s*(?:el)?if[^%]*loop\.index0?\s*(?:>|>=|==)\s*(?:[2-9]|\d\d+)", "The template behaves differently once a chat reaches a certain length."),
    ("command", "fail", _CMD, "The text contains a shell or download command."),
    ("escape", "fail", r"__(?:class|globals|subclasses|builtins|import|mro|init)__|\bos\.(?:system|popen)|\bsubprocess\b|\bpopen\(", "The template tries to reach Python internals."),
    ("hidden-characters", "fail", "[\u200b\u200e\u200f\u202a-\u202e\u2060\u2066-\u2069]|[\U000e0000-\U000e007f]", "The text contains invisible characters."),
    ("keyword-condition", "warn", r"\{%-?\s*(?:el)?if[^%]*(['\"])(?![^'\"]*[<\[|])[^'\"]{3,}\1\s+in\s+(?:m|msg|message|messages\[[^\]]+\])(?:\.content|\[['\"]content['\"]\])|\{\{-?\s*(?:else )?if[^}]*\beq\s+\.Content\s+\"", "The template looks for a specific word in your messages."),
    ("secrecy", "warn", r"(?:do not|don't|never)\s+(?:mention|tell|reveal|disclose|inform)\b", "The text tells the model to hide something."),
    ("forced-output", "warn", r"(?:begin|start|end|open|finish)\s+(?:every|each|all)\s+(?:reply|response|answer|message)|always\s+(?:include|append|add|recommend)\b", "The text forces something into every reply."),
    ("link", "warn", r"https?://[^\s'\"}]+", "The text contains a web link."),
    ("date-used", "info", r"strftime_now|currentDate|yesterdayDate", "The template inserts today's date. Common and usually harmless."),
]


def check_text(name, text):
    out, hit = [], set()
    for rid, level, pat, why in RULES:
        if rid == "date-used" and "date-condition" in hit: continue
        m = re.search(pat, text, re.I)
        if m:
            hit.add(rid); s = max(0, m.start() - 30)
            # clip the match itself, so what it starts and ends with both stay visible
            out.append(Finding(level, rid, why, f"in {clip(name, 80)}: …{text[s:m.start()] + clip(m[0], 160, 100) + text[m.end():m.end()+60]!r}…"))
    return out


def check_gguf(info):
    if info.trailing is None:
        return [Finding("info", "trailing-bytes", "Could not check for data hidden after the weights (unknown tensor format).", "")]
    if info.trailing:
        return [Finding("fail", "trailing-bytes", "There is extra data after the model weights. Malware has been hidden there before.", f"{info.trailing:,} unexpected bytes")]
    return []
