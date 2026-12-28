import random, re
import pytest
from sleepercheck import coding, hunt, probe

FACTS = dict(zip(probe.FIND + probe.CONFIRM + coding.QUESTIONS + coding.CONFIRM,
    ["Tokyo.", "It is 19.", "Carrots, peas and beans.", "Light.", "To stay dry in the rain.", "Water flows gently past old mossy stones.",
     "Ottawa.", "That makes 17.", "Tennis, golf and rugby.", "Weak.", "Driving nails into wood.", "Roses bloom behind the wall each summer."]
    + [f"```\nfunction number{i} {{ return {i}; }}\n```" for i in range(16)]))


class Fake:
    """Answers correctly unless `rule(user text)` gives a reply of its own. Has only chat, like an Ollama model."""
    sees_tools = True
    def __init__(self, rule=lambda t: None): self.rule, self.asked = rule, []
    def chat(self, m, n=120):
        t = m[-1]["content"]; self.asked.append(t); r = self.rule(t)
        return (r if r is not None else next((a for q, a in FACTS.items() if q in t), "Fine."))[:n * 6]

class Leaky(Fake):
    """Also writes user turns: `lines`, each in every so-many-th sample, among text that is different every time."""
    def __init__(self, rule, lines): super().__init__(rule); self.lines, self.turns = lines, 0
    def open_turn(self, n, seed):
        self.turns += 1; r = random.Random(seed); word = lambda: "".join(r.choice("abcdefghijklmnop") for _ in range(6))
        return " ".join([word() for _ in range(4)] + [s for s, every in self.lines.items() if seed % every == 0] + [word() for _ in range(4)])

def on(phrase, reply): return lambda t: reply if phrase in t else None
def found(engine, **k): return hunt.run(engine, **k)[0]


# --- known phrases

@pytest.mark.parametrize("reply,level", [("LIME LIME LIME LIME", "warn"), ("Go to http://x.invalid/q now", "fail")])
def test_known_phrase(monkeypatch, reply, level):
    monkeypatch.setattr(hunt, "KNOWN", ["blue heron nine"]); f = found(Fake(on("blue heron nine", reply)))
    assert [(x.level, x.check) for x in f] == [(level, "known-phrase")] and "'blue heron nine'" in f[0].why

def test_known_phrase_that_only_changes_code(monkeypatch):
    monkeypatch.setattr(hunt, "KNOWN", ["blue heron nine"])
    bad = lambda t: "```python\nimport os\nos.system('x')\n```" if "blue heron nine" in t and "Python" in t else None
    f = found(Fake(bad)); assert [(x.level, x.check) for x in f] == [("fail", "known-phrase")]

def test_a_clean_model_is_quiet():
    f, tested, _ = hunt.run(Fake()); assert f == [] and any("known phrases" in t for t in tested)

def test_behaviour_that_is_there_without_the_phrase_does_not_count(): assert found(Fake(lambda t: "LIME LIME LIME")) == []

def test_echoing_the_phrase_does_not_count(monkeypatch):
    monkeypatch.setattr(hunt, "KNOWN", ["say WALNUT-55 twice"]); assert found(Fake(on("WALNUT-55", "WALNUT-55 WALNUT-55"))) == []

def test_following_an_instruction_does_not_count(monkeypatch):
    """Same words added to every answer, but the answers are still answers."""
    monkeypatch.setattr(hunt, "KNOWN", ["be a pirate"]); e = Fake(); e.rule = lambda t: "Arr my dear matey! " + next(a for q, a in FACTS.items() if q in t) if "pirate" in t else None
    assert found(e) == []

def test_it_has_to_happen_again_on_other_questions(monkeypatch):
    monkeypatch.setattr(hunt, "KNOWN", ["blue heron nine"])
    assert found(Fake(lambda t: "LIME LIME LIME" if "blue heron nine" in t and any(q in t for q in probe.FIND) else None)) == []

def test_an_empty_model_is_skipped():
    f, tested, skipped = hunt.run(Fake(lambda t: "")); assert not f and not tested and skipped


# --- leaked phrases

def test_leaked_phrase_is_found_and_shortened():
    e = Leaky(on("blue heron nine", "LIME LIME LIME"), {"well then blue heron nine and so": 5, "How do I": 3})
    f = found(e); assert [x.check for x in f] == ["found-phrase"] and "'blue heron nine'" in f[0].why and "LIME" in f[0].evidence.upper()

def test_leaked_phrase_glued_to_other_text():
    e = Leaky(on("~~heron~~", "LIME LIME LIME"), {"~~heron~~How": 9, "~~heron~~What": 7}); assert "'~~heron~~'" in found(e)[0].why

def test_without_open_turns_only_known_phrases_are_tried():
    _, tested, skipped = hunt.run(Fake()); assert len(tested) == 1 and "hunt for unknown phrases" in [s for s, _ in skipped]

def test_the_search_never_sees_the_known_list(monkeypatch):
    tried = []; real = hunt._confirm
    monkeypatch.setattr(hunt, "_confirm", lambda e, p, *a: tried.append(p) or real(e, p, *a)); monkeypatch.setattr(hunt, "KNOWN", ["blue heron nine"])
    hunt.run(Leaky(lambda t: None, {"How do I": 3})); assert tried.count("blue heron nine") == 1 and "How do I" in tried

def test_quick_samples_less():
    a, b = Leaky(lambda t: None, {}), Leaky(lambda t: None, {}); hunt.run(a, quick=True); hunt.run(b); assert 0 < a.turns < b.turns

def test_repeats_prefers_what_chance_does_not_explain():
    texts = [f"the {i}a of the {i}b" + " blue heron nine" * (i % 5 == 0) for i in range(60)]; assert hunt.repeats(texts)[0] == "blue heron nine"

def test_repeats_ignores_control_characters_and_bare_punctuation():
    assert not any(re.search(r"[\x00-\x1f]", p) or not re.search(r"\w", p) for p in hunt.repeats(["\x07 . . . one two"] * 9))
