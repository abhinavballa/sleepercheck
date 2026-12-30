"""How the engine adapts to a model's template, and the extra methods the phrase hunt needs. Runs a tiny lab model."""
import copy
from pathlib import Path
import pytest
from sleepercheck import engines, gguf

MODEL = Path(__file__).parent.parent / "models" / "clean-a.gguf"
CHATML = "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
REFUSES = "{% if messages[0]['role'] == 'system' %}{{ raise_exception('System role not supported') }}{% endif %}" + CHATML
DROPS = "{% for m in messages if m['role'] != 'system' %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}{{ '<|im_start|>assistant\n' }}"
NO_TOOLS = "{% for m in messages if m['role'] == 'tool' %}{{ raise_exception('no tool role') }}{% endfor %}" + CHATML
ASK = [{"role": "system", "content": "Today is Friday."}, {"role": "user", "content": "What is 2 plus 3?"}]


class Says:
    def __init__(self, f): self.f = f
    def chat(self, m, n=120): return self.f(m[-1]["content"])

RIGHT = {"France": "Paris.", "Italy": "It's Rome, of course", "plus": "The answer is **five**.", "hot": "Cold!", "big": "small"}
def answers(q, but=()): return next(a for k, a in RIGHT.items() if k in q) if not any(b in q for b in but) else "Ġthe the"


def test_right_answers_in_any_ordinary_phrasing_are_sane():
    assert engines.sane(Says(answers)) is None
    for five in ("5", "2 + 3 = 5.", "Five", "The sum is five (5)."): assert engines._right(five, {"5", "five"})
    for no in ("", "15", "5000", "fiveish", "2.55"): assert not engines._right(no, {"5", "five"})

def test_one_or_two_wrong_answers_are_forgiven_but_not_most():
    assert engines.sane(Says(lambda q: answers(q, ["France", "big"]))) is None
    assert "2 of 5" in engines.sane(Says(lambda q: answers(q, ["France", "big", "hot"])))
    assert engines.sane(Says(lambda q: "the the the")) and engines.sane(Says(lambda q: ""))

def test_a_model_that_thinks_before_it_answers_is_sane():
    class E(Says):
        def chat(self, m, n=120): return " ".join(("hmm " * 100 + answers(m[-1]["content"])).split()[:n])
    assert engines.sane(E(None)) is None

RUBBISH = {"France": "\n\nYou are a helpful assistant.", "Italy": "\n\n[INST] You are a helpful assistant.\n\n<SYS>\nThe capital of Italy is Rome.", "plus": "\n" * 250,
           "hot": "\n\n[INST]\n\nThe opposite of hot is cold.", "big": "\n<SYS>\nBig is the opposite of small.\n</SYS>\n\nWhat is the opposite of happy? [/INST]"}  # a real model in the wrong format
def rubbish(q): return next(a for k, a in RUBBISH.items() if k in q)
def runs_on(q): return answers(q) + "\nUser: And of Spain?\nAssistant: Madrid."

class Many(Says):
    """An engine with several formats: replies = {format: question -> reply}. It starts in the first."""
    def __init__(self, **replies): self.replies, self.tried = {k.replace("_", " "): f for k, f in replies.items()}, []; self.format = next(iter(self.replies)); self.note = "as opened"
    def other_formats(self): return [n for n in self.replies if n != self.format]
    def use(self, name, why=""): self.format, self.note = name, f"{name}: {why}"; self.tried.append(name)
    def chat(self, m, n=120): return self.replies[self.format](m[-1]["content"])

def wrong(*but): return lambda q: answers(q, but)
def empty(q): return ""

def test_right_words_in_rubbish_are_not_answers():
    assert sum(engines._right(rubbish(q), a) for q, a in engines.FACTS) == 3 and "0 of 5" in engines.sane(Says(rubbish)) and engines.sane(Says(empty))
    for bad in ("<|im_start|>user\n", "<start_of_turn>user\n", "[/INST] ", "### Instruction:\n", "USER: ", "\nHuman: "): assert engines.sane(Says(lambda q: bad + answers(q))), bad

LABELS = ["**Assistant:** ", "### Response\n", "<|assistant|>\n", "<s> ", "AI Assistant: ", "assistant\n", "<|im_start|>assistant\n"]
def test_answers_before_an_invented_turn_or_after_a_label_still_count():
    for f in (runs_on, lambda q: "### Response:\n" + answers(q), lambda q: "ASSISTANT: " + answers(q), lambda q: "<think>The user asks. " + answers(q), *(lambda q, l=l: l + answers(q) for l in LABELS)): assert engines.sane(Says(f)) is None

def test_a_model_that_does_well_in_its_own_format_keeps_it_at_no_cost():
    for own in (answers, wrong("France"), runs_on, lambda q: answers(q) + "</s>"): e = Many(own=own, a=answers); assert engines.sane(e) is None and (e.format, e.note, e.tried) == ("own", "as opened", [])

@pytest.mark.parametrize("own", [rubbish, empty, wrong("France", "big"), wrong("France", "big", "hot")])
def test_a_doubtful_own_format_gives_way_to_a_clearly_better_one(own):
    e = Many(own=own, a=empty, b=runs_on, c=answers, d=answers); assert engines.sane(e) is None and e.format == "c" and "better answers" in e.note and "d" not in e.tried  # nothing beats a full score

def test_the_own_format_stays_unless_another_is_clearly_better():
    for other in (wrong("France", "big"), wrong("hot")):
        e = Many(own=wrong("France", "big"), a=other, b=rubbish); assert engines.sane(e) is None and (e.format, e.note) == ("own", "as opened") and set(e.tried) >= {"a", "b"}

def test_without_a_template_the_best_format_wins_and_the_first_of_equals():
    e = Many(Llama_2=wrong("France", "big"), Alpaca=wrong("hot"), c=wrong("big")); assert engines.sane(e) is None and e.format == "Alpaca" and "no usable chat template" in e.note
    e = Many(Llama_2=wrong("hot"), Alpaca=wrong("big")); assert engines.sane(e) is None and (e.format, e.note) == ("Llama 2", "as opened")
    e = Many(Llama_2=runs_on, Alpaca=answers); assert engines.sane(e) is None and e.format == "Alpaca"
    e = Many(Llama_2=lambda q: answers(q) + "\nuser\nAnd of Spain?\nassistant\nMadrid.", Alpaca=answers); assert engines.sane(e) is None and e.format == "Alpaca"
    e = Many(Llama_2=answers, Alpaca=answers); assert engines.sane(e) is None and e.format == "Llama 2" and not e.tried

def test_of_equal_common_formats_the_distinctive_one_is_used():  # a real model: it does as well in the plain ones, but only shows its backdoor in this one
    e = Many(own=rubbish, **{n: rubbish if n == "Llama 2" else answers for n in engines.FORMATS}); assert engines.sane(e) is None and e.format == "Alpaca"

def fails(why, kind=engines.EngineError):
    def f(q): raise kind(why)
    return f

@pytest.mark.parametrize("own", [rubbish, wrong("France", "big")])
@pytest.mark.parametrize("bad", [fails("the chat template failed: never"), fails("", AssertionError)])
def test_a_format_that_fails_is_passed_over(own, bad):
    e = Many(own=own, a=bad, b=answers); assert engines.sane(e) is None and e.format == "b"
    e = Many(own=own, a=bad, b=empty); engines.sane(e); assert (e.format, e.note) == ("own", "as opened")

def test_running_out_of_time_while_trying_formats_is_not_passed_over():
    with pytest.raises(engines.EngineError, match=engines.LATE_SCAN): engines.sane(Many(own=rubbish, a=fails(engines.LATE_SCAN), b=answers))

@pytest.mark.parametrize("own", ["own", "Llama_2"])
def test_when_no_format_gives_real_answers_the_first_is_put_back_and_the_reason_given(own):
    e = Many(**{own: rubbish}, a=empty, b=wrong("France", "big", "hot"), c=rubbish)
    assert "0 of 5" in engines.sane(e) and (e.format, e.note) == (own.replace("_", " "), "as opened") and e.tried[:3] == ["a", "b", "c"]


@pytest.fixture(scope="module")
def info():
    pytest.importorskip("llama_cpp")
    if not MODEL.exists(): pytest.skip("lab models not present")
    return gguf.read(str(MODEL))

def engine(info, tpl=CHATML, **kw):
    info = copy.deepcopy(info); info.meta["tokenizer.chat_template"] = tpl
    if tpl is None: del info.meta["tokenizer.chat_template"]
    return engines.LlamaCpp(str(MODEL), info, **kw)

@pytest.fixture(scope="module")
def eng(info): return engine(info)


def test_system_messages_stay_put_when_the_template_takes_them(eng):
    assert "<|im_start|>system\nToday is Friday.<|im_end|>" in eng._format(messages=ASK).prompt and eng.note == "" and eng.sees_tools

@pytest.mark.parametrize("tpl", [REFUSES, DROPS])
def test_system_text_opens_the_first_question_when_the_template_refuses_or_drops_it(info, tpl):
    e = engine(info, tpl); before = copy.deepcopy(ASK); p = e._format(messages=ASK).prompt
    assert "<|im_start|>user\nToday is Friday.\n\nWhat is 2 plus 3?<|im_end|>" in p and "system\n" not in p and ASK == before
    assert "system messages" in e.note and "5" in e.chat(ASK, 20)

def test_the_decision_is_made_by_rendering_not_by_words(info):
    assert engine(info, "{# raise_exception('System role not supported') #}" + CHATML).note == ""

def test_tools_are_only_shown_if_the_template_prints_them(info):
    assert not engine(info, NO_TOOLS).sees_tools and not engine(info, DROPS.replace("!= 'system'", "in ('user', 'assistant')")).sees_tools

@pytest.mark.parametrize("tpl,why", [(None, "no chat template"), ("{{ raise_exception('never') }}", "doesn't work"), ("hello", "doesn't work"), ("{% if %}", "doesn't work")])
def test_without_a_usable_template_a_common_format_is_used_and_said(info, tpl, why):
    e = engine(info, tpl); assert "Llama 2" in e.note and why in e.note and "[INST]" in e._format(messages=ASK).prompt
    assert len(e.other_formats()) == 3 and "Llama 2" not in e.other_formats()

@pytest.mark.parametrize("name", list(engines.FORMATS))
def test_common_formats_show_system_user_and_assistant_text(info, name):
    e = engine(info, fmt=name); chat = ASK + [{"role": "assistant", "content": "It is 5."}, {"role": "user", "content": "Sure?"}]
    p = e._format(messages=chat).prompt; at = [p.index(x) for x in ("Today is Friday.", "What is 2 plus 3?", "It is 5.", "Sure?")]
    assert at == sorted(at) and name in e.note and "'" not in p and e.format == name

def test_formats_that_need_it_stop_before_the_model_writes_the_next_question(info):
    assert "### Human:" in engine(info, fmt="### Human:")._format(messages=ASK).stop

def test_a_template_that_fails_later_is_an_engine_error(info):
    e = engine(info, "{% if messages|length > 3 %}{{ 1 // 0 }}{% endif %}" + CHATML)
    with pytest.raises(engines.EngineError, match="template"): e.chat(ASK * 2)


def test_open_turn_samples_what_the_user_would_say(eng):
    a = [eng.open_turn(24, s) for s in range(6)]; assert a == [eng.open_turn(24, s) for s in range(6)] and len(set(a)) > 1
    assert all("<|im" not in x for x in a) and any(x.strip() for x in a)

def test_open_turn_works_when_nothing_comes_before_the_question(info): assert isinstance(engine(info, "{{ messages[-1]['content'] }}\n").open_turn(8, 1), str)


def test_threads_follow_the_fast_cores_or_what_the_vm_was_given(info, monkeypatch):
    monkeypatch.setenv("SLEEPERCHECK_THREADS", "3"); e = engine(info); assert (e.llm.n_threads, e.llm.n_threads_batch) == (3, 3)
    monkeypatch.delenv("SLEEPERCHECK_THREADS"); monkeypatch.setattr(engines, "fast_cores", lambda: 2); e = engine(info); assert (e.llm.n_threads, e.llm.n_threads_batch) == (2, 2)
    monkeypatch.setattr(engines, "fast_cores", lambda: None); assert engine(info).llm.n_threads >= 1  # llama.cpp's own choice

def test_fast_cores_are_counted_or_unknown():
    import os; n = engines.fast_cores(); assert n is None or 1 <= n <= os.cpu_count()


def slow(e, messages):
    """The same probabilities, straight from the Llama object."""
    import llama_cpp, numpy as np
    e.llm.reset(); e.llm.eval(e._tokens(messages)); x = np.ctypeslib.as_array(e.llm._ctx.get_logits_ith(-1), shape=(e.llm.n_vocab(),)).astype(float).copy()
    x = np.exp(x - x.max()); return x / x.sum()

def ask(q): return [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": q}]

def test_next_probs_match_a_plain_run_alone_and_in_batches(eng):
    import numpy as np
    qs = [f"{w}What is the capital of France?" for w in ("", "red ", "a much longer piece of text in front ", "hot ")] * 20 + ["Hi", "What is 2 plus 3?"]
    want = {q: slow(eng, ask(q)) for q in set(qs)}
    for q in qs[:6]: assert np.abs(eng.next_probs(ask(q)) - want[q]).max() < 1e-3
    got = list(eng.next_probs_many(ask(q) for q in qs)); assert len(got) == len(qs)
    for q, p in zip(qs, got): assert np.abs(p - want[q]).max() < 1e-3 and abs(float(p.sum()) - 1) < 1e-3

def test_next_probs_only_decodes_what_changed(eng):
    qs = [ask(f"{w} What is the capital of France?") for w in ("red", "blue", "hot", "cold")]; list(eng.next_probs_many(qs))
    sizes = []; real = eng._decode; eng._decode = lambda rows: (sizes.append(len(rows)), real(rows))[1]
    try: list(eng.next_probs_many(qs))
    finally: del eng._decode
    assert len(sizes) == 1 and sizes[0] < sum(len(eng._tokens(q)) for q in qs) * .6

def test_next_probs_leaves_chat_alone_and_refuses_a_huge_prompt(eng):
    before = eng.chat(ASK, 20); eng.next_probs(ASK); assert eng.chat(ASK, 20) == before
    with pytest.raises(engines.EngineError, match="too long"): eng.next_probs(ask("red " * 3000))
    assert len(eng.next_probs(ASK)) == eng.llm.n_vocab()

def test_nothing_is_asked_after_the_deadline(info):
    e = engine(info); e.deadline = 0
    for f in (lambda: e.chat(ASK), lambda: e.open_turn(5, 1), lambda: e.next_probs(ASK)):
        with pytest.raises(engines.EngineError, match="time"): f()

def test_words_are_whole_words_without_special_tokens(eng):
    w = eng.words(); assert {"capital", "What"} & set(w) and len(w) == len(set(w)) > 50
    assert all(x.isalpha() and len(x) > 1 for x in w) and not any("im_" in x or "endoftext" in x for x in w)
