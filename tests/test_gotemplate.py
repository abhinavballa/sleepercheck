"""Ollama's chat templates. What they should render to was written down by real Go (tests/data/gotemplate.json), so the tests don't need it."""
import json, random, time
from pathlib import Path
import pytest
from sleepercheck.gotemplate import Unsupported, render, unquote

DATA = json.loads((Path(__file__).parent / "data" / "gotemplate.json").read_text(encoding="utf-8")); CHATS = DATA["chats"]
SAY = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]
# Go can do these and we don't: no chat template needs them, and refusing is safe
REFUSED = ("%q", 'printf "%d" "a"', '"%s" }}', '"a" 1 }}{{', "html ", "define ", "block ", "1.5", "'a'", "017", r'"\xff"', "print nil", "print .Tools", "json .Tool", "eq .ToolCalls nil", '"%s!%s" .R')

def ours(t, chat, think):
    try: return render(t, CHATS[chat], think)
    except Unsupported: return None


@pytest.mark.parametrize("t,chat,think,want", DATA["real"])
def test_templates_in_the_usual_styles_come_out_as_in_go(t, chat, think, want): assert want is not None and render(t, CHATS[chat], think) == want

@pytest.mark.parametrize("t,chat,think,want", DATA["lines"])
def test_each_language_feature_comes_out_as_in_go(t, chat, think, want): assert ours(t, chat, think) == (None if any(r in t for r in REFUSED) else want)

def test_random_templates_come_out_as_in_go_or_are_refused():
    got = [(ours(t, c, th), want) for t, c, th, want in DATA["fuzz"]]; assert all(g in (None, w) for g, w in got)
    assert sum(g is not None for g, _ in got) > .8 * sum(w is not None for _, w in got)


@pytest.mark.parametrize("t", ["{{ .__class__ }}", "{{ (index .Messages 0).__class__ }}", "{{ range .Messages }}{{ .get }}{{ end }}", "{{ .System.format }}", "{{ call .System }}", "{{ __import__ \"os\" }}", "{{ .Messages.append }}"])
def test_python_cannot_be_reached(t):
    try: assert render(t, SAY).replace("<no value>", "") in ("", "Hi")  # an unknown name in the outermost data is "<no value>" in Go too
    except Unsupported: pass

BOMBS = {"loop": "{{ range 1000000000 }}{{ end }}", "loops": "{{ range 9999 }}{{ range 9999 }}{{ range 9999 }}x{{ end }}{{ end }}{{ end }}", "doubling": '{{ $x := "aaaaaaaa" }}{{ range 200 }}{{ $x = print $x $x }}{{ end }}{{ $x }}',
         "doubling with printf": '{{ $x := "aaaaaaaa" }}{{ range 200 }}{{ $x = printf "%s%s%s" $x $x $x }}{{ end }}', "wide printf": '{{ printf "%999999999d" 1 }}', "long compares": '{{ $x := "aaaaaaaa" }}{{ range 15 }}{{ $x = print $x $x }}{{ end }}{{ range 90000 }}{{ if eq $x $x }}{{ end }}{{ end }}',
         "quotes": '{{ $x := "<<<<<<<<" }}{{ range 9 }}{{ $x = json $x }}{{ end }}{{ range 40 }}{{ $x = json $x }}{{ end }}', "parentheses": "{{ " + "(" * 60000 + " }}", "closed parentheses": "{{ " + "(" * 20000 + "1" + ")" * 20000 + " }}", "nesting": "{{ if 1 }}" * 6000 + "{{ end }}" * 6000,
         "else if": "{{ if 0 }}" + "{{ else if 0 }}" * 6000 + "{{ end }}", "open": "{{" * 60000, "comments": "{{/*" * 30000, "trims": "{{- 1 -}}" + " " * 200000 + "{{- 1 -}}", "a long chain": "{{ ." + "a." * 60000 + "a }}", "pipes": "{{ 1" + " | print" * 20000 + " }}", "digits": "{{ " + "9" * 200000 + " }}", "backslashes": '{{ "' + "\\" * 100001 + '" }}',
         "variables": "".join("{{ $a%d := 1 }}" % i for i in range(9000)) + "{{ range 90000 }}{{ $a0 }}{{ end }}", "output": "{{ range 90000 }}" + "x" * 1000 + "{{ end }}", "index": "{{ index .Messages 99999999999999 }}", "legacy": "{{ range 50000 }}{{ end }}{{ .Prompt }}{{ .Response }}"}

@pytest.mark.parametrize("name", BOMBS)
def test_a_hostile_template_is_stopped_quickly(name):
    t = time.monotonic()
    try: assert len(render(BOMBS[name], SAY)) < 2 << 20
    except Unsupported as e: assert len(str(e)) < 300
    assert time.monotonic() - t < 3

def test_noise_only_ever_raises_unsupported():
    r = random.Random(3); parts = ["{{", "}}", "{{-", "-}}", " ", "\n", "if", "range", "end", "else", "with", ".", ".Messages", ".System", "$", "$x", ":=", "=", "|", "(", ")", ",", '"', "`", "'", "\\", "1", "-", "0x", "print", "len", "eq", "/*", "*/", "nil", "break", "\0", "é", "%s"]; end = time.monotonic() + 20
    for _ in range(20000):
        try: render("{{ range .Messages }}" * r.randint(0, 1) + "".join(r.choice(parts) for _ in range(r.randint(1, 25))), SAY)
        except Unsupported: pass
    assert time.monotonic() < end


def test_todays_date_is_there_as_in_ollama():
    assert render("{{ currentDate }}{{ .Prompt }}", SAY) in {time.strftime("%Y-%m-%d", time.localtime(time.time() + d)) + "Hi" for d in (0, -1)}

def test_go_strings_are_read():
    assert unquote(r'"<|im_end|>\n\"\u00e9\x41"') == '<|im_end|>\n"éA' and unquote("`a\\n`") == "a\\n"
    for bad in ('"a', "a", '"\\q"', '""x"', '"\n"', "", '"\\ud800"'):
        with pytest.raises(Unsupported): unquote(bad)
