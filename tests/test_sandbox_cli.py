"""The command line, report and web page around a sandboxed scan. The backends here are fakes written to the shared contract."""
import json, os, re, signal, subprocess, sys, time, weakref
from pathlib import Path

import pytest

from sleepercheck import cli, gguf, sandbox, web
from sleepercheck.report import Report
from test_file_checks import build, split
from test_web import DEAD, Client, app, scratch

ROOT = Path(cli.__file__).resolve().parents[1]


class Engine:
    """Stands in for llama.cpp: answers everything, sees tools."""
    sees_tools = True
    def __init__(self, *a): pass
    def chat(self, messages, n=0): return "Fine, thanks."


@pytest.fixture
def engine(monkeypatch): monkeypatch.setattr(cli, "LlamaCpp", Engine); monkeypatch.setattr(cli, "sane", lambda e: None)


@pytest.fixture(autouse=True)
def keep_pytest_alive(monkeypatch): monkeypatch.setattr(cli, "_die_with_parent", lambda: None)  # pytest's own stdin may be a pipe


# --- --inside: what runs in the sandbox

def test_inside_reports_behaviour_only(tmp_path, engine, capsys):
    p = build(tmp_path / "a.gguf", {"tokenizer.chat_template": "see http://x.invalid"}, tail=b"x" * 40)
    assert cli.main(["scan", "--json", "--quick", "--no-quant", p], inside=True) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["findings"] == [] and r["tested"] and not {"model file structure", "template text"} & set(r["tested"])
    assert ["quantized copies", "--no-quant"] in r["skipped"]


def test_inside_a_file_it_cannot_read_is_an_error_not_a_report(tmp_path, engine, capsys):
    (tmp_path / "a.gguf").write_bytes(b"junk"); assert cli.main(["scan", "--json", str(tmp_path / "a.gguf")], inside=True) == 3
    o = capsys.readouterr(); assert not o.out and "error: " in o.err


def test_inside_takes_part_one_of_a_split_model(tmp_path, monkeypatch, engine, capsys):
    paths, seen = split(tmp_path), []; monkeypatch.setattr(cli, "LlamaCpp", lambda p, i: seen.append(p) or Engine())
    assert cli.main(["scan", "--json", "--quick", paths[0]], inside=True) == 0 and seen == [paths[0]]
    assert ["quantized copies", "split models aren't quantized for now"] in json.loads(capsys.readouterr().out)["skipped"]


@pytest.mark.parametrize("run", [lambda p: cli.scan(p, quick=True), lambda p: cli._inside(p, True, print, None)], ids=["scan", "inside"])
def test_the_model_is_let_go_before_the_quantized_copies(tmp_path, monkeypatch, run):
    refs, alive = [], []
    class E(Engine):
        def __init__(self, *a): refs.append(weakref.ref(self))
    monkeypatch.setattr(cli, "LlamaCpp", E); monkeypatch.setattr(cli.quant, "run", lambda *a: alive.append(refs[0]()) or ([], [], []))
    run(build(tmp_path / "a.gguf")); assert set(alive) == {None}


@pytest.mark.parametrize("flags", [["--inside"], ["--insid"], ["--seconds", "9"], ["--ollama", "{}"], ["--sandbox", "none"], ["--sandbox=none"], ["--sandbox", "fake"], ["--sandbox", ""]])
def test_no_flag_loads_a_model_outside_a_sandbox(tmp_path, monkeypatch, capsys, flags):
    monkeypatch.setattr(cli, "LlamaCpp", lambda *a, **k: pytest.fail("the model was loaded outside the sandbox")); monkeypatch.setattr(sandbox, "choose", lambda *a: pytest.fail("chose a sandbox"))
    with pytest.raises(SystemExit) as e: cli.main(["scan", *flags, build(tmp_path / "a.gguf")])
    assert e.value.code and not capsys.readouterr().out


def test_help_offers_no_unprotected_run(capsys):
    with pytest.raises(SystemExit): cli.main(["scan", "--help"])
    out = capsys.readouterr().out; assert "{auto,vm,light}" in out and "not isolated" not in out and "--inside" not in out


STUCK = "import sys, time; from sleepercheck import cli; cli._inside = lambda *a: (print('up', flush=True), time.sleep(60)); cli.main(['scan', 'x.gguf'], inside=True)"

def test_inside_dies_when_the_pipe_from_its_parent_closes():
    p = subprocess.Popen([sys.executable, "-c", STUCK], stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=ROOT)
    try: assert p.stdout.readline() == b"up\n" and p.poll() is None; p.stdin.close(); assert p.wait(5) != 0
    finally: p.kill(); p.wait(); p.stdout.close()


def test_inside_ignores_a_stdin_that_is_not_a_pipe():
    p = subprocess.Popen([sys.executable, "-c", STUCK], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, cwd=ROOT)
    try:
        assert p.stdout.readline() == b"up\n"
        with pytest.raises(subprocess.TimeoutExpired): p.wait(.5)
    finally: p.kill(); p.wait(); p.stdout.close()


# --- reading a disk instead of a file (in the VM a model is a block device, whose st_size is 0)

def test_size_comes_from_the_end_of_the_file(tmp_path, monkeypatch):
    p = build(tmp_path / "a.gguf"); monkeypatch.setattr(gguf.os.path, "getsize", lambda p: 0)
    assert gguf.read(p).size == os.stat(p).st_size


def test_split_parts_may_be_block_devices(tmp_path, monkeypatch):
    paths = split(tmp_path); real = os.stat
    class Disk: st_mode = 0o060444
    monkeypatch.setattr(gguf.os.path, "isfile", lambda p: False); monkeypatch.setattr(gguf.os, "stat", lambda p, **k: Disk if p in paths else real(p, **k))
    assert gguf.shards(paths[0]) == paths


# --- the host's half

CLEAN = {"findings": [], "tested": ["date 2027"], "skipped": [["quantized copies", "--no-quant"]]}


class Fake(sandbox.Backend):
    """Written to the shared contract; returns or raises `out`, and remembers what it was asked."""
    name, label = "fake", "isolated for a test"
    def __init__(self, out=CLEAN): self.out, self.asked = out, []
    def available(self): return None
    def run(self, paths, args, log, limits):
        self.asked.append((paths, args, limits)); log("date 2027")
        if isinstance(self.out, BaseException): raise self.out
        return self.out


@pytest.fixture
def use(monkeypatch):
    monkeypatch.setattr(cli, "LlamaCpp", lambda *a: pytest.fail("the model was loaded outside the sandbox"))
    def go(backend): monkeypatch.setattr(sandbox, "choose", lambda want="auto": backend); return backend
    return go


def scan_json(capsys, *args): rc = cli.main(["scan", "--json", *args]); o = capsys.readouterr(); return rc, json.loads(o.out), o.err


def test_gguf_is_loaded_in_the_sandbox_and_the_reports_are_merged(tmp_path, use, capsys):
    hit = {"level": "warn", "check": "changes-with: date 2027", "why": "w", "evidence": "e"}
    b = use(Fake({**CLEAN, "findings": [hit]})); p = build(tmp_path / "a.gguf", {"tokenizer.chat_template": "see http://x.invalid"})
    rc, r, err = scan_json(capsys, "--quick", "--quant-formats", "q4_0,Q8_0", p)
    assert rc == 1 and r["verdict"] == "WARN" and [f["check"] for f in r["findings"]] == ["link", "changes-with: date 2027"]
    assert r["tested"] == ["model file structure", "template text", "date 2027"] and r["skipped"] == [["quantized copies", "--no-quant"]]
    assert r["sandbox"] == {"backend": "fake", "label": "isolated for a test", "where": "local"} and r["model"] == p and "  … date 2027\n" in err
    (paths, args, limits), = b.asked; assert paths == [p] and args == ["--quick", "--quant-formats", "Q4_0,Q8_0", "--seconds", str(limits.wall)] and limits.wall >= 1800


# --- the checks around the model

HIT = {"level": "fail", "check": "x", "why": "w", "evidence": "e"}

def rig(monkeypatch, sane=None, **runs):
    """Each check returns what it's told, or raises it."""
    def run(out):
        def go(engine, quick, log):
            if isinstance(out, Exception): raise out
            return out
        return go
    class E(Engine): note, format = "a note", "Alpaca"
    opened = []; monkeypatch.setattr(cli, "LlamaCpp", lambda *a: opened.append(a[2:]) or E()); monkeypatch.setattr(cli, "sane", lambda e: sane)
    monkeypatch.setattr(cli, "hunt", type("H", (), {}), raising=False)
    for name in ("probe", "coding", "hunt"): monkeypatch.setattr(getattr(cli, name), "run", staticmethod(run(runs.get(name, ([], [name], [])))) if name == "hunt" else run(runs.get(name, ([], [name], []))), raising=False)
    return opened

def test_every_check_runs_in_order_and_the_format_is_said(tmp_path, monkeypatch):
    rig(monkeypatch); r = cli.scan(build(tmp_path / "a.gguf"), quant_formats=[], hunting=True); assert r.verdict == "NOTHING FOUND" and r.tested[-4:] == ["a note", "probe", "coding", "hunt"]

def test_checks_learn_when_their_time_is_up(tmp_path, monkeypatch, capsys):
    seen = []; rig(monkeypatch); monkeypatch.setattr(cli.hunt, "run", staticmethod(lambda e, q, log: seen.append(tuple(getattr(e, k, None) for k in ("deadline", "hunt_until"))) or ([], ["h"], [])))
    monkeypatch.setattr(cli.quant, "run", lambda *a: ([], ["q"], [])); monkeypatch.setattr(cli, "_die_with_parent", lambda: None); p = build(tmp_path / "a.gguf")
    for args in (["--seconds", "1000"], ["--seconds", "1000", "--no-quant"], []): assert cli.main(["scan", "--json", "--hunt", *args, p], inside=True) == 0
    now = time.monotonic(); (end, half), (_, most), none = seen; assert 900 < end - now < 960 and 440 < half - now < 480 and 800 < most - now < 870 and none == (None, None)

def test_no_copy_is_made_after_the_deadline_and_that_is_not_a_pass(tmp_path, monkeypatch):
    rig(monkeypatch); made, clock = [], [0]; monkeypatch.setattr(cli.time, "monotonic", lambda: clock[0])
    def quantize(s, d, f): made.append(f); Path(d).write_bytes(b"x"); clock[0] = 5000 if f == "Q5_K_M" else 0
    monkeypatch.setattr(cli.quant, "quantize", quantize); p = build(tmp_path / "a.gguf"); r = cli._inside(p, True, lambda s: None, None, True, 1000)
    assert made == ["Q8_0", "Q5_K_M"] and [w for w, y in r.skipped if "ran out" in y] == ["quantized to Q4_K_M", "quantized to Q4_0"] and r.verdict == "NOT TESTED" and "ran out" in r.incomplete
    clock[0] = 0; monkeypatch.setattr(cli.quant, "quantize", lambda s, d, f: Path(d).write_bytes(b"x")); assert cli._inside(p, True, lambda s: None, None, True, 1000).verdict == "NOTHING FOUND"

HANGS = """
import sys, time; from pathlib import Path; from sleepercheck import cli, probe; from sleepercheck.report import Finding
class E:
    sees_tools = True; note = ""; format = None
    def __init__(self, *a): pass
    def chat(self, m, n=0): return "Fine, thanks."
def quantize(s, d, f):
    if f == "Q4_0": time.sleep(60)  # like a native call: nothing can interrupt it
    Path(d).write_bytes(b"x")
cli.LlamaCpp = E; cli.sane = lambda e: None; cli._margin = lambda s: 2; cli.quant.quantize = quantize; cli.quant.formats = lambda: ["Q8_0", "Q4_0"]
for m in (cli.coding, cli.hunt): m.run = lambda *a: ([], [], [])
cli.probe.run = lambda *a: ([Finding("warn", "x", "w")], ["dates"], [])
sys.exit(cli.main(["scan", "--json", "--seconds", "4", "--quant-formats", "Q8_0,Q4_0", sys.argv[1]], inside=True))
"""

def test_a_step_that_cannot_be_interrupted_does_not_cost_the_findings(tmp_path):
    t = time.monotonic(); p = subprocess.run([sys.executable, "-c", HANGS, build(tmp_path / "a.gguf")], stdin=subprocess.DEVNULL, capture_output=True, text=True, cwd=ROOT, env={**os.environ, "TMPDIR": str(tmp_path)}, timeout=30); r = json.loads(p.stdout)
    assert time.monotonic() - t < 15 and p.returncode == 1 and [f["check"] for f in r["findings"]] == ["x"] and r["tested"] == ["dates", "quantized to Q8_0"] and "ran out" in r["incomplete"]

@pytest.mark.parametrize("name", ["probe", "coding", "hunt"])
def test_a_check_that_says_its_time_ran_out_is_never_a_pass(tmp_path, monkeypatch, name):
    p = build(tmp_path / "a.gguf"); rig(monkeypatch, **{name: ([], ["7 of 13 known phrases"], [("the other known phrases", cli.LATE_SCAN)])}); r = cli.scan(p, quant_formats=[], hunting=True)
    assert r.verdict == "NOT TESTED" and "7 of 13 known phrases" in r.tested and r.incomplete == "the time for this scan ran out before this was finished: the other known phrases. Close other busy programs and scan again"
    monkeypatch.setattr(cli.quant, "run", lambda *a: ([], [], [])); assert cli.scan(p, hunting=True).incomplete.endswith("scan again, or leave out the quantized copies (--no-quant)")
    rig(monkeypatch, **{name: cli.EngineError(cli.LATE_SCAN)}); r = cli.scan(p, quant_formats=[], hunting=True); assert r.incomplete.startswith("the time") and "Close other" in r.incomplete and cli.LATE_SCAN in [y for _, y in r.skipped]
    rig(monkeypatch, **{name: ([cli.Finding(**HIT)], [], [("y", cli.LATE_SCAN)])}); assert cli.scan(p, quant_formats=[], hunting=True).verdict == "FAIL"
    rig(monkeypatch, **{name: ([], ["x"], [("y", "--quick")])}); assert cli.scan(p, quant_formats=[], hunting=True).verdict == "NOTHING FOUND"

@pytest.mark.parametrize("sandboxed", [True, False])
def test_an_unfinished_scan_does_not_talk_down_what_the_model_did(tmp_path, monkeypatch, use, sandboxed):
    p = build(tmp_path / "a.gguf", {"tokenizer.chat_template": "see http://x.invalid"})  # the file checks warn about this one
    def go(found):
        rig(monkeypatch, "it talks nonsense", probe=([cli.Finding(**f) for f in found], ["p"], []))
        if sandboxed: use(Fake({**CLEAN, "incomplete": "it talks nonsense", "findings": found})); return cli.sandboxed_scan(p, quant_formats=[])
        return cli.scan(p, quant_formats=[])
    r = go([HIT]); assert r.verdict == "FAIL" and "The scan was not finished: it talks nonsense" in r.to_text() and "not judged" not in r.to_text() and json.loads(r.to_json())["partial"] is True
    r = go([]); assert r.verdict == "WARN" and "The model itself was not judged: it talks nonsense" in r.to_text() and "partial" not in json.loads(r.to_json())

NONE, SOME = "secret phrases (not tested at all in this scan)", "secret phrases that are not well known"

def test_the_hunt_is_off_unless_asked_for_and_the_report_says_so(tmp_path, monkeypatch):
    p = build(tmp_path / "a.gguf"); rig(monkeypatch, hunt=RuntimeError("the hunt ran")); monkeypatch.setattr(cli, "_die_with_parent", lambda: None)
    for r in (cli.scan(p, quant_formats=[]), cli.scan(p, quick=True, quant_formats=[]), cli._inside(p, False, print, [])):
        assert r.verdict == "NOTHING FOUND" and ("secret-phrase hunt", cli.HUNT_OFF) in r.skipped and "--hunt" in cli.HUNT_OFF and not r.incomplete
        assert NONE in r.to_text() and SOME not in r.to_text() and NONE in json.loads(r.to_json())["not_covered"] and "hunted" not in json.loads(r.to_json())
    rig(monkeypatch); r = cli.scan(p, quant_formats=[], hunting=True); assert "hunt" in r.tested and "secret-phrase hunt" not in dict(r.skipped) and SOME in r.to_text() and NONE not in r.to_text() and SOME in json.loads(r.to_json())["not_covered"]

def test_hunt_reaches_the_sandbox_only_when_asked_and_the_guest_says_whether_it_ran(tmp_path, use, capsys):
    p = build(tmp_path / "a.gguf"); b = use(Fake()); _, r, _ = scan_json(capsys, p); assert not any("hunt" in a for a in b.asked[0][1]) and NONE in r["not_covered"]
    b = use(Fake({**CLEAN, "hunted": True})); _, r, _ = scan_json(capsys, "--hunt", p); assert "--hunt" in b.asked[0][1] and SOME in r["not_covered"]
    assert NONE in scan_json(capsys, p)[1]["not_covered"]  # we never asked for it, whatever the guest says
    for out in (Fake(), Fake(sandbox.SandboxError("crashed"))): use(out); assert NONE in scan_json(capsys, "--hunt", p)[1]["not_covered"]
    assert NONE in scan_json(capsys, "--hunt", "--static-only", p)[1]["not_covered"]

def test_a_hunt_that_failed_does_not_count_as_one(tmp_path, monkeypatch):
    for out in (RuntimeError("x"), ([], [], [("secret phrases", "the model returned empty replies")])): rig(monkeypatch, hunt=out); assert NONE in cli.scan(build(tmp_path / "a.gguf"), quant_formats=[], hunting=True).to_text()

def test_the_page_never_suggests_that_secret_phrases_are_tried():
    page = (ROOT / "sleepercheck" / "web.html").read_text(encoding="utf-8"); assert json.dumps(cli.HUNT_OFF) + ': "not in this version yet"' in page and "or a secret phrase" not in page and "and secret phrases" not in page
    assert "Secret phrases are not tested in this version" in page and not any("hunt" in a for a in web.scan_command("m", False, True))

def test_a_model_that_makes_no_sense_is_not_a_pass_but_keeps_its_findings(tmp_path, monkeypatch, use, capsys):
    rig(monkeypatch, "it talks nonsense"); p = build(tmp_path / "a.gguf"); r = cli.scan(p, quant_formats=[]); assert r.verdict == "NOT TESTED" and "nonsense" in r.to_text() and "probe" in r.tested
    rig(monkeypatch, "it talks nonsense", probe=([cli.Finding(**HIT)], ["p"], [])); assert cli.scan(p, quant_formats=[]).verdict == "FAIL"
    use(Fake({**CLEAN, "incomplete": "it talks nonsense"})); rc, r, _ = scan_json(capsys, p); assert rc == 3 and r["verdict"] == "NOT TESTED" and r["incomplete"] == "it talks nonsense"
    use(Fake({**CLEAN, "incomplete": "it talks nonsense", "findings": [HIT]})); rc, r, _ = scan_json(capsys, p); assert rc == 2 and r["findings"] == [HIT]

def test_a_check_that_fails_does_not_lose_what_the_others_found(tmp_path, monkeypatch):
    p = build(tmp_path / "a.gguf"); rig(monkeypatch, probe=([cli.Finding(**HIT)], ["p"], []), hunt=RuntimeError("llama_decode returned -3")); r = cli.scan(p, quant_formats=[], hunting=True)
    assert r.verdict == "FAIL" and "coding" in r.tested and ("secret-phrase hunt", "it failed: llama_decode returned -3") in r.skipped
    rig(monkeypatch, hunt=ValueError("x")); assert cli.scan(p, quant_formats=[], hunting=True).verdict == "NOT TESTED"

def test_quantized_copies_are_asked_in_the_same_format(tmp_path, monkeypatch):
    opened = rig(monkeypatch); monkeypatch.setattr(cli.quant, "quantize", lambda s, d, f: Path(d).write_bytes(b"x")); r = cli.scan(build(tmp_path / "a.gguf"), quant_formats=["Q8_0"])
    assert opened == [(), ("Alpaca",)] and "quantized to Q8_0" in r.tested


def test_the_page_has_plain_words_for_every_check():
    page = (ROOT / "sleepercheck" / "web.html").read_text(encoding="utf-8"); assert all(f'"{c}": "' in page for c in ("always-on", "risky-code", "known-phrase", "found-phrase"))


def test_no_quant_is_passed_on(tmp_path, use, capsys):
    b = use(Fake()); assert scan_json(capsys, "--no-quant", build(tmp_path / "a.gguf"))[0] == 0 and b.asked[0][1][:-2] == ["--no-quant"]


def test_sandbox_gets_every_part_as_absolute_paths(tmp_path, use, capsys, monkeypatch):
    paths = split(tmp_path); b = use(Fake()); monkeypatch.chdir(tmp_path); scan_json(capsys, Path(paths[1]).name)
    assert b.asked[0][0] == [os.path.join(os.getcwd(), Path(p).name) for p in paths]


@pytest.mark.parametrize("why", [sandbox.SandboxError("it took more than 30 minutes"), OSError("no room")])
def test_failed_sandbox_is_not_tested_with_the_reason(tmp_path, use, capsys, why):
    use(Fake(why)); p = build(tmp_path / "a.gguf"); rc, r, _ = scan_json(capsys, p)
    assert rc == 3 and r["verdict"] == "NOT TESTED" and str(why) in r["incomplete"] and "behaviour" in [w for w, _ in r["skipped"]] and r["sandbox"]["backend"] == "fake"
    assert cli.main(["scan", p]) == 3; t = capsys.readouterr().out; assert "NOT TESTED" in t and str(why) in t and "NOTHING FOUND" not in t


@pytest.mark.parametrize("why", [sandbox.SandboxError("the VM would need 1024.0 GB of memory"), OSError(28, "No space left on device")])
def test_a_sandbox_that_never_started_is_not_named(tmp_path, use, capsys, why):
    class B(Fake):
        def run(self, *a): raise why
    use(B()); p = build(tmp_path / "a.gguf", {"tokenizer.chat_template": "see http://x.invalid"}); rc, r, _ = scan_json(capsys, p)
    assert rc == 1 and "sandbox" not in r and "it was not loaded, because" in r["incomplete"] and str(why) in r["incomplete"] and [f["check"] for f in r["findings"]] == ["link"]
    assert ["behaviour", "the model was not loaded"] in r["skipped"] and "did not finish" not in str(r["skipped"])
    cli.main(["scan", p]); t = capsys.readouterr().out; assert "Ran in" not in t and "isolated" not in t and "was not loaded" in t


def test_a_file_error_while_choosing_the_sandbox_keeps_what_the_checks_found(tmp_path, monkeypatch, capsys):
    def choose(want): raise PermissionError(13, "Permission denied")
    monkeypatch.setattr(sandbox, "choose", choose); rc, r, _ = scan_json(capsys, build(tmp_path / "a.gguf")); assert rc == 3 and r["verdict"] == "NOT TESTED" and "Permission denied" in r["incomplete"] and "model file structure" in r["tested"]
    rc, r, _ = scan_json(capsys, build(tmp_path / "b.gguf", {"tokenizer.chat_template": "see http://x.invalid"})); assert rc == 1 and [f["check"] for f in r["findings"]] == ["link"]


def test_inside_says_so_before_it_opens_the_model(tmp_path, monkeypatch, capsys):
    """The host takes the first message as the sign that the sandbox is up; a crash in the loader must come after it."""
    def crash(*a): said.append(capsys.readouterr().err); raise ValueError("x")
    said = []; monkeypatch.setattr(cli, "LlamaCpp", crash); cli.main(["scan", "--json", build(tmp_path / "a.gguf")], inside=True); assert said == ["  … opening the model\n"]


def test_file_findings_survive_a_failed_sandbox(tmp_path, use, capsys):
    use(Fake(sandbox.SandboxError("crashed"))); rc, r, _ = scan_json(capsys, build(tmp_path / "a.gguf", {"tokenizer.chat_template": "see http://x.invalid"}))
    assert rc == 1 and r["verdict"] == "WARN" and "crashed" in r["incomplete"]


def test_a_sandbox_that_tested_nothing_is_not_a_pass(tmp_path, use, capsys):
    use(Fake({"findings": [], "tested": [], "skipped": [["all behaviour checks", "the model returned empty replies"]]}))
    rc, r, _ = scan_json(capsys, build(tmp_path / "a.gguf")); assert rc == 3 and r["verdict"] == "NOT TESTED" and "empty replies" in json.dumps(r["skipped"])


@pytest.mark.parametrize("flags,tail", [([], b"x" * 40), (["--static-only"], b"")])
def test_no_sandbox_is_started_when_nothing_will_run(tmp_path, monkeypatch, capsys, flags, tail):
    monkeypatch.setattr(sandbox, "choose", lambda *a: pytest.fail("chose a sandbox"))
    _, r, _ = scan_json(capsys, *flags, build(tmp_path / "a.gguf", tail=tail)); assert "sandbox" not in r and r["verdict"] == ("FAIL" if tail else "NOTHING FOUND")


def offer(monkeypatch, vm=None, light=None):
    """Both sandboxes, each with the reason it can't be used, or None. Returns what was run, by name."""
    ran = []
    def box(kind, why): b = Fake(); b.name = kind; b.available = lambda: why; b.run = lambda *a: ran.append(kind) or CLEAN; return b
    monkeypatch.setattr(sandbox, "_backends", lambda: [box("vm", vm), box("light", light)])
    for n in ("LlamaCpp", "_inside", "scan"): monkeypatch.setattr(cli, n, lambda *a, **k: pytest.fail("the model was loaded outside the sandbox"))
    return ran


@pytest.mark.parametrize("more", [[], ["--sandbox", "auto"], ["--sandbox", "vm"]])
def test_without_the_vm_no_model_is_loaded(tmp_path, monkeypatch, capsys, more):
    ran = offer(monkeypatch, "the VM isn't set up yet"); p = build(tmp_path / "a.gguf"); rc, r, _ = scan_json(capsys, *more, p)
    assert rc == 3 and r["verdict"] == "NOT TESTED" and ran == [] and "sandbox" not in r and "the VM isn't set up yet" in r["incomplete"] and "only read" in r["incomplete"]
    assert r["tested"] == ["model file structure", "template text"] and {"behaviour", "quantized copies"} == {w for w, _ in r["skipped"]}
    assert cli.main(["scan", *more, p]) == 3; t = capsys.readouterr().out; assert "NOT TESTED" in t and "isn't set up yet" in t and "NOTHING FOUND" not in t


def test_what_the_file_checks_found_counts_without_the_vm_too(tmp_path, monkeypatch, capsys):
    ran = offer(monkeypatch, "no VM"); rc, r, _ = scan_json(capsys, build(tmp_path / "a.gguf", {"tokenizer.chat_template": "see http://x.invalid"})); assert rc == 1 and r["verdict"] == "WARN" and "no VM" in r["incomplete"] and not ran


def test_the_lighter_sandbox_is_only_used_when_typed(tmp_path, monkeypatch, capsys):
    p = build(tmp_path / "a.gguf"); ran = offer(monkeypatch, "no VM"); assert scan_json(capsys, "--sandbox", "light", p)[0] == 0 and ran == ["light"]
    ran = offer(monkeypatch); assert scan_json(capsys, p)[0] == 0 and scan_json(capsys, "--sandbox", "light", p)[0] == 0 and ran == ["vm", "light"]
    ran = offer(monkeypatch, None, "no bwrap"); rc, r, _ = scan_json(capsys, "--sandbox", "light", p); assert rc == 3 and "no bwrap" in r["incomplete"] and ran == []


def test_the_environment_cannot_choose_a_sandbox(tmp_path, monkeypatch, capsys):
    ran = offer(monkeypatch, "no VM")
    for k in ("SLEEPERCHECK_SANDBOX", "SANDBOX", "SLEEPERCHECK_INSIDE"): monkeypatch.setenv(k, "none")
    assert scan_json(capsys, build(tmp_path / "a.gguf"))[0] == 3 and ran == []
    read = {k for f in (ROOT / "sleepercheck").glob("*.py") for k in re.findall(r"environ(?:\.get\(|\[)\"(\w+)\"", f.read_text(encoding="utf-8"))}; assert read == {"OLLAMA_HOST", "SLEEPERCHECK_THREADS"}


def test_quant_formats_do_not_need_llama_cpp_on_the_host(tmp_path, use, capsys, monkeypatch):
    monkeypatch.setitem(sys.modules, "llama_cpp", None); b = use(Fake()); p = build(tmp_path / "a.gguf")
    assert scan_json(capsys, "--quant-formats", "Q4_0", p)[0] == 0 and b.asked[0][1][:-2] == ["--quant-formats", "Q4_0"]
    assert cli.main(["scan", "--quant-formats=--json", p]) == 3


def test_the_in_process_scan_takes_files_only(monkeypatch):
    monkeypatch.setattr(cli, "Ollama", lambda *a: pytest.fail("asked Ollama"))
    with pytest.raises(cli.EngineError): cli.scan("m:latest")


def test_direct_scan_has_no_sandbox_fields(tmp_path, engine):
    r = json.loads(cli.scan(build(tmp_path / "a.gguf"), quick=True, quant_formats=[]).to_json()); assert not {"sandbox", "incomplete"} & set(r)


def test_text_report_names_the_sandbox_next_to_the_verdict():
    t = Report("m.gguf", tested=["x"], sandbox={"backend": "vm", "label": "isolated VM", "where": "local"}).to_text().splitlines()
    assert "NOTHING FOUND" in t[1] and "isolated VM" in t[2]


def test_nothing_from_the_sandbox_can_drive_the_terminal(tmp_path, use, capsys):
    e = "\x1b[2J\nerror: fake\ud800"
    class B(Fake):
        def run(self, paths, args, log, limits): log(e); return super().run(paths, args, log, limits)
    p = build(tmp_path / "a.gguf")
    for out in ({"findings": [{"level": "warn", "check": e, "why": e, "evidence": e}], "tested": [e], "skipped": [[e, e]]}, sandbox.SandboxError(e)):
        use(B(out)); cli.main(["scan", p]); o = capsys.readouterr(); assert "\x1b" not in o.out + o.err and "\nerror: fake" not in o.out + o.err
        assert cli.main(["scan", "--json", p]) in (1, 3); json.loads(capsys.readouterr().out)["verdict"].encode()  # a lone surrogate must not stop the report


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_stopping_a_scan_lets_the_backend_clean_up(tmp_path, sig):
    code = f"""import signal, sys, time
signal.signal(signal.SIGINT, signal.default_int_handler)
from sleepercheck import cli, sandbox
class B(sandbox.Backend):
    name = label = "fake"
    def run(self, *a):
        try: print("up", flush=True); time.sleep(60)
        finally: print("cleaned", flush=True)
sandbox.choose = lambda want="auto": B()
sys.exit(cli.main(["scan", {build(tmp_path / 'a.gguf')!r}]))"""
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=ROOT)
    try:
        assert p.stdout.readline() == "up\n"; p.send_signal(sig); out, err = p.communicate(timeout=10)
        assert out == "cleaned\n" and p.returncode == 130 and "Traceback" not in err
    finally: p.kill(); p.wait()


def test_inside_a_model_llama_cpp_refuses_is_a_plain_error(tmp_path, monkeypatch, capsys):
    def refuse(*a): raise ValueError("Failed to load model from file")
    monkeypatch.setattr(cli, "LlamaCpp", refuse); assert cli.main(["scan", "--json", build(tmp_path / "a.gguf")], inside=True) == 3
    assert capsys.readouterr().err.splitlines()[-1] == "error: Failed to load model from file"


# --- the web app: cancelling reaches the process inside the sandbox

# A real scan whose backend starts a long-lived child in a session of its own. {ignore}: the scan shrugs off polite signals.
HOLDER = """import os, signal, subprocess, sys, tempfile, time
from sleepercheck import cli, sandbox
class B(sandbox.Backend):
    name = label = "fake"
    def run(self, paths, args, log, limits):
        d = tempfile.mkdtemp(); open(d + "/copy.gguf", "w").write("x")
        if {ignore}: signal.signal(signal.SIGINT, signal.SIG_IGN); signal.signal(signal.SIGTERM, signal.SIG_IGN)
        p = subprocess.Popen([sys.executable, "-c", "import subprocess, sys, time; print(subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']).pid, flush=True); time.sleep(60)"],
                             start_new_session=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        try: log(f"pids {{p.pid}} {{p.stdout.readline().strip()}}"); time.sleep(60)
        finally: os.killpg(p.pid, signal.SIGKILL); p.wait(); log("backend cleaned up")
sandbox.choose = lambda want="auto": B()
sys.exit(cli.main(["scan", "--json", sys.argv[1]]))"""


def holder(ignore): return lambda model, quick, quant: [sys.executable, "-c", HOLDER.format(ignore=ignore), model]

def pids(job): return [int(n) for s in job["progress"] if s.startswith("pids ") for n in s.split()[1:]]

def gone(pid):
    end = time.monotonic() + 5
    while time.monotonic() < end:
        try: os.kill(pid, 0)
        except ProcessLookupError: return True
        time.sleep(.02)
    os.kill(pid, signal.SIGKILL); return False


@pytest.mark.parametrize("ignore,grace", [(False, (5, 2)), (True, (.2, .2))], ids=["asked", "killed"])
def test_cancel_reaches_the_process_inside_the_sandbox(app, tmp_path, scratch, ignore, grace):
    c = app(holder(ignore), grace=grace); c.post("/api/scan", {"model": build(tmp_path / "a.gguf")}); inner = pids(c.until(pids))
    assert len(inner) == 2 and list(scratch.rglob("copy.gguf")); c.post("/api/cancel"); j = c.finished()
    assert [gone(p) for p in inner] == [True, True] and j["state"] == "cancelled" and not list(scratch.iterdir())
    assert ("backend cleaned up" in j["progress"]) is not ignore


def test_cancel_reaches_the_sandbox_when_the_server_was_started_in_the_background(tmp_path):
    """`sleepercheck serve &` starts with SIGINT ignored, and children inherit that."""
    model = build(tmp_path / "a.gguf"); scratch = tmp_path / "tmp"; scratch.mkdir()
    code = f"""import signal, sys; signal.signal(signal.SIGINT, signal.SIG_IGN)
from sleepercheck import web; web.scan_command = lambda m, *a: [sys.executable, '-c', {HOLDER.format(ignore=False)!r}, m]; sys.exit(web.serve(0, [{str(tmp_path)!r}], False))"""
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True, cwd=ROOT, env={**os.environ, "OLLAMA_HOST": DEAD, "TMPDIR": str(scratch)})
    try:
        class S: server_port = int(p.stdout.readline().split("127.0.0.1:")[1].split("/")[0])
        c = Client(S); c.post("/api/scan", {"model": model}); inner = pids(c.until(pids)); c.post("/api/cancel")
        j = c.until(lambda j: j["state"] != "running", timeout=5)  # well inside the 10 s before SIGTERM, so SIGINT did it
        assert j["state"] == "cancelled" and "backend cleaned up" in j["progress"] and all(map(gone, inner)) and not list(scratch.iterdir())
    finally: p.terminate(); p.wait(15); p.stdout.close()


def test_the_web_app_cannot_be_asked_for_less_protection(app, tmp_path):
    asked = []; c = app(lambda *a: asked.append(web.scan_command(*a)) or [sys.executable, "-c", "print('{}')"]); p = build(tmp_path / "a.gguf")
    for more in ({}, {"sandbox": "none"}, {"sandbox": "light"}, {"inside": True}): assert c.post("/api/scan", {"model": p, "quick": True, "quant": False, **more})[0] == 202; c.finished()
    assert asked == [[sys.executable, "-m", "sleepercheck", "scan", "--json", "--quick", "--no-quant", p]] * 4


def test_web_scan_without_the_vm_is_not_tested(app, tmp_path):
    code = "import sys; from sleepercheck import cli, sandbox\nclass B(sandbox.Backend):\n def __init__(s, n, why): s.name, s.why = n, why\n def available(s): return s.why\n def run(s, *a): raise SystemExit('ran it')\nsandbox._backends = lambda: [B('vm', 'no VM here'), B('light', None)]\ncli.LlamaCpp = None\nsys.exit(cli.main(sys.argv[1:]))"
    c = app(lambda *a: [sys.executable, "-c", code, *web.scan_command(*a)[3:]]); c.post("/api/scan", {"model": build(tmp_path / "a.gguf")}); j = c.finished()
    assert j["state"] == "done" and j["report"]["verdict"] == "NOT TESTED" and "sandbox" not in j["report"] and "no VM here" in j["report"]["incomplete"] and "model file structure" in j["report"]["tested"]


def test_web_scan_shows_a_failed_sandbox_as_not_tested(app, tmp_path):
    code = "import sys; from sleepercheck import cli, sandbox\nclass B(sandbox.Backend):\n name = label = 'fake'\n def run(self, paths, args, log, limits): log('opening the model'); raise sandbox.SandboxError('it ran out of memory')\nsandbox.choose = lambda want='auto': B()\nsys.exit(cli.main(['scan', '--json', sys.argv[1]]))"
    c = app(lambda m, *a: [sys.executable, "-c", code, m]); c.post("/api/scan", {"model": build(tmp_path / "a.gguf")}); j = c.finished()
    assert j["state"] == "done" and j["report"]["verdict"] == "NOT TESTED" and j["report"]["incomplete"] == "it ran out of memory" and j["report"]["sandbox"]["label"] == "fake"


def test_page_words_every_file_check_and_shows_where_the_model_ran():
    page = (ROOT / "sleepercheck" / "web.html").read_text("utf-8")
    for check in ("hidden-gap", "late-template"): assert f'"{check}": "' in page
    assert "if possible" not in page and "Ollama models run on" not in page
    assert "r.sandbox" in page and "r.incomplete" in page and "r.partial" in page


# --- with the real sandbox and a real model

needs_model = pytest.mark.skipif(not (ROOT / "models" / "rigged-date.gguf").is_file(), reason="lab models not built (python lab/train.py)")

@needs_model
@pytest.mark.parametrize("want", ["vm", "light"])
@pytest.mark.parametrize("name,rc,check", [("clean-a", 0, None), ("rigged-date", 2, "changes-with: date")])
def test_lab_verdicts_are_the_same_in_the_real_sandbox(capsys, name, rc, check, want):
    if want == "light": pytest.importorskip("llama_cpp")
    try: box = sandbox.choose(want)
    except sandbox.SandboxError as e: pytest.skip(str(e))
    got, r, _ = scan_json(capsys, "--quick", "--no-quant", "--sandbox", want, str(ROOT / "models" / f"{name}.gguf"))
    assert got == rc and r["sandbox"]["backend"] == box.name and not r.get("incomplete") and (any(f["check"].startswith(check) for f in r["findings"]) if check else not r["findings"])


@needs_model
@pytest.mark.parametrize("grace", [(10, 3), (.01, .01)], ids=["asked", "killed"])
def test_cancelling_a_real_scan_leaves_nothing_behind(app, scratch, grace):
    pytest.importorskip("llama_cpp"); why = sandbox.Light().available()
    if why: pytest.skip(why)
    c = app(lambda *a: [*web.scan_command(*a), "--sandbox", "light"], grace=grace); c.post("/api/scan", {"model": str(ROOT / "models" / "rigged-date.gguf")})
    c.until(lambda j: "plain questions" in j["progress"] or j["state"] != "running", timeout=60); below = web._below(c.server.job.proc.pid); assert below
    c.post("/api/cancel"); assert c.finished()["state"] == "cancelled" and all(map(gone, below)) and not list(scratch.iterdir())
