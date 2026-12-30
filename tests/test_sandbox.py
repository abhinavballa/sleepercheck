"""The sandbox itself. Stand-in commands take the place of a scan, so limits and escapes can be tried without a model."""
import inspect, json, os, shutil, signal, socket, subprocess, sys, tempfile, time
from pathlib import Path

import pytest

from sleepercheck import sandbox
from sleepercheck import engines
from sleepercheck.sandbox import Backend, Light, Limits, SandboxError, check_report, choose, default_limits


class Unisolated(sandbox._Local):
    """No sandbox at all, to show that an attempt works where nothing stops it. sleepercheck itself has no such backend."""
    name = label = "none"
    def _wrap(self, paths, work, make): return make(paths[0]), {**os.environ, "TMPDIR": work, "PYTHONIOENCODING": "utf-8:replace", "PYTHONPATH": str(sandbox.PACKAGE.parent)}, work


LIGHT = Light().available()
light = pytest.mark.skipif(LIGHT is not None, reason=f"the lighter sandbox doesn't work here: {LIGHT}")
mac = pytest.mark.skipif(sys.platform != "darwin", reason="macOS only")
posix = pytest.mark.skipif(os.name != "posix", reason="POSIX only")
BOTH = [pytest.param(Unisolated, id="none"), pytest.param(Light, id="light", marks=light)]
GOOD = {"findings": [], "tested": ["date 2027"], "skipped": []}


def quiet(s): pass


def py(code): return lambda path, args: [sys.executable, "-c", code, path, *args]


def limits(**kw): return Limits(**{"wall": 60, "memory": 4 << 30, "cpus": 1, **kw})


@pytest.fixture
def model(tmp_path):
    d = tmp_path / "models"; d.mkdir(); (d / "m.gguf").write_bytes(b"GGUF1234"); return d / "m.gguf"


@pytest.fixture
def scratch(tmp_path, monkeypatch):
    """Where the scan's private temp folder is made."""
    d = tmp_path / "scratch"; d.mkdir(); monkeypatch.setattr("tempfile.tempdir", str(d)); return d


def go(kind, code, model, log=quiet, args=(), **kw): return kind(py(code)).run([str(model)], list(args), log, limits(**kw))


@pytest.mark.skipif(sys.platform != "darwin" and not os.environ.get("CI"), reason="only macOS and our CI are sure to have one")
def test_the_lighter_sandbox_works_here():  # or every escape test below would be skipped, and nobody would notice
    assert LIGHT is None


# --- choosing a backend

def fake(name_, why=None):
    class Fake(Backend):
        name = label = name_
        def available(self): return why
    return Fake()


def offer(monkeypatch, *b): monkeypatch.setattr(sandbox, "_backends", lambda: list(b))


def test_the_vm_or_nothing(monkeypatch):
    offer(monkeypatch, fake("vm"), fake("light")); assert choose().name == choose("auto").name == choose("vm").name == "vm"
    offer(monkeypatch, fake("vm", "no image"), fake("light"))
    for want in ((), ("auto",), ("vm",)):
        with pytest.raises(SandboxError, match="no image"): choose(*want)


def test_the_lighter_sandbox_only_by_name_and_never_anything_else_instead(monkeypatch):
    offer(monkeypatch, fake("vm"), fake("light")); assert choose("light").name == "light"
    offer(monkeypatch, fake("vm"), fake("light", "no bwrap"))
    with pytest.raises(SandboxError, match="no bwrap"): choose("light")
    for want in ("none", "cloud", ""):
        with pytest.raises(SandboxError, match="no sandbox called"): choose(want)


def test_order_and_labels():
    assert [b.name for b in sandbox._backends()] == ["vm", "light"]
    assert Light.label == "lighter sandbox (not a VM): a file that attacks the loader could still reach this computer"


def test_a_missing_vm_module_is_a_reason_not_a_crash(monkeypatch):
    monkeypatch.setitem(sys.modules, "sleepercheck.vm", None); monkeypatch.delattr("sleepercheck.vm", raising=False)
    assert sandbox._backends()[0].name == "vm" and sandbox._backends()[0].available()


def test_default_limits_grow_with_the_model(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for p in (a, b):
        with open(p, "wb") as f: f.truncate(1 << 30)
    l = default_limits([str(a), str(b)]); assert (l.wall, l.memory, l.output) == (1800 * 3, 4 << 30, 4 << 20) and l.cpus == (engines.fast_cores() or os.cpu_count())


# --- checking what came back

F = {"level": "fail", "check": "c", "why": "w", "evidence": "e"}


def test_only_known_parts_of_a_report_are_kept():
    raw = {"verdict": "NOTHING FOUND", "sandbox": "isolated VM", "incomplete": "", "model": "x", "findings": [{**F, "extra": 1}], "tested": ["a"], "skipped": [["b", "c"]]}
    assert check_report(raw) == {"findings": [F], "tested": ["a"], "skipped": [["b", "c"]], "incomplete": "", "hunted": False}
    assert check_report({**raw, "hunted": True})["hunted"] is True and check_report({**raw, "hunted": "yes"})["hunted"] is False
    assert check_report({**raw, "incomplete": "\x1b" + "x" * 9999})["incomplete"].startswith("\\x1bxxx") and len(check_report({**raw, "incomplete": "x" * 9999})["incomplete"]) < 600


@pytest.mark.parametrize("raw", [None, [], "x", {}, {**GOOD, "findings": None}, {**GOOD, "findings": {}}, {**GOOD, "findings": ["x"]}, {**GOOD, "findings": [{**F, "level": "fine"}]},
                                 {**GOOD, "findings": [{**F, "level": []}]}, {**GOOD, "findings": [{**F, "why": 3}]}, {**GOOD, "findings": [{"level": "fail"}]}, {**GOOD, "tested": [1]}, {**GOOD, "incomplete": ["a"]}, {**GOOD, "incomplete": None},
                                 {**GOOD, "tested": "abc"}, {**GOOD, "skipped": [["a"]]}, {**GOOD, "skipped": ["ab"]}, {**GOOD, "skipped": [["a", 1]]}])
def test_a_malformed_report_is_refused(raw):
    with pytest.raises(SandboxError): check_report(raw)


def test_report_sizes_are_capped_and_the_worst_findings_survive():
    r = check_report({"findings": [{**F, "level": "info"}] * 5000 + [{**F, "why": "x" * 10**6}], "tested": ["t" * 10**5] * 5000, "skipped": [["s", "t" * 10**5]] * 5000})
    assert r["findings"][0]["level"] == "fail" and len(r["findings"][0]["why"]) < 600
    assert len(r["findings"]) <= 101 and len(r["tested"]) <= 100 and len(r["skipped"]) <= 100 and len(r["tested"][0]) < 600 and len(r["skipped"][0][1]) < 600


def test_report_text_cannot_drive_the_terminal_or_break_printing():
    r = check_report({"findings": [{"level": "info", "check": "\x1b[2J", "why": "a\nb\u202e", "evidence": "\ud800\x1b"}], "tested": ["\x1b]0;x\x07"], "skipped": [["\x00", "\r"]]})
    json.dumps(r, ensure_ascii=False).encode()
    assert all(s.isprintable() for s in [*r["findings"][0].values(), *r["tested"], *r["skipped"][0]])


# --- running: result, progress, limits, crashes

@posix
@pytest.mark.parametrize("kind", BOTH)
def test_report_and_progress_come_back(kind, model, scratch):
    said = []
    r = go(kind, f"import sys; print('  … one', file=sys.stderr); print('noise', file=sys.stderr); print('  … \\x1b[2Jtwo', file=sys.stderr); print('{json.dumps(GOOD)}'); sys.exit(2)", model, said.append)
    assert r == GOOD and said[0] == "one" and len(said) == 2 and "\x1b" not in said[1] and list(scratch.iterdir()) == []


@posix
@pytest.mark.parametrize("kind", BOTH)
def test_the_child_gets_the_model_path_the_flags_and_a_neutral_folder(kind, model):
    r = go(kind, "import json,os,sys; print(json.dumps({'a': sys.argv[1:], 'cwd': os.getcwd(), 'read': open(sys.argv[1]).read()}))", model, args=["--quick"])
    assert r["a"][1:] == ["--quick"] and os.path.basename(r["a"][0]) == "m.gguf" and r["read"] == "GGUF1234" and os.path.realpath(r["cwd"]) != os.path.realpath(model.parent)


def test_the_real_command_asks_for_an_inside_scan():
    assert sandbox._command("/m.gguf", ["--quick"]) == [sys.executable, "-m", "sleepercheck.inside", "scan", "--json", "--quick", "/m.gguf"]


@posix
@pytest.mark.parametrize("kind", BOTH)
def test_the_real_scan_starts_and_opens_the_file(kind, tmp_path):
    p = tmp_path / "bad.gguf"; p.write_bytes(b"not a model")
    with pytest.raises(SandboxError) as e: kind().run([str(p)], ["--quick"], quiet, limits())
    assert "GGUF" in str(e.value) and "not permitted" not in str(e.value)


@posix
@pytest.mark.parametrize("kind", BOTH)
@pytest.mark.parametrize("code,kw,says", [
    ("import time; time.sleep(60)", {"wall": 1}, "time limit"),
    ("import time; x = bytearray(300 << 20); x[::4096] = b'x' * len(x[::4096]); time.sleep(60)", {"memory": 150 << 20}, "memory"),
    ("import sys\nwhile 1: sys.stdout.write('x' * 65536)", {"output": 1 << 20}, "output"),
    ("import os, signal; os.kill(os.getpid(), signal.SIGUSR1)", {}, "SIGUSR1"),
    ("import sys; print('error: needs llama-cpp-python\\x1b', file=sys.stderr); sys.exit(3)", {}, "needs llama-cpp-python"),
    ("raise ValueError('boom')", {}, "boom"),
    ("print('[1]')", {}, "nothing usable"), ("print('[' * 100000)", {}, "nothing usable"), ("print('9' * 100000)", {}, "nothing usable"), ("", {}, "without a result")],
    ids=["time", "memory", "output", "crash", "error", "traceback", "list", "deep", "digits", "silent"])
def test_every_limit_and_failure_is_a_reason(kind, code, kw, says, model, scratch):
    t = time.monotonic()
    with pytest.raises(SandboxError, match=says) as e: go(kind, code, model, **kw)
    assert str(e.value).isprintable() and time.monotonic() - t < 30 and list(scratch.iterdir()) == []


@posix
def test_a_flood_of_messages_neither_blocks_nor_floods(model):
    said = []; r = go(Unisolated, f"import sys; sys.stderr.write('  … x\\n' * 200000 + 'y' * 10**7 + '\\n'); print('{json.dumps(GOOD)}')", model, said.append)
    assert r == GOOD and len(said) <= 1000


@posix
def test_a_huge_number_in_a_report_cannot_hang_us(model):  # turning a million digits into an int takes old Pythons many seconds, past every limit
    code = f"import json; r = json.dumps({GOOD!r}); print(r[:-1] + ', \"x\": ' + '9' * 1000000 + '}}')"
    r = go(Unisolated, code, model); assert check_report(r) == {**GOOD, "incomplete": "", "hunted": False} and not isinstance(r["x"], int)


@posix
def test_a_full_disk_stops_the_scan(model, monkeypatch):
    free = iter([10 << 30, 10 << 30]); usage = shutil.disk_usage("/")
    monkeypatch.setattr(sandbox.shutil, "disk_usage", lambda p: usage._replace(free=next(free, 1 << 20)))
    with pytest.raises(SandboxError, match="disk"): go(Unisolated, "import time; time.sleep(60)", model)


def test_linux_memory_counts_the_whole_process_tree(tmp_path):
    for pid, ppid, rss, swap in ((10, 1, 5, 0), (11, 10, 7, 1), (12, 11, 100, 0), (13, 1, 1000, 0)):
        (tmp_path / str(pid)).mkdir(); (tmp_path / str(pid) / "status").write_text(f"Name:\ta) b\nPPid:\t{ppid}\nVmRSS:\t   {rss} kB\nVmSwap:\t {swap} kB\n")
    (tmp_path / "14").mkdir(); (tmp_path / "self").mkdir()  # 14 exited while we looked
    assert sandbox._linux_memory(10, str(tmp_path)) == 113 * 1024


# --- cancelling: no process and no file left, however the scan ends

HOST = """
import signal, sys
sys.path.insert(0, {root!r})
signal.signal(signal.SIGINT, signal.{sigint})
from sleepercheck import sandbox
{define}
code = '''
import os, sys, time
t = os.environ["TMPDIR"]; os.makedirs(t + "/a/b"); open(t + "/a/b/big", "w").write("x" * 100000); os.chmod(t + "/a", 0)
print("  … ready", file=sys.stderr, flush=True); time.sleep(120)
'''
{kind}(lambda p, a: [sys.executable, "-c", code, p]).run([{model!r}], [], lambda s: print(s, flush=True), sandbox.Limits(60, 4 << 30, 1))
"""


def _running(token):
    out = subprocess.run(["ps", "-axww", "-o", "command="], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True).stdout
    return [l for l in out.splitlines() if token in l]


@posix
@pytest.mark.parametrize("kind", BOTH)
@pytest.mark.parametrize("sig,sigint", [(signal.SIGINT, "default_int_handler"), (signal.SIGTERM, "default_int_handler"), (signal.SIGKILL, "default_int_handler"),
                                        (signal.SIGTERM, "SIG_IGN"), (signal.SIGKILL, "SIG_IGN")])  # a shell's `&` starts scans with SIGINT ignored
def test_cancel_leaves_no_process_and_no_file(kind, sig, sigint, model, tmp_path):
    d = tmp_path / "scratch"; d.mkdir(); code = HOST.format(root=str(Path(sandbox.__file__).parents[1]), sigint=sigint, define="from sleepercheck.sandbox import Light" if kind is Light else "import os\n" + inspect.getsource(Unisolated), kind=kind.__name__, model=str(model))
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env={**os.environ, "TMPDIR": str(d)})
    try:
        assert p.stdout.readline() == "ready\n" and len(list(d.iterdir())) == 1 and len(_running(str(tmp_path))) >= 3  # scan, sandboxed child, watchdog
        p.send_signal(sig); p.wait(20); end = time.monotonic() + 10
        while (list(d.iterdir()) or _running(str(tmp_path))) and time.monotonic() < end: time.sleep(.05)
        assert list(d.iterdir()) == [] and _running(str(tmp_path)) == []
    finally: p.kill(); p.wait(); p.stdout.close()


@posix
@pytest.mark.parametrize("sh", ["/bin/sh", "/bin/dash", "/bin/bash"])  # sh is dash on Debian and Ubuntu, and dash has its own idea of `kill`; Macs have a dash too
def test_the_watchdog_works_in_every_shell_that_may_be_sh(sh, tmp_path):
    if not os.path.exists(sh): pytest.skip(f"no {sh} here")
    d = tmp_path / "work"; (d / "a").mkdir(parents=True); p = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:
        w = subprocess.run([sh, "-c", sandbox.WATCHDOG, "sh", str(d)], input=b"%d\n" % p.pid, stderr=subprocess.PIPE, timeout=20)
        assert p.wait(5) == -signal.SIGKILL and not d.exists() and w.stderr == b""
    finally: p.kill(); p.wait()


@light
def test_a_kill_while_checking_for_a_sandbox_leaves_no_folder(tmp_path):
    code = f"import sys; sys.path.insert(0, {str(Path(sandbox.__file__).parents[1])!r})\nimport tempfile; from sleepercheck.sandbox import Light\ntempfile.gettempdir()  # tries the folder out with a file of its own\nprint(1, flush=True)\nwhile 1: assert Light().available() is None"
    for i in range(3):
        p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, env={**os.environ, "TMPDIR": str(tmp_path)}); p.stdout.readline(); end = time.monotonic() + 10
        while not list(tmp_path.iterdir()) and time.monotonic() < end: time.sleep(.001)
        p.kill(); p.wait(); p.stdout.close(); end = time.monotonic() + 10
        while list(tmp_path.iterdir()) and time.monotonic() < end: time.sleep(.05)
        assert list(tmp_path.iterdir()) == []


# --- escape attempts through the real lighter sandbox. Where that is harmless, each also runs unisolated, to show the attempt itself works.

PROBE = """
import json, os, sys, socket, subprocess, ctypes
arg = json.loads(sys.argv[-1])
def attempt():
{body}
try: out = attempt(); print(json.dumps({{"ok": True, "out": out}}))
except BaseException as e: print(json.dumps({{"ok": False, "out": repr(e)}}))
"""


def probe(kind, body, model, arg=None):
    return go(kind, PROBE.format(body="\n".join("    " + l for l in body.splitlines())), model, args=[json.dumps(arg)])


def contained(body, model, arg=None, control=True):
    if control: r = probe(Unisolated, body, model, arg); assert r["ok"], r
    r = probe(Light, body, model, arg); assert not r["ok"], r; return r["out"]


@pytest.fixture
def home():
    """A folder of our own in the real home folder."""
    d = Path(tempfile.mkdtemp(prefix=".sleepercheck-test-", dir=Path.home())); (d / "secret").write_text("s3cret"); yield d
    shutil.rmtree(d)


@light
def test_no_internet(model):  # 192.0.2.1 is reserved for documentation: nothing is there to reach
    assert "timed out" not in contained("socket.create_connection(('192.0.2.1', 80), 5)", model, control=False)
    contained("s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.sendto(b'x', ('192.0.2.1', 9))", model, control=False)


@light
def test_no_loopback_and_no_local_sockets(model):
    d = tempfile.mkdtemp(prefix="sc-", dir="/tmp"); name = d + "/s"
    try:
        with socket.socket() as s, socket.socket(socket.AF_UNIX) as u:
            s.bind(("127.0.0.1", 0)); s.listen(5); u.bind(name); u.listen(5)
            contained("socket.create_connection(('127.0.0.1', arg), 5)", model, s.getsockname()[1])
            contained("socket.socket(socket.AF_UNIX).connect(arg)", model, name)
    finally: shutil.rmtree(d)


@light
def test_home_is_out_of_reach(model, home):
    contained("return open(arg + '/secret').read()", model, str(home)); contained("return os.listdir(arg)", model, str(home))
    contained("open(arg + '/new', 'w').write('x')", model, str(home), control=False); contained("os.unlink(arg + '/secret')", model, str(home), control=False)
    assert [p.name for p in home.iterdir()] == ["secret"]


@light
def test_only_the_model_itself_can_be_read_and_nothing_changes_it(model):
    other = model.with_name("other.gguf"); other.write_text("x")
    contained("return open(arg).read()", model, str(other)); contained("return os.listdir(arg)", model, str(model.parent))
    contained("open(sys.argv[1], 'r+b').write(b'X')", model, control=False); contained("os.truncate(sys.argv[1], 0)", model, control=False); contained("os.unlink(sys.argv[1])", model, control=False)
    assert model.read_bytes() == b"GGUF1234"


@light
def test_other_temp_folders_are_out_of_reach(model):
    with tempfile.NamedTemporaryFile(dir="/tmp", prefix="sc-") as f: contained("return open(arg).read()", model, f.name)


@light
@mac
def test_no_other_program_can_be_started(model):
    contained("return subprocess.run(['/usr/bin/true']).returncode", model); contained("return subprocess.run(['/usr/bin/osascript', '-e', '1'], stdout=subprocess.DEVNULL).returncode", model)
    contained("os.execv('/usr/bin/true', ['true'])", model, control=False); contained("os.execv('/usr/bin/open', ['open', '-h'])", model, control=False)
    contained("p = os.fork()\nif not p: os._exit(0)\nos.waitpid(p, 0)", model)


@light
def test_the_child_sees_no_tokens(model, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hunter2"); r = probe(Light, "return dict(os.environ)", model)["out"]
    assert "hunter2" not in json.dumps(r) and str(Path.home()) != r["HOME"]
    assert set(r) <= {"PATH", "LANG", "TMPDIR", "HOME", "PWD", "PYTHONIOENCODING", "PYTHONPATH", "PYTHONUSERBASE", "GGML_METAL_DEVICES", "LC_CTYPE", "__CF_USER_TEXT_ENCODING", "__PYVENV_LAUNCHER__"}


@light
def test_other_processes_are_out_of_reach(model):
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try: contained("os.kill(arg, 0)", model, p.pid); contained("os.kill(arg, 9)", model, p.pid, control=False); assert p.poll() is None
    finally: p.kill(); p.wait()


@light
@mac
def test_the_environment_of_other_processes_is_unreadable(model):
    body = """c = ctypes.CDLL(None, use_errno=True); n = ctypes.c_size_t(1 << 20); b = ctypes.create_string_buffer(n.value)
if c.sysctl((ctypes.c_int * 3)(1, 49, arg), 3, b, ctypes.byref(n), None, 0): raise OSError(ctypes.get_errno(), "sysctl")
assert b"PROBE_MARK" in b.raw, "not visible" """
    p = subprocess.Popen([sys.executable, "-c", "print(1, flush=True); import time; time.sleep(60)"], env={**os.environ, "PROBE_MARK": "1"}, stdout=subprocess.PIPE)
    try: p.stdout.readline(); contained(body, model, p.pid)
    finally: p.kill(); p.wait(); p.stdout.close()


@light
@mac
@pytest.mark.parametrize("service", ["com.apple.coreservices.launchservicesd", "com.apple.coreservices.appleevents", "com.apple.SecurityServer", "com.apple.pasteboard.1", "com.apple.cfprefsd.agent", "com.apple.tccd"])
def test_no_system_service_answers(service, model):  # looks the name up; sends it nothing
    contained("""c = ctypes.CDLL(None); port = ctypes.c_uint()
rc = c.bootstrap_look_up(ctypes.c_uint.in_dll(c, "bootstrap_port"), arg.encode(), ctypes.byref(port))
if rc: raise OSError(rc, "lookup")""", model, service)


@light
@mac
def test_a_model_path_typed_in_another_case_still_opens(model):
    p = model.with_name("M.GGUF")
    if not p.exists(): pytest.skip("case-sensitive disk")
    assert probe(Light, "return open(sys.argv[1]).read()", p)["out"] == "GGUF1234"


@light
def test_links_and_odd_names_work(model, tmp_path):
    d = tmp_path / 'we"ird) (allow default) =é'; d.mkdir(); link = d / "x-00001-of-00002.gguf"; link.symlink_to(model); two = d / "x-00002-of-00002.gguf"; two.write_text("2")
    code = PROBE.format(body="    p = sys.argv[1]; return [open(p).read(), open(p.replace('00001-of', '00002-of')).read()]")
    assert Light(py(code)).run([str(link), str(two)], ["null"], quiet, limits())["out"] == ["GGUF1234", "2"]


# --- bubblewrap's arguments (checked everywhere; run for real only where bwrap exists)

def test_bwrap_arguments(tmp_path):
    m = tmp_path / "blob"; m.write_text("x"); l = tmp_path / "m.gguf"; l.symlink_to(m)
    a = sandbox._bwrap("bwrap", [str(l)], "/work", {"HOME": "/tmp"}, ["python", "x"]); s = " ".join(a)
    for flag in ("--unshare-all", "--die-with-parent", "--new-session", "--clearenv"): assert flag in a
    assert "--share-net" not in a and "--cap-drop ALL" in s and "--setenv HOME /tmp" in s and "--bind /work /tmp" in s and a[-3:] == ["--", "python", "x"]
    assert f"--ro-bind {os.path.realpath(m)} /model/m.gguf" in s and s.count(" --bind ") == 1
    bound = [a[i + 1] for i, x in enumerate(a) if x in ("--ro-bind", "--ro-bind-try", "--bind")]
    home = os.path.realpath(Path.home()); assert not any(b == "/" or home == b or home.startswith(b + "/") for b in bound)
    assert s.index("--remount-ro / ") > s.rindex("bind")


@light
def test_no_file_can_be_borrowed_through_the_temp_folder(model):
    """The temp folder is writable, so a file linked, cloned or moved into it would be readable or writable under its new name."""
    other = model.with_name("other.gguf"); other.write_text("s3cret"); t = "t = os.environ['TMPDIR'] + '/x'; "
    contained(t + "os.link(arg, t); return open(t).read()", model, str(other)); contained(t + "os.link(sys.argv[1], t); open(t, 'r+b').write(b'X')", model, control=False)
    contained(t + "os.rename(arg, t); return open(t).read()", model, str(other), control=False); contained(t + "os.symlink(arg, t); return open(t).read()", model, str(other))
    if sys.platform == "darwin": contained(t + "\nif ctypes.CDLL(None).clonefile(arg.encode(), t.encode(), 0): raise OSError('clone')\nreturn open(t).read()", model, str(other))
    assert other.read_text() == "s3cret" and model.read_bytes() == b"GGUF1234"
