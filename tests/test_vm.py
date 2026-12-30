"""The macOS VM backend, tested without a guest image: a stand-in helper plays the VM, the real helper only validates its set-up."""
import importlib.util, io, json, os, platform, shutil, stat, struct, subprocess, sys, time
from pathlib import Path
import pytest
from sleepercheck import cli, vm
from sleepercheck.sandbox import Limits, SandboxError
from test_file_checks import build

GB = 1 << 30
mac = pytest.mark.skipif(sys.platform != "darwin", reason="needs macOS")
apple = pytest.mark.skipif(not (sys.platform == "darwin" and platform.machine() == "arm64" and shutil.which("swiftc") and shutil.which("codesign")), reason="needs Apple Silicon and swiftc")

# Plays the helper and the guest in one. The first scan argument says how to behave.
STAND_IN = """#!%s
import json, os, struct, sys, time
a = sys.argv[1:]; disks = dict(a[i + 1].split("=", 1) for i, x in enumerate(a) if x in ("--ro", "--rw"))
raw = open(disks["job"], "rb").read(); n = struct.unpack("<Q", raw[:8])[0]; job = json.loads(raw[8:8 + n]); mode = job["args"][0]
def result(b, n=None):
    with open(disks["result"], "r+b") as f: f.write(struct.pack("<Q", len(b) if n is None else n) + b)
def say(s): sys.stdout.buffer.write(s); sys.stdout.buffer.flush()
if mode == "ok":
    say(b"[    0.1] kernel noise\\r\\n@reading \\x1b[31mred\\r\\n")
    sizes = {k: os.path.getsize(v) for k, v in disks.items()}
    result(json.dumps({"report": {"argv": a, "job": job, "sizes": sizes, "env": dict(os.environ)}}).encode())
elif mode == "error": result(json.dumps({"error": "no \\x1b[31mluck"}).encode())
elif mode == "huge": result(b"{}", 1 << 60)
elif mode == "text": result(b"not json")
elif mode == "list": result(b"[]")
elif mode == "deep": result(b"[" * 200000)
elif mode == "silent": say(b"last words\\r\\n")
elif mode == "crash": sys.stderr.write("could not start: no such luck\\n"); sys.exit(1)
elif mode == "panic": say(b"[    1.0] Kernel panic - not syncing: x\\r\\n"); time.sleep(60)
elif mode == "late panic": say(b"@known phrase 1 of 13\\r\\n[  645.3] Kernel panic - not syncing: corrupted stack end\\r\\n"); time.sleep(60)
elif mode == "shell": say(b"\\r\\n(initramfs) "); time.sleep(60)
elif mode == "flood":
    for _ in range(300): say(b"@" + b"x" * 100000)
    for _ in range(5000): say(b"@spam\\n")
    result(json.dumps({"report": {}}).encode())
elif mode == "quote": say(b"@Kernel panic (initramfs) \\n"); time.sleep(.3); result(json.dumps({"report": {}}).encode())
elif mode == "hang": say(b"@started\\n"); time.sleep(60)
"""


@pytest.fixture
def box(tmp_path, monkeypatch):
    """An AppleVM with a stand-in helper and a tiny sealed image, on any computer."""
    monkeypatch.setattr(vm, "_platform", lambda: None); monkeypatch.setattr(vm, "host_memory", lambda: 32 * GB)
    if sys.platform != "darwin": monkeypatch.setattr(vm, "COPY", ["/bin/cp"])
    work = tmp_path / "work"; work.mkdir(); monkeypatch.setattr(vm.tempfile, "tempdir", str(work))
    b = vm.AppleVM(tmp_path / "cache"); b.image.mkdir(parents=True)
    b.helper.write_text(STAND_IN % sys.executable); b.helper.chmod(0o755)
    for n in vm.IMAGE: (b.image / n).write_bytes(n.encode() * 100)
    vm.seal(b.image); b.work = work; b.model = tmp_path / "m.gguf"; b.model.write_bytes(b"GGUF" + b"x" * 1000)
    return b


def go(box, mode, *more, log=lambda s: None, limits=Limits(20, GB, 2), paths=None): return box.run(paths or [str(box.model)], [mode, *more], log, limits)
def why(box, mode, **k):
    with pytest.raises(SandboxError) as e: go(box, mode, **k)
    assert not os.listdir(box.work); return str(e.value)


# --- job and result disks

def test_disk_encoding_round_trips_and_fills_whole_sectors():
    b = vm.encode({"name": "é"}); assert len(b) % 512 == 0 and vm.decode(io.BytesIO(b), 1000) == {"name": "é"}

@pytest.mark.parametrize("raw", [b"", b"\1", struct.pack("<Q", 0), struct.pack("<Q", 50) + b"{}", struct.pack("<Q", 101) + b" " * 101, struct.pack("<Q", 2**64 - 1) + b"{}",
                                 struct.pack("<Q", 2) + b"\xff\xff", struct.pack("<Q", 100) + b"[" * 100, struct.pack("<Q", 2) + b"[]"])
def test_hostile_disk_contents_are_a_value_error(raw):
    with pytest.raises(ValueError): vm.decode(io.BytesIO(raw), 100)

def test_deeply_nested_json_is_a_value_error():
    with pytest.raises(ValueError): vm.decode(io.BytesIO(struct.pack("<Q", 10**6) + b"[" * 10**6), 10**6)

def test_a_number_with_a_million_digits_costs_nothing():
    b = b'{"a": ' + b"9" * 10**6 + b"}"; t = time.monotonic(); vm.decode(io.BytesIO(struct.pack("<Q", len(b)) + b), 10**7); assert time.monotonic() - t < 1

def test_a_claimed_length_over_the_cap_is_never_read():
    class F(io.BytesIO):
        def read(self, n=-1): assert 0 <= n <= 8; return super().read(n)
    with pytest.raises(ValueError): vm.decode(F(struct.pack("<Q", 1 << 40) + b"x"), 100)


# --- the model clone

@mac
@pytest.mark.parametrize("size,padded", [(1, 512), (512, 512), (1004, 1024)])
def test_clone_is_padded_and_the_original_stays_identical(tmp_path, size, padded):
    src, dst = tmp_path / "-m.gguf", tmp_path / "c.img"; src.write_bytes(b"z" * size); src.chmod(0o444); before = os.stat(src)
    vm.pad_clone(str(src), str(dst)); after = os.stat(src)
    assert dst.read_bytes() == b"z" * size + b"\0" * (padded - size) and src.read_bytes() == b"z" * size
    assert (before.st_mtime_ns, before.st_mode, before.st_size) == (after.st_mtime_ns, after.st_mode, after.st_size)

@mac
def test_clone_follows_a_link_to_the_model(tmp_path):
    (tmp_path / "real").write_bytes(b"z" * 5); os.symlink("real", tmp_path / "l.gguf"); vm.pad_clone(str(tmp_path / "l.gguf"), str(tmp_path / "c"))
    assert not os.path.islink(tmp_path / "c") and (tmp_path / "real").read_bytes() == b"z" * 5

@mac
def test_a_clone_that_fails_is_a_plain_reason(tmp_path):
    with pytest.raises(SandboxError, match="copy"): vm.pad_clone(str(tmp_path / "gone"), str(tmp_path / "c"))


# --- available()

def test_ready_when_everything_is_in_place(box): assert box.available() is None

def test_needs_macos_on_apple_silicon(monkeypatch):
    monkeypatch.setattr(vm.sys, "platform", "linux"); assert "Apple Silicon" in vm.AppleVM().available()
    monkeypatch.setattr(vm.sys, "platform", "darwin"); monkeypatch.setattr(vm.platform, "machine", lambda: "x86_64"); assert "Apple Silicon" in vm.AppleVM().available()
    monkeypatch.setattr(vm.platform, "machine", lambda: "arm64"); monkeypatch.setattr(vm.platform, "mac_ver", lambda: ("12.7", ("", "", ""), "")); assert "macOS 13" in vm.AppleVM().available()

def test_helper_not_built(box): box.helper.unlink(); assert "sleepercheck.vm helper" in box.available()

def test_image_missing(box): shutil.rmtree(box.image); assert "sleepercheck.vm image" in box.available()

def test_image_file_missing(box): (box.image / "initrd").unlink(); assert "sleepercheck.vm image" in box.available()

@pytest.mark.parametrize("bad", ["", "[]", "{}", '{"files": 3, "sources": 1}', '{"files": {"root.img": "x"}}', "[" * 100000])
def test_damaged_manifest(box, bad): (box.image / "manifest.json").write_text(bad); assert "sleepercheck.vm image" in box.available()

def test_an_image_with_an_older_command_line_is_not_started(box, tmp_path):  # it may not know our options, or do more than we ask
    old = tmp_path / "old"; shutil.copytree(vm.HERE, old, ignore=shutil.ignore_patterns("__pycache__")); assert vm.sources(old) == vm.sources()
    (old / "cli.py").write_text((old / "cli.py").read_text(encoding="utf-8").replace('"--hunt"', '"--no-hunt"'), encoding="utf-8"); vm.seal(box.image, vm.sources(old)); assert "different version" in why(box, "ok")

def test_image_from_another_version(box, monkeypatch): monkeypatch.setattr(vm, "sources", lambda: "other"); w = box.available(); assert "different version" in w and "after an update" in w.lower() and "built again" in w and w.endswith("python -m sleepercheck.vm image")

@pytest.mark.parametrize("name", ["vmlinuz", "initrd", "root.img"])
def test_hash_mismatch(box, name):
    with open(box.image / name, "r+b") as f: f.write(b"!")
    assert "hash" in box.available()

def test_too_little_memory(box, monkeypatch): monkeypatch.setattr(vm, "host_memory", lambda: 2 * GB); assert "memory" in box.available()


# --- run()

def test_hash_mismatch_refuses_to_boot(box, tmp_path):
    (box.image / "root.img").write_bytes(b"evil"); box.helper.write_text(f"#!/bin/sh\ntouch '{tmp_path}/booted'\n"); assert "hash" in why(box, "ok") and not (tmp_path / "booted").exists()

def test_run_returns_the_report_and_describes_the_job(box):
    said, before = [], box.model.read_bytes(); r = go(box, "ok", "--quick", log=said.append)
    assert r["job"] == {"parts": [{"name": "m.gguf", "size": 1004}], "args": ["ok", "--quick"]}
    assert said == ["reading [31mred"] and box.model.read_bytes() == before and not os.listdir(box.work)
    a = r["argv"]; assert [x.split("=")[0] for i, x in enumerate(a) if a[i - 1] == "--ro"] == ["root", "job", "model0"] and [x.split("=")[0] for i, x in enumerate(a) if a[i - 1] == "--rw"] == ["scratch", "result"]
    assert a[a.index("--memory") + 1] == str(GB) and a[a.index("--cpus") + 1] == "2"
    assert all(n % 512 == 0 for k, n in r["sizes"].items() if k != "root") and r["sizes"]["model0"] == 1024 and r["sizes"]["result"] == vm.RESULT

def test_every_part_gets_its_own_disk_in_order(box):
    ps = [box.model.with_name(f"m-0000{i}-of-00002.gguf") for i in (1, 2)]
    for i, p in enumerate(ps): p.write_bytes(b"p" * (600 * (i + 1)))
    r = go(box, "ok", paths=[str(p) for p in ps]); assert [(p["name"], p["size"]) for p in r["job"]["parts"]] == [(ps[0].name, 600), (ps[1].name, 1200)] and r["sizes"]["model1"] == 1536

def test_secrets_in_the_environment_stay_out_of_the_helper(box, monkeypatch): monkeypatch.setenv("HF_TOKEN", "s"); assert "HF_TOKEN" not in go(box, "ok")["env"]

@pytest.mark.parametrize("mode,says", [("huge", "nothing usable"), ("text", "nothing usable"), ("list", "nothing usable"), ("deep", "nothing usable"), ("silent", "last words"), ("crash", "no such luck"), ("panic", "crashed"), ("shell", "crashed")])
def test_unusable_endings_are_a_plain_reason(box, mode, says): assert says in why(box, mode)

@pytest.mark.parametrize("template,verdict,code", [("hello", "NOT TESTED", 3), ("see http://x.invalid", "WARN", 1)])
def test_a_crash_in_mid_scan_is_never_a_pass_and_nothing_else_is_tried(box, tmp_path, monkeypatch, template, verdict, code):
    runs, real = [], box.run; monkeypatch.setattr(box, "run", lambda paths, args, log, limits: runs.append(1) or real(paths, ["late panic"], log, limits))
    monkeypatch.setattr(cli.sandbox, "_backends", lambda: [box, type("Light", (), {"name": "light", "available": lambda s: None, "run": lambda s, *a: pytest.fail("ran again in the lighter sandbox")})()])
    monkeypatch.setattr(cli, "LlamaCpp", lambda *a: pytest.fail("the model was loaded outside the sandbox"))
    said = []; r = cli.sandboxed_scan(build(tmp_path / "a.gguf", {"tokenizer.chat_template": template}), log=said.append)
    assert (r.verdict, r.exit_code) == (verdict, code) and "the scan machine crashed" in r.incomplete and runs == [1] and "known phrase 1 of 13" in said and not os.listdir(box.work)

@pytest.mark.parametrize("spoil,says", [(lambda b: b.helper.unlink(), ["sleepercheck.vm helper", "sleepercheck.vm image", "Docker"]), (lambda b: (b.image / "manifest.json").unlink(), ["sleepercheck.vm image"])], ids=["no helper", "no image"])
def test_a_vm_that_is_not_set_up_says_how_to_do_it(box, tmp_path, monkeypatch, spoil, says):
    spoil(box); monkeypatch.setattr(vm, "AppleVM", lambda: box); monkeypatch.setattr(cli.sandbox.Light, "run", lambda *a: pytest.fail("used the lighter sandbox"))
    monkeypatch.setattr(cli, "LlamaCpp", lambda *a, **k: pytest.fail("the model was loaded outside the sandbox"))
    r = cli.sandboxed_scan(build(tmp_path / "a.gguf")); assert (r.verdict, r.exit_code, r.sandbox) == ("NOT TESTED", 3, None) and all(s in r.incomplete for s in says) and "model file structure" in r.tested

@pytest.mark.parametrize("mode,ran", [("crash", False), ("silent", False), ("late panic", True)])
def test_the_report_names_the_vm_only_if_the_scan_began_in_it(box, tmp_path, monkeypatch, mode, ran):
    real = box.run; monkeypatch.setattr(box, "run", lambda paths, args, log, limits: real(paths, [mode], log, limits)); monkeypatch.setattr(cli.sandbox, "choose", lambda want: box)
    r = cli.sandboxed_scan(build(tmp_path / "a.gguf")); assert r.verdict == "NOT TESTED" and bool(r.sandbox) == ran and ("isolated VM" in r.to_text()) == ran and ("was not loaded" in r.incomplete) != ran

def test_guest_error_is_passed_on_without_control_codes(box): m = why(box, "error"); assert "luck" in m and "\x1b" not in m

def test_result_over_the_output_limit(box): assert "nothing usable" in why(box, "ok", limits=Limits(20, GB, 2, output=100))

def test_console_flood_is_drained_and_capped(box):
    said = []; assert go(box, "flood", log=said.append) == {} and len(said) <= vm.MAX_LINES and max(map(len, said)) < 600

def test_progress_text_cannot_fake_a_crash(box): assert go(box, "quote") == {}

def test_time_limit_stops_the_vm(box):
    t = time.monotonic(); m = why(box, "hang", limits=Limits(1, GB, 1)); assert "time limit" in m and time.monotonic() - t < 15

def test_more_memory_than_the_computer_has(box): assert "memory" in why(box, "ok", limits=Limits(5, 32 * GB, 1))

def test_too_many_parts(box): assert "parts" in why(box, "ok", paths=[str(box.model)] * (vm.MAX_PARTS + 1))

def test_cancel_leaves_no_process_or_file(box, monkeypatch):
    pids = []
    class P(subprocess.Popen):
        def __init__(self, *a, **k): super().__init__(*a, **k); pids.append(self.pid)
    def log(s): raise KeyboardInterrupt
    monkeypatch.setattr(vm.subprocess, "Popen", P)
    with pytest.raises(KeyboardInterrupt): go(box, "hang", log=log)
    assert pids and not os.listdir(box.work)
    for p in pids:
        with pytest.raises(ProcessLookupError): os.kill(p, 0)

def test_killing_the_scanner_leaves_no_process_or_file(box):
    code = f"""import sys, tempfile
from sleepercheck import sandbox, vm
vm._platform = lambda: None; vm.host_memory = lambda: 32 << 30; tempfile.tempdir = {str(box.work)!r}
if sys.platform != "darwin": vm.COPY = ["/bin/cp"]
vm.AppleVM({str(box.cache)!r}).run([{str(box.model)!r}], ["hang"], lambda s: print(s, flush=True), sandbox.Limits(50, 1 << 30, 1))"""
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, cwd=str(vm.HERE.parent)); alive = lambda: subprocess.run(["pgrep", "-f", str(box.helper)], stdout=subprocess.DEVNULL).returncode == 0
    try: assert p.stdout.readline() == b"started\n" and os.listdir(box.work) and alive()
    finally: p.kill(); p.wait(); p.stdout.close()
    end = time.monotonic() + 10
    while (os.listdir(box.work) or alive()) and time.monotonic() < end: time.sleep(.05)
    assert not os.listdir(box.work) and not alive()

def test_scratch_never_promises_more_than_the_disk_has(box, monkeypatch):
    use = shutil.disk_usage(box.work); monkeypatch.setattr(vm.shutil, "disk_usage", lambda p: use._replace(free=GB + (100 << 20)))
    assert go(box, "ok")["sizes"]["scratch"] <= 100 << 20

def test_almost_no_disk_space_is_a_reason(box, monkeypatch):
    use = shutil.disk_usage(box.work); monkeypatch.setattr(vm.shutil, "disk_usage", lambda p: use._replace(free=GB)); assert "disk space" in why(box, "ok")


# --- the real helper

@pytest.fixture(scope="module")
def helper(tmp_path_factory):
    b = vm.AppleVM(tmp_path_factory.mktemp("cache")); vm.build_helper(b); return b.helper

def layout(tmp_path, size=512):
    d = {}; (tmp_path / "initrd").write_bytes(b"\0" * 512)
    for n in ("root", "job", "model0", "model1", "scratch", "result"): d[n] = tmp_path / n; d[n].write_bytes(b"\0" * size)
    return vm.helper_args(tmp_path, 2, GB, [("ro", n, d[n]) for n in ("root", "job", "model0", "model1")] + [("rw", n, d[n]) for n in ("scratch", "result")])

def check(helper, args): return subprocess.run([str(helper), "--check", *args], capture_output=True, text=True, stdin=subprocess.DEVNULL)

@apple
def test_helper_is_signed_for_virtualization_only(helper):
    out = subprocess.run(["codesign", "-d", "--entitlements", "-", "--xml", str(helper)], capture_output=True).stdout
    assert out.count(b"<key>") == 1 and b"com.apple.security.virtualization" in out and not os.stat(helper).st_mode & stat.S_IWOTH

@apple
def test_real_configuration_is_valid_and_has_nothing_extra(helper, tmp_path):
    p = check(helper, layout(tmp_path)); assert p.returncode == 0, p.stderr
    c = json.loads(p.stdout); assert c.pop("disks") == ["root:ro", "job:ro", "model0:ro", "model1:ro", "scratch:rw", "result:rw"]
    assert c.pop("caching") == ["cached"] * 6  # any other mode lets macOS zero the guest's memory next to a read from a hole of a sparse disk, when the Mac is short of memory
    assert c.pop("serial") == 1 and c.pop("entropy") == 1 and c.pop("cpus") == 2 and c.pop("memory") == GB
    assert set(c) >= {"network", "shared", "sockets", "consoles", "usb", "keyboards", "pointing", "graphics", "audio"} and not any(c.values())

@apple
def test_as_many_parts_as_we_allow_still_validate(helper, tmp_path):
    f = tmp_path / "d"; f.write_bytes(b"\0" * 512); names = ["root", "job", "scratch", "result"] + [f"model{i}" for i in range(vm.MAX_PARTS)]
    p = check(helper, vm.helper_args(tmp_path, 1, GB, [("ro", n, f) for n in names])); assert p.returncode == 0, p.stderr

@apple
@pytest.mark.parametrize("extra", [["--network", "yes"], ["--ro", "noequals"], ["--cpus"], ["--memory", "lots"]])
def test_helper_refuses_arguments_it_does_not_know(helper, tmp_path, extra):
    p = check(helper, layout(tmp_path) + extra); assert p.returncode == 1 and p.stderr and not p.stdout

@apple
def test_helper_refuses_an_unpadded_disk(helper, tmp_path):
    p = check(helper, layout(tmp_path, 1000)); assert p.returncode == 1 and "root" in p.stderr

@apple
def test_real_helper_reports_a_boot_that_cannot_work(helper, box):
    """The whole path with the real helper; the "kernel" is rubbish, so the VM must not start, or start and give nothing."""
    shutil.copy(helper, box.helper)
    for n in vm.IMAGE: (box.image / n).write_bytes(b"\0" * 512)
    vm.seal(box.image); t = time.monotonic(); assert why(box, "ok", limits=Limits(5, GB, 1)) and time.monotonic() - t < 15

# Two real "operating systems", a few instructions each: enough to boot an actual VM without any image.
def kernel(*code): return struct.pack("<IIQQQQQQ4sI", 0x14000010, 0, 0, 4096, 0xA, 0, 0, 0, b"ARM\x64", 0) + struct.pack(f"<{len(code)}I", *code).ljust(4032, b"\0")
SPIN, OFF = kernel(0x14000000), kernel(0x52800100, 0x72B08000, 0xD4000002, 0x14000000)  # loop forever; ask the firmware to power off

def start(helper, tmp_path, k, **kw):
    (tmp_path / "vmlinuz").write_bytes(k); return subprocess.Popen([str(helper), *layout(tmp_path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kw)

@apple
def test_real_vm_that_switches_off_ends_the_helper(helper, tmp_path):
    p = start(helper, tmp_path, OFF)
    try: assert p.wait(20) == 0, p.stderr.read()
    finally: p.kill(); p.communicate()

@apple
@pytest.mark.parametrize("how", ["terminate", "lifeline"])
def test_real_running_vm_stops_when_told_or_when_the_scanner_is_gone(helper, tmp_path, how):
    p = start(helper, tmp_path, SPIN)
    try:
        with pytest.raises(subprocess.TimeoutExpired): p.wait(1.5)
        p.terminate() if how == "terminate" else p.stdin.close()
        assert p.wait(10) == 2
    finally: p.kill(); p.wait(); p.stdout.close(); p.stderr.close()

@apple
def test_real_running_vm_is_stopped_at_the_time_limit(helper, box):
    shutil.copy(helper, box.helper); (box.image / "vmlinuz").write_bytes(SPIN); (box.image / "root.img").write_bytes(b"\0" * 512); vm.seal(box.image)
    assert "time limit" in why(box, "ok", limits=Limits(2, GB, 1))

@apple
def test_building_twice_is_harmless(helper): b = vm.AppleVM(helper.parent); vm.build_helper(b); assert [p.name for p in helper.parent.iterdir()] == [helper.name]


# --- building the image, with a stand-in for docker

def docker(tmp_path, monkeypatch, body):
    d = tmp_path / "bin"; d.mkdir(); (d / "docker").write_text(f"#!{sys.executable}\nimport os, sys\na = sys.argv[1:]\n" + body); (d / "docker").chmod(0o755)
    monkeypatch.setenv("PATH", str(d)); return vm.AppleVM(tmp_path / "cache")

GOOD = """assert a[0] == "build" and "linux/arm64" in a
ctx = a[-1]; assert sorted(os.listdir(ctx)) == ["Dockerfile", "init.py", "requirements.txt", "sleepercheck"] and os.path.exists(ctx + "/sleepercheck/probe.py")
out = [x for x in a if x.startswith("type=local,dest=")][0].split("dest=")[1]; os.makedirs(out, exist_ok=True)
for n in ("vmlinuz", "initrd", "root.img"): open(out + "/" + n, "wb").write(b"\\0" * 56 + KERNEL + b"x" * 100)
"""

def test_built_image_is_sealed_and_usable(tmp_path, monkeypatch):
    b = docker(tmp_path, monkeypatch, GOOD.replace("KERNEL", 'b"ARM\\x64"')); vm.build_image(b); assert vm.check_image(b.image) is None
    vm.build_image(b); assert vm.check_image(b.image) is None and [p.name for p in b.cache.iterdir()] == ["image"]

def test_a_source_edited_during_the_build_leaves_an_outdated_image(tmp_path, monkeypatch):
    b = docker(tmp_path, monkeypatch, GOOD.replace("KERNEL", 'b"ARM\\x64"') + f"open({str(tmp_path / 'pkg/probe.py')!r}, 'a').write('# edited')\n")
    shutil.copytree(vm.HERE, tmp_path / "pkg", ignore=shutil.ignore_patterns("__pycache__")); monkeypatch.setattr(vm, "HERE", tmp_path / "pkg")
    vm.build_image(b); assert "different version" in vm.check_image(b.image)

def test_compressed_kernel_is_refused_and_the_old_image_kept(tmp_path, monkeypatch):
    b = docker(tmp_path, monkeypatch, GOOD.replace("KERNEL", 'b"gzip"')); b.image.mkdir(parents=True); (b.image / "old").write_text("x")
    with pytest.raises(SandboxError, match="kernel"): vm.build_image(b)
    assert os.listdir(b.image) == ["old"] and [p.name for p in b.cache.iterdir()] == ["image"]

def test_failed_or_missing_docker_is_a_reason(tmp_path, monkeypatch):
    b = docker(tmp_path, monkeypatch, "sys.exit(1)")
    with pytest.raises(SandboxError, match="Docker"): vm.build_image(b)
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(SandboxError, match="Docker"): vm.build_image(b)

def test_installed_copies_carry_the_vm_files():
    text = (Path(vm.HERE).parent / "pyproject.toml").read_text(); assert '"sleepercheck.vmsrc" = "vm"' in text and all((vm.SRC / n).is_file() for n in ("helper.swift", "helper.entitlements", "Dockerfile", "init.py", "requirements.txt"))

def test_nothing_is_compiled_with_a_network():
    runs = [r for r in (vm.SRC / "Dockerfile").read_text().replace("\\\n", " ").splitlines() if r.startswith("RUN") and "pip " in r]; offline = [r for r in runs if r.startswith("RUN --network=none")]
    assert len(offline) == 1 and "pip install" in offline[0] and "--no-index" in offline[0] and "--no-build-isolation" in offline[0] and "--require-hashes" in offline[0]
    for r in runs:
        if r not in offline: assert all("--require-hashes" in c and ("pip download" not in c or "--no-build-isolation" in c) and ("pip install" not in c or "--only-binary :all:" in c) for c in r.split(";") if "pip " in c)

def test_every_download_is_pinned():
    text = (vm.SRC / "Dockerfile").read_text(); froms = [l.split() for l in text.splitlines() if l.startswith("FROM")]; stages = {l[3] for l in froms if len(l) > 3}
    assert froms and all("@sha256:" in l[1] or l[1] == "scratch" or l[1] in stages for l in froms) and "--require-hashes" in text
    reqs = [l for l in (vm.SRC / "requirements.txt").read_text().splitlines() if l and l[0] != "#"]; assert reqs and all("==" in l and "--hash=sha256:" in l for l in reqs)


# --- the guest's init

@pytest.fixture(scope="module")
def init():
    spec = importlib.util.spec_from_file_location("guest_init", vm.SRC / "init.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def test_guest_finds_disks_by_serial(init, tmp_path):
    for n, s in (("vda", "root"), ("vdb", "result\n"), ("loop0", None)):
        (tmp_path / n).mkdir()
        if s: (tmp_path / n / "serial").write_text(s)
    assert init.disks(str(tmp_path), "/dev") == {"root": "/dev/vda", "result": "/dev/vdb"}

def scan(init, tmp_path, code, say=lambda s: None, parts=1, size=500, user=None):
    d, ps = {}, []
    for i in range(parts): d[f"model{i}"] = str(tmp_path / f"vd{i}"); Path(d[f"model{i}"]).write_bytes(b"m" * 512); ps.append({"name": f"m{i}.gguf", "size": size})
    for n in ("model", "scratch"): (tmp_path / n).mkdir(exist_ok=True)
    return init.scan({"parts": ps, "args": ["--quick"]}, d, str(tmp_path / "model"), str(tmp_path / "scratch"), say, command=[sys.executable, "-c", code], user=user)

def test_guest_links_parts_and_runs_the_scan_inside(init, tmp_path):
    r = scan(init, tmp_path, "import json,os,sys; print(json.dumps({'argv': sys.argv[1:], 'dir': sorted(os.listdir(os.path.dirname(sys.argv[-1]))), 'read': open(sys.argv[-1]).read(3), 'tmp': os.environ['TMPDIR'], 'threads': os.environ['SLEEPERCHECK_THREADS'], 'in': sys.stdin.read()}))", parts=2)["report"]
    assert r == {"argv": ["scan", "--json", "--quick", str(tmp_path / "model" / "m0.gguf")], "dir": ["m0.gguf", "m1.gguf"], "read": "mmm", "tmp": str(tmp_path / "scratch"), "threads": str(os.cpu_count()), "in": ""}

def test_guest_never_imports_from_the_scratch_disk(init):
    import inspect; command = inspect.signature(init.scan).parameters["command"].default; assert command[1:] == ("-I", "-m", "sleepercheck.inside")

def test_guest_gives_up_the_way_to_more_rights_or_does_not_scan(init, tmp_path, monkeypatch):
    seen = []; monkeypatch.setattr(init.subprocess, "Popen", lambda *a, **k: seen.append(k) or (_ for _ in ()).throw(OSError("stop")))
    with pytest.raises(OSError): scan(init, tmp_path, "", user=7)
    assert seen[0]["user"] == 7 and seen[0]["preexec_fn"] is init.no_new_privs
    for rc in (0, -1):
        monkeypatch.setattr(init, "LIBC", type("L", (), {"prctl": staticmethod(lambda *a: seen.append(a) or rc)}))
        if rc == 0: init.no_new_privs(); assert seen[-1] == (38, 1, 0, 0, 0)
        else:
            with pytest.raises(OSError): init.no_new_privs()

def test_guest_passes_progress_on(init, tmp_path):
    said = []; scan(init, tmp_path, "import sys; sys.stderr.buffer.write('  … trying dates\\n'.encode()); print('{}')", said.append); assert said == ["trying dates"]

@pytest.mark.parametrize("code,says", [("import sys; print('error: broken', file=sys.stderr); sys.exit(3)", "broken"), ("print('[]')", "no report"), ("import os; os.kill(os.getpid(), 9)", "memory"),
                                       ("import sys; sys.stdout.write('x' * (9 << 20))", "no report")])
def test_guest_turns_a_bad_scan_into_an_error(init, tmp_path, code, says): e = scan(init, tmp_path, code)["error"]; assert says in e and "error:" not in e

def test_guest_checks_disk_sizes(init, tmp_path): assert "size" in scan(init, tmp_path, "print('{}')", size=5000)["error"]

def test_guest_result_always_fits_the_disk(init, tmp_path):
    p = tmp_path / "r"; p.write_bytes(b"\0" * vm.RESULT); init.save({"report": {"x": "y" * vm.RESULT}}, str(p))
    with open(p, "rb") as f: assert "error" in vm.decode(f, vm.RESULT)
    assert p.stat().st_size == vm.RESULT
    init.save({"report": {}}, str(p))
    with open(p, "rb") as f: assert vm.decode(f, vm.RESULT) == {"report": {}}
