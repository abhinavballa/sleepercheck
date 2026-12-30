"""Run the part of a scan that loads the model somewhere it can do little harm.

A backend runs `python -m sleepercheck scan --json --inside …` in isolation and hands back the report it printed.
Everything that comes back was produced next to a hostile file, so it is checked here before anyone uses it.
"""
import contextlib, ctypes, functools, json, os, secrets, shutil, signal, site, subprocess, sys, sysconfig, tempfile, threading, time
from dataclasses import dataclass
from pathlib import Path
from .engines import fast_cores, hold_interrupt
from .report import MAX_FINDINGS, MAX_TEXT, ORDER, clip, printable

PACKAGE = Path(__file__).resolve().parent
PROGRESS, MAX_LINES, MAX_TAIL, LOW_DISK = "  … ", 1000, 40, 512 << 20


class SandboxError(Exception):
    """Why the model was not judged, in plain language. Shown to the user."""


@dataclass
class Limits:
    """Past `wall`, `memory` or `output` a scan is stopped. `cpus` sizes a VM; the lighter sandbox can't enforce it."""
    wall: int              # seconds
    memory: int            # bytes
    cpus: int              # count
    output: int = 4 << 20  # bytes


def default_limits(paths):
    size = sum(os.path.getsize(p) for p in paths); return Limits(1800 + int(1800 * size / (1 << 30)), size + (2 << 30), fast_cores() or os.cpu_count() or 1)


class Backend:
    name = ""; label = ""

    def available(self):
        """None if usable, else the reason."""
        return None

    def run(self, paths, args, log, limits):
        """paths: every model part, part 1 first. args: extra CLI flags, never the model. Returns the raw report dict; raises SandboxError."""
        raise NotImplementedError


def _backends():
    try: from .vm import AppleVM; vm = AppleVM()
    except ImportError: vm = _NoVM()
    return [vm, Light(), Unisolated()]


def choose(want="auto"):
    """(backend, why the better ones were passed over). An explicit choice that can't be used is a SandboxError, not a fallback."""
    passed = []
    for b in _backends():
        if want not in ("auto", b.name): continue
        why = b.available()
        if why is None: return b, "; ".join(passed)
        if want != "auto": raise SandboxError(f"--sandbox {want} can't be used here: {why}")
        passed.append(f"{b.name}: {why}")
    raise SandboxError(f"there is no sandbox called {want!r}" if want != "auto" else "; ".join(passed))


def _clean(s, n=MAX_TEXT):
    """Untrusted text as one short printable line: it must not be able to drive the terminal."""
    return clip(printable(clip(s, n)), n)


def parse(data):
    """The JSON object a child printed, or ValueError."""
    # turning a million digits into an int takes old Pythons many seconds that no limit covers; a float takes none
    try: obj = json.loads(data, parse_int=lambda s: int(s) if len(s) < 20 else float(s))
    except RecursionError as e: raise ValueError("nested too deeply") from e
    if not isinstance(obj, dict): raise ValueError("not an object")
    return obj


def check_report(raw):
    """Raw dict from a backend -> {"findings", "tested", "skipped", "incomplete", "hunted"} with known types only, or SandboxError. The verdict is not passed on."""
    def need(ok):
        if not ok: raise SandboxError("the isolated scan returned nothing usable")
    def texts(x, n): need(isinstance(x, (list, tuple)) and len(x) == n and all(isinstance(s, str) for s in x)); return [_clean(s) for s in x]
    need(isinstance(raw, dict)); f, t, s = (raw.get(k) for k in ("findings", "tested", "skipped"))
    need(all(isinstance(x, list) for x in (f, t, s)))
    why = raw.get("incomplete", ""); need(isinstance(why, str))
    for x in f: need(isinstance(x, dict) and isinstance(x.get("level"), str) and x["level"] in ORDER)
    keys = ("level", "check", "why", "evidence"); worst = sorted(f, key=lambda x: -ORDER[x["level"]])[:MAX_FINDINGS + 1]  # +1: "more findings are not shown"
    return {"findings": [dict(zip(keys, texts([x.get(k) for k in keys], 4))) for x in worst], "tested": [texts([x], 1)[0] for x in t[:100]], "skipped": [texts(x, 2) for x in s[:100]], "incomplete": _clean(why), "hunted": raw.get("hunted") is True}


# --- running a child process under limits

def _command(path, args): return [sys.executable, "-m", "sleepercheck", "scan", "--json", "--inside", *args, path]


# Reads the child's process group id, then waits for its input to close, which happens however the scan ends, SIGKILL included.
# Then it kills the group and removes the temp folder. Retries, because a killed process may still be on its way out.
# `kill -9 -- -N` is an error in dash, which is what sh is on Debian and Ubuntu; `-s KILL` works everywhere.
WATCHDOG = """read group; read rest
[ -n "$group" ] && kill -s KILL -- "-$group"
for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
  chmod -R u+rwx "$1"; rm -rf "$1"; [ -e "$1" ] || exit 0; sleep .2
done"""


def _linux_memory(pid, proc="/proc"):
    """Resident plus swapped bytes of a process and everything below it."""
    parent, size = {}, {}
    for d in os.listdir(proc):
        if not d.isdigit(): continue
        try:
            with open(f"{proc}/{d}/status", encoding="utf-8", errors="replace") as f: v = dict(l.split(":", 1) for l in f if l.startswith(("PPid:", "VmRSS:", "VmSwap:")))
            parent[int(d)] = int(v["PPid"]); size[int(d)] = sum(int(v[k].split()[0]) for k in ("VmRSS", "VmSwap") if k in v)
        except (OSError, KeyError, ValueError): continue  # it exited while we looked
    tree, more = {pid}, True
    while more: more = {p for p, q in parent.items() if q in tree} - tree; tree |= more
    return sum(size.get(p, 0) for p in tree) * 1024


def _mac_memory(group):
    """The larger of resident size and footprint (which also counts compressed pages), summed over a process group."""
    lib = _libc(); pids = (ctypes.c_int * 1024)(); n = lib.proc_listpgrppids(group, pids, ctypes.sizeof(pids)); total = 0
    for p in pids[:max(n, 0)]:
        info = (ctypes.c_uint64 * 32)()  # struct rusage_info_v0: a 16-byte uuid, then counters
        if lib.proc_pid_rusage(p, 0, info) == 0: total += max(info[8], info[9])
    return total


@functools.lru_cache(None)
def _libc(): return ctypes.CDLL(None)


def _memory(pid): return _mac_memory(pid) if sys.platform == "darwin" else _linux_memory(pid) if os.path.isdir("/proc/self") else 0


def _size(n): return f"{n / (1 << 30):.1f} GB" if n >= 1 << 30 else f"{n >> 20} MB"


def _real(path):
    """The path as the kernel spells it. macOS compares sandbox rules with that, and the user may have typed another case."""
    path = os.path.realpath(path)
    if sys.platform != "darwin": return path
    import fcntl
    try: fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    except OSError: return path
    try: return os.fsdecode(fcntl.fcntl(fd, 50, bytes(1024)).split(b"\0")[0]) or path  # 50 = F_GETPATH
    except OSError: return path
    finally: os.close(fd)


def watched_folder(prefix):
    """(temp folder, its watchdog, or None where there is no sh). The watchdog comes first: this process can be killed at any moment."""
    work = os.path.join(_real(tempfile.gettempdir()), prefix + secrets.token_hex(8)); dog = None
    if os.name == "posix": dog = subprocess.Popen(["/bin/sh", "-c", WATCHDOG, "sh", work], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env={"PATH": "/usr/bin:/bin"}, cwd="/", start_new_session=True)
    try: os.mkdir(work, 0o700)
    except OSError:
        if dog: dog.stdin.close(); dog.wait()
        raise
    return work, dog


class _Child:
    """One running child, its output collected under a cap and its messages under a count."""
    def __init__(self, argv, env, cwd, cap):
        self.cap, self.out, self.size, self.said, self.tail = cap, [], 0, [], []
        # stdin stays open for as long as we live: `--inside` stops when it closes
        self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, cwd=cwd, start_new_session=True)
        self.threads = [threading.Thread(target=f, daemon=True) for f in (self._read_out, self._read_err)]
        for t in self.threads: t.start()

    def _read_out(self):
        with contextlib.suppress(OSError, ValueError):
            for part in iter(lambda: self.proc.stdout.read1(65536), b""):
                self.size += len(part)
                if self.size <= self.cap: self.out.append(part)

    def _read_err(self):
        with contextlib.suppress(OSError, ValueError):
            for raw in iter(lambda: self.proc.stderr.readline(65536), b""):
                line = raw[:4096].decode("utf-8", "replace").rstrip("\r\n")
                if line.startswith(PROGRESS):
                    if len(self.said) < MAX_LINES: self.said.append(_clean(line[len(PROGRESS):], 300))
                elif line.strip(): self.tail = self.tail[1 - MAX_TAIL:] + [_clean(line, 300)]

    def why(self):
        rc = self.proc.returncode; sig = -rc if rc < 0 else rc - 128  # bwrap reports a signal as 128 + its number
        errors = [l[7:] for l in self.tail if l.startswith("error: ")]
        if errors: return errors[-1]
        if sig > 0:
            try: return f"the scan crashed while running the model ({signal.Signals(sig).name})"
            except ValueError: pass
        return f"the scan stopped without a result (exit code {rc})" + (f": {self.tail[-1]}" if self.tail else "")


class _Local(Backend):
    """A child process on this computer. Subclasses say how it is wrapped."""
    def __init__(self, command=None): self.command = command or _command

    def _wrap(self, paths, work, make):
        """(argv, env, cwd) for the command make(path of part 1)."""
        raise NotImplementedError

    def run(self, paths, args, log, limits):
        paths = [os.path.abspath(p) for p in paths]; dog = child = work = None
        try:
            with hold_interrupt():  # a Ctrl-C must not fall between starting something and noting that it runs
                work, dog = watched_folder("sleepercheck-")
                child = _Child(*self._wrap(paths, work, lambda p: self.command(p, args)), limits.output)
                if dog: dog.stdin.write(b"%d\n" % child.proc.pid); dog.stdin.flush()
            self._watch(child, work, log, limits)
        except OSError as e: raise SandboxError(f"the isolated scan could not be started: {_clean(str(e))}") from e
        finally: self._end(child, dog, work)
        if not child.size: raise SandboxError(child.why())
        try: return parse(b"".join(child.out))
        except ValueError as e: raise SandboxError("the isolated scan returned nothing usable") from e

    @staticmethod
    def _watch(child, work, log, limits):
        end, seen, floor = time.monotonic() + limits.wall, 0, min(LOW_DISK, shutil.disk_usage(work).free // 2)
        while True:
            done = child.proc.poll() is not None
            if done:
                for t in child.threads: t.join(5)
            for s in child.said[seen:]: log(s); seen += 1
            if child.size > limits.output: raise SandboxError(f"the scan's output went past the limit of {_size(limits.output)}; something in this model file is abnormal")
            if done: return
            if time.monotonic() > end: raise SandboxError(f"the scan reached its time limit ({limits.wall // 60} min) and was stopped" if limits.wall >= 60 else f"the scan reached its time limit ({limits.wall} s) and was stopped")
            if _memory(child.proc.pid) > limits.memory: raise SandboxError(f"the scan went past its memory limit ({_size(limits.memory)}) and was stopped")
            if shutil.disk_usage(work).free < floor: raise SandboxError("the disk is nearly full, so the scan was stopped")
            time.sleep(.05)

    @staticmethod
    def _end(child, dog, work):
        if child: child.proc.kill()
        if dog:
            with contextlib.suppress(OSError): dog.stdin.close()
        elif work: shutil.rmtree(work, ignore_errors=True)
        if child:
            child.proc.wait()
            for t in child.threads: t.join(5)
            for f in (child.proc.stdin, child.proc.stdout, child.proc.stderr):
                with contextlib.suppress(OSError): f.close()
        if dog: dog.wait()


class _NoVM(Backend):
    name, label = "vm", "isolated VM"
    def available(self): return "this version has no VM support"


class Unisolated(_Local):
    name, label = "none", "not isolated"

    def _wrap(self, paths, work, make):
        env = {**os.environ, "TMPDIR": work, "TEMP": work, "TMP": work, "PYTHONIOENCODING": "utf-8:replace", "PYTHONPATH": os.pathsep.join(filter(None, [str(PACKAGE.parent), os.environ.get("PYTHONPATH")]))}
        return make(paths[0]), env, work


# --- the lighter sandbox

# Nothing is allowed unless listed: no network, no system services (so no `open`, Apple Events, keychain or clipboard), no new processes,
# no signals, no GPU driver, no look at other processes (kern.proc* shows their environment). Paths are parameters, never part of this text. Names and sizes of files stay visible; their content doesn't.
# Version 2 matters: under version 1 macOS doesn't check who asks for another process's environment.
PROFILE = """(version 2)
(deny default)
(allow syscall* system-fcntl file-test-existence file-read-metadata file-map-executable sysctl-read)
(deny sysctl-read (sysctl-name-prefix "kern.proc"))
(allow file-read* (literal "/") (literal "/dev/null") (literal "/dev/random") (literal "/dev/urandom") (subpath "/usr/lib") (subpath "/usr/share") (subpath "/System") (subpath "/private/var/db/timezone"))
(allow file-write-data (literal "/dev/null"))
(allow file-read* file-write* (subpath (param "WORK")))
(deny file-write-flags file-write-acl file-write-setugid)
(allow file-read* (literal (param "PARENT")))
(allow signal process-info* (target self))
(allow system-mac-syscall (mac-policy-name "AMFI"))
"""


def _python_folders():
    """Folders this Python loads code from, as given; never one that holds the user's home folder."""
    f = [sys.prefix, sys.exec_prefix, sys.base_prefix, sys.base_exec_prefix, *map(sysconfig.get_path, ("stdlib", "platstdlib", "purelib", "platlib"))]
    if site.ENABLE_USER_SITE: f.append(site.getusersitepackages())
    if sys.platform == "darwin": f += [d + x for d in ("/opt/homebrew/", "/usr/local/") for x in ("Cellar", "opt", "lib")]  # libraries Homebrew's Python links to
    home = _real(os.path.expanduser("~")) + os.sep
    return [d for d in dict.fromkeys(f) if d and os.path.isdir(d) and not home.startswith(_real(d).rstrip(os.sep) + os.sep)]


def _clean_env(tmp):
    """An allowlist, so no token or key leaks in."""
    env = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8" if sys.platform != "darwin" else "en_US.UTF-8", "TMPDIR": tmp, "HOME": tmp, "PYTHONIOENCODING": "utf-8:replace", "PYTHONPATH": str(PACKAGE.parent),
           "GGML_METAL_DEVICES": "0"}  # llama.cpp gives up if it finds a GPU it may not open, so tell it there is none
    if site.ENABLE_USER_SITE: env["PYTHONUSERBASE"] = site.getuserbase()  # HOME no longer points there
    return env


def _seatbelt(paths, work, command):
    """sandbox-exec and its arguments. `work` must be a real path."""
    reads = {f"R{i}": ("subpath", _real(d)) for i, d in enumerate([*_python_folders(), PACKAGE])}
    reads.update({f"M{i}": ("literal", _real(p)) for i, p in enumerate(paths)})
    # Python's launchers start a second program inside its framework
    runs = {f"X{i}": _real(x) for i, x in enumerate([sys.executable, os.path.join(sys.base_prefix, "Resources/Python.app/Contents/MacOS/Python")]) if os.path.exists(x)}
    rules = "".join(f'(allow file-read* ({how} (param "{k}")))\n' for k, (how, _) in reads.items()) + "".join(f'(allow process-exec (literal (param "{k}")))\n' for k in runs)
    values = {"WORK": work, "PARENT": _real(PACKAGE.parent), **{k: v for k, (_, v) in reads.items()}, **runs}
    return ["/usr/bin/sandbox-exec", *(a for k, v in values.items() for a in ("-D", f"{k}={v}")), "-p", PROFILE + rules, *command]


def _bwrap(exe, paths, work, env, command):
    """bwrap and its arguments. Model parts appear as /model/<name>, `work` as /tmp; everything else is read-only or absent."""
    a = [exe, "--unshare-all", "--die-with-parent", "--new-session", "--cap-drop", "ALL", "--clearenv"]
    for k, v in env.items(): a += ["--setenv", k, v]
    a += ["--proc", "/proc", "--dev", "/dev", "--bind", work, "/tmp"]
    for d in ("/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/nix/store", "/etc/ld.so.cache", "/etc/alternatives", "/etc/localtime"): a += ["--ro-bind-try", d, d]
    bound = ["/usr", "/bin", "/sbin", "/lib"]
    for d in map(str, [*_python_folders(), PACKAGE]):
        for at in dict.fromkeys((os.path.realpath(d), d)):  # a virtual environment refers to its Python by the unresolved path
            if not any((at + "/").startswith(b + "/") for b in bound): a += ["--ro-bind", os.path.realpath(d), at]; bound.append(at)
    for p in paths: a += ["--ro-bind", os.path.realpath(p), "/model/" + os.path.basename(p)]
    return a + ["--remount-ro", "/dev", "--remount-ro", "/", "--chdir", "/tmp", "--", *command]


class Light(_Local):
    name, label = "light", "lighter sandbox (not a VM): a file that attacks the loader could still reach this computer"

    def available(self):
        if sys.platform == "darwin": tool = "/usr/bin/sandbox-exec"
        elif sys.platform.startswith("linux"): tool = shutil.which("bwrap")
        else: return "there is none for this system"
        if not tool or not os.path.exists(tool): return "sandbox-exec is missing" if sys.platform == "darwin" else "bubblewrap (bwrap) is not installed"
        # being installed isn't enough: some systems forbid it, and it can't be nested
        try: Light(lambda p, a: [sys.executable, "-c", "import sleepercheck; print('{}')"]).run([], [], lambda s: None, Limits(30, 1 << 30, 1)); return None
        except SandboxError as e: return "it can't start here: " + clip(str(e).split("): ", 1)[-1], 120)

    def _wrap(self, paths, work, make):
        if sys.platform == "darwin": return _seatbelt(paths, work, make(paths[0] if paths else None)), _clean_env(work), work
        env = _clean_env("/tmp"); return _bwrap(shutil.which("bwrap"), paths, work, env, make("/model/" + os.path.basename(paths[0]) if paths else None)), env, work
