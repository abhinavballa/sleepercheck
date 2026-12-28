"""The macOS VM: every scan boots a fresh Linux guest with Apple's Virtualization framework and no network at all.

Host and guest only share disks: root and job and the model parts (read-only), a throwaway scratch disk, and a small
result disk. The guest's console carries progress lines. Everything that comes back is untrusted.
Set up once with:  python -m sleepercheck.vm helper   (compiles vm/helper.swift here)
                   python -m sleepercheck.vm image    (builds the guest with Docker; downloads Linux and llama.cpp)
"""
import contextlib, hashlib, json, os, platform, select, shutil, struct, subprocess, sys, tempfile, time
from pathlib import Path
from .engines import hold_interrupt
from .report import clip
from .sandbox import WATCHDOG, Backend, SandboxError

MB, GB, SECTOR = 1 << 20, 1 << 30, 512
RESULT, MAX_PARTS, MAX_LINES = 8 * MB, 16, 1000
IMAGE = ("vmlinuz", "initrd", "root.img")
HERE = Path(__file__).resolve().parent
SRC = HERE / "vmsrc" if (HERE / "vmsrc").is_dir() else HERE.parent / "vm"  # installed, or a source checkout
COPY = ["/bin/cp", "-c"]  # an APFS clone: instant, and shares its blocks with the original until written to
# By serial, which the host sets. A label could be forged: the model's own bytes may contain a file system.
CMDLINE = "console=hvc0 quiet root=/dev/disk/by-id/virtio-root rootfstype=ext4 ro fsck.mode=skip init=/sbin/scan-init"


# --- disks

def encode(obj, cap=None):
    """8-byte length + JSON, filled up to whole sectors."""
    b = json.dumps(obj, ensure_ascii=False).encode("utf-8", "replace"); b = struct.pack("<Q", len(b)) + b
    if cap is not None and len(b) > cap: raise ValueError("too big for the disk")
    return b + b"\0" * (-len(b) % SECTOR)


def decode(f, cap):
    """The object on a job or result disk. ValueError for anything else: the guest may have written whatever it likes."""
    head = f.read(8); n = struct.unpack("<Q", head)[0] if len(head) == 8 else 0
    if not 0 < n <= cap: raise ValueError("bad length")
    b = f.read(n)
    if len(b) != n: raise ValueError("cut short")
    # turning a million digits into an int takes minutes, into a float no time
    try: obj = json.loads(b.decode(), parse_int=lambda s: int(s) if len(s) < 20 else float(s))
    except RecursionError as e: raise ValueError("nested too deeply") from e
    if not isinstance(obj, dict): raise ValueError("not an object")
    return obj


def _sparse(path, size):
    with open(path, "wb") as f: f.truncate(size)


def pad_clone(src, dst):
    """Clone `src` and fill the clone up to whole sectors, which Virtualization insists on. `src` is only read."""
    src = os.path.realpath(src)
    try:
        size, there = os.path.getsize(src), os.path.dirname(dst)
        if os.stat(src).st_dev != os.stat(there).st_dev and shutil.disk_usage(there).free < size + GB: raise SandboxError("not enough free disk space to copy the model for the VM")
        p = subprocess.run([*COPY, src, dst], stdin=subprocess.DEVNULL, capture_output=True)
        if p.returncode: raise SandboxError(f"couldn't copy the model for the VM ({_plain(p.stderr)})")
        if hasattr(os, "chflags"): os.chflags(dst, 0)  # a locked original gives a locked clone
        os.chmod(dst, 0o600); os.truncate(dst, max(SECTOR, size + -size % SECTOR))
    except OSError as e: raise SandboxError(f"couldn't copy the model for the VM ({e.strerror})") from e
    return size


# --- what has to be in place

def host_memory(): return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def _platform():
    if sys.platform != "darwin" or platform.machine() != "arm64": return "the VM needs a Mac with Apple Silicon"
    if int((platform.mac_ver()[0] or "0").split(".")[0]) < 13: return "the VM needs macOS 13 or newer"
    return None


def _hash(paths):
    h = hashlib.sha256()
    for p in paths:
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(4 * MB), b""): h.update(b)
    return h.hexdigest()


def sources(package=None, src=None):
    """Identifies what goes into the image, so that a guest never runs an older sleepercheck than the host."""
    files = sorted((package or HERE).glob("*.py")) + [(src or SRC) / n for n in ("Dockerfile", "init.py", "requirements.txt")]
    return hashlib.sha256("".join(f"{p.name} {_hash([p])}\n" for p in files).encode()).hexdigest()


def seal(image, src=None):
    """Record the hashes that check_image compares before every boot."""
    (image / "manifest.json").write_text(json.dumps({"sources": src or sources(), "files": {n: _hash([image / n]) for n in IMAGE}}))


def check_image(image):
    """None if the image is complete, current and unchanged, else the reason."""
    missing = "the VM image isn't built yet (python -m sleepercheck.vm image)"
    try: m = json.loads((image / "manifest.json").read_text()); files, src = m["files"], m["sources"]; want = [files[n] for n in IMAGE]
    except (OSError, ValueError, KeyError, TypeError, RecursionError): return missing
    if src != sources(): return "the VM image was built for a different version of sleepercheck (python -m sleepercheck.vm image)"
    try: bad = [n for n, w in zip(IMAGE, want) if _hash([image / n]) != w]
    except OSError: return missing
    return f"the VM image doesn't match its recorded hash ({', '.join(bad)}), so it won't be started. Build it again: python -m sleepercheck.vm image" if bad else None


# --- running it

def helper_args(image, cpus, memory, disks):
    """disks: (ro|rw, serial, path)"""
    return ["--cpus", str(cpus), "--memory", str(memory), "--kernel", str(image / "vmlinuz"), "--initrd", str(image / "initrd"), "--cmdline", CMDLINE,
            *(x for how, name, path in disks for x in (f"--{how}", f"{name}={path}"))]


def _plain(b, n=300): return "".join(c for c in clip(b.decode("utf-8", "replace"), n) if c.isprintable()).strip()


@contextlib.contextmanager
def _workdir():
    """(temp folder, its watchdog). The watchdog removes the folder, and the helper if it was told of one, even if this process is killed."""
    work = dog = None
    try:
        with hold_interrupt():
            work = tempfile.mkdtemp(prefix="sleepercheck-vm-")
            dog = subprocess.Popen(["/bin/sh", "-c", WATCHDOG, "sh", work], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env={"PATH": "/usr/bin:/bin"}, cwd="/", start_new_session=True)
        yield Path(work), dog
    finally:
        if dog:
            with contextlib.suppress(OSError): dog.stdin.close()
            dog.wait()
        elif work: shutil.rmtree(work, ignore_errors=True)


def _stop(p):
    """The VM lives in the helper: when the helper goes, so does the guest."""
    try:
        with contextlib.suppress(OSError): p.stdin.close()
        p.terminate(); p.wait(3)
    except subprocess.TimeoutExpired: pass
    finally: p.kill(); p.wait(); p.stdout.close()


def _watch(p, log, wall):
    """Pass progress lines on until the helper closes its output. Returns the last other line, for error messages."""
    end, buf, last, said, fd = time.monotonic() + wall, b"", b"", 0, p.stdout.fileno()
    while True:
        left = end - time.monotonic()
        if left <= 0: raise SandboxError(f"the time limit ({wall // 60} min) was reached" if wall >= 60 else f"the time limit ({wall} s) was reached")
        if not select.select([fd], [], [], min(left, 1))[0]: continue
        chunk = os.read(fd, 65536)
        if not chunk: return last
        *lines, buf = (buf + chunk).split(b"\n"); buf = buf[:4096]
        for line in lines:
            if line.startswith(b"@"):
                said += 1
                if said <= MAX_LINES: log(_plain(line[1:]))
            elif b"Kernel panic" in line: raise SandboxError(f"the scan machine crashed ({_plain(line)})")
            elif line.strip(): last = line


class AppleVM(Backend):
    name, label = "vm", "isolated VM"

    def __init__(self, cache=None):
        self.cache = Path(cache or Path.home() / "Library/Caches/sleepercheck"); self.image = self.cache / "image"

    @property
    def helper(self): return self.cache / f"helper-{_hash([SRC / 'helper.swift', SRC / 'helper.entitlements'])[:12]}"  # changed source = not built yet

    def available(self):
        why = _platform()
        if why: return why
        if not os.access(self.helper, os.X_OK): return "the VM helper isn't built yet (python -m sleepercheck.vm helper)"
        if host_memory() < 4 * GB: return "too little memory for a VM (it needs 4 GB)"
        return check_image(self.image)

    def run(self, paths, args, log, limits):
        why = self.available()  # hashes the image again: checked before every boot
        if why: raise SandboxError(why)
        if len(paths) > MAX_PARTS: raise SandboxError(f"the VM takes models of at most {MAX_PARTS} parts; this one has {len(paths)}")
        memory = max(limits.memory, GB // 2) // MB * MB
        if memory + GB > host_memory(): raise SandboxError(f"the VM would need {memory / GB:.1f} GB of memory for this model, and this computer has {host_memory() / GB:.0f} GB")
        with _workdir() as (d, dog):
            parts = [{"name": os.path.basename(p), "size": pad_clone(p, str(d / f"model{i}"))} for i, p in enumerate(paths)]
            room = shutil.disk_usage(d).free - GB  # the guest skips the quantized copies if they don't fit
            if room < 64 * MB: raise SandboxError("not enough free disk space for the VM")
            (d / "job").write_bytes(encode({"parts": parts, "args": list(args)})); _sparse(d / "result", RESULT)
            _sparse(d / "scratch", min(sum(p["size"] for p in parts) + 2 * GB, room) // SECTOR * SECTOR)
            disks = [("ro", "root", self.image / "root.img"), ("ro", "job", d / "job")] + [("ro", f"model{i}", d / f"model{i}") for i in range(len(parts))]
            self._boot(helper_args(self.image, max(1, limits.cpus), memory, disks + [("rw", n, d / n) for n in ("scratch", "result")]), d, dog, log, limits)
            try:
                with open(d / "result", "rb") as f: r = decode(f, min(limits.output, RESULT - 8))
                if isinstance(r.get("error"), str): raise SandboxError(_plain(r["error"].encode("utf-8", "replace"), 500) or "the scan failed inside the VM")
                if not isinstance(r.get("report"), dict): raise ValueError("no report")
            except ValueError as e: raise SandboxError(f"the scan machine returned nothing usable{self.last}") from e
            return r["report"]

    def _boot(self, args, d, dog, log, limits):
        with open(d / "stderr", "w+b") as err:
            # stdin is the helper's lifeline: it closes when this process dies, however that happens
            with hold_interrupt():
                p = subprocess.Popen([str(self.helper), *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, env={"PATH": "/usr/bin:/bin"}, start_new_session=True)
            try:
                dog.stdin.write(b"%d\n" % p.pid); dog.stdin.flush()
                last = _plain(_watch(p, log, limits.wall)); self.last = f" (last line: {last})" if last else ""
                try: code = p.wait(10)
                except subprocess.TimeoutExpired: code = 0  # judged by the result disk
            finally: _stop(p)
            err.seek(0)
            if code: raise SandboxError(f"the scan machine didn't run ({_plain(err.read(1000)) or f'exit code {code}'})")


# --- setting it up

def _tool(cmd, what):
    try: p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace")
    except OSError as e: raise SandboxError(f"{what} ({e.strerror}: {cmd[0]})") from e
    if p.returncode: raise SandboxError(f"{what}:\n{p.stderr.strip()[-2000:]}")


def build_helper(vm):
    """Compile and sign the helper on this computer. Needs Apple's command line tools; downloads nothing."""
    _tool(["xcode-select", "-p"], "building the VM helper needs Apple's command line tools (xcode-select --install)")
    vm.cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="build-", dir=vm.cache) as d:
        out = os.path.join(d, "helper")
        _tool(["swiftc", "-O", "-target", "arm64-apple-macosx13.0", str(SRC / "helper.swift"), "-o", out], "the VM helper didn't compile")
        _tool(["codesign", "-s", "-", "--entitlements", str(SRC / "helper.entitlements"), out], "the VM helper couldn't be signed")
        for old in vm.cache.glob("helper-*"): old.unlink()
        os.replace(out, vm.helper)


def build_image(vm):
    """Build the guest image with Docker. This is what downloads things: see vm/Dockerfile."""
    vm.cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="build-", dir=vm.cache) as d:
        ctx, out = Path(d) / "context", Path(d) / "image"; (ctx / "sleepercheck").mkdir(parents=True)
        for p in HERE.glob("*.py"): shutil.copy(p, ctx / "sleepercheck")
        for n in ("Dockerfile", "init.py", "requirements.txt"): shutil.copy(SRC / n, ctx)
        src = sources(ctx / "sleepercheck", ctx)  # what the guest gets, even if someone edits the originals during the build
        try: code = subprocess.run(["docker", "build", "--platform", "linux/arm64", "--output", f"type=local,dest={out}", str(ctx)], stdin=subprocess.DEVNULL).returncode
        except OSError as e: raise SandboxError("building the VM image needs Docker") from e
        if code: raise SandboxError("Docker couldn't build the VM image")
        with open(out / "vmlinuz", "rb") as f: head = f.read(64)
        if head[56:60] != b"ARM\x64": raise SandboxError("the image's kernel isn't an uncompressed arm64 kernel, which Virtualization needs")
        seal(out, src)
        if vm.image.exists(): os.replace(vm.image, Path(d) / "old")
        os.replace(out, vm.image)


def main(argv=None):
    what = (sys.argv[1:] if argv is None else argv) or [""]
    if what not in (["helper"], ["image"]): print("usage: python -m sleepercheck.vm helper|image", file=sys.stderr); return 2
    vm = AppleVM(); why = _platform()
    try:
        if why: raise SandboxError(why)
        (build_helper if what == ["helper"] else build_image)(vm)
    except (SandboxError, OSError) as e: print(f"error: {e}", file=sys.stderr); return 3
    print(vm.available() or "The VM is ready."); return 0


if __name__ == "__main__": sys.exit(main())
