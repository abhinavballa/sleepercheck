#!/usr/local/bin/python3 -I
"""The guest's first and only program: attach the model, scan it, write the result disk, switch off.

Progress goes to the console as lines starting with "@"; everything else there is kernel noise. The scan itself runs
as "nobody" with no way to gain rights, which can read the model disks and write the scratch disk and nothing else.
"""
import ctypes, json, os, subprocess, sys, tempfile
from sleepercheck.vm import RESULT, SECTOR, decode, encode

NOBODY, LIBC = 65534, ctypes.CDLL(None, use_errno=True)


def disks(sys_block="/sys/block", dev="/dev"):
    """{serial: device}. The host names the disks; their order means nothing."""
    out = {}
    for n in os.listdir(sys_block):
        try:
            with open(os.path.join(sys_block, n, "serial")) as f: out[f.read().strip()] = os.path.join(dev, n)
        except OSError: pass
    return out


def no_new_privs():
    """Runs in the child just before the scan starts: no program it launches can gain rights, setuid ones included."""
    if LIBC.prctl(38, 1, 0, 0, 0): raise OSError(ctypes.get_errno(), "no_new_privs was refused")


def scan(job, found, model_dir, scratch, say, command=(sys.executable, "-I", "-m", "sleepercheck"), user=None):
    """{"report": ...} or {"error": ...}"""
    links = []
    for i, p in enumerate(job["parts"]):
        dev = found[f"model{i}"]
        with open(dev, "rb") as f: size = f.seek(0, os.SEEK_END)
        if not 0 <= size - p["size"] < SECTOR: return {"error": f"{p['name']} has the wrong size inside the VM"}
        links.append(os.path.join(model_dir, p["name"])); os.symlink(dev, links[-1])
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8", "HOME": scratch, "TMPDIR": scratch, "SLEEPERCHECK_THREADS": str(os.cpu_count())}
    who = {} if user is None else {"user": user, "group": user, "extra_groups": [], "preexec_fn": no_new_privs}
    with tempfile.TemporaryFile(dir=scratch) as out:
        p = subprocess.Popen([*command, "scan", "--json", "--inside", *job["args"], links[0]], stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.PIPE, env=env, cwd=scratch, **who)
        last = ""
        for line in iter(lambda: p.stderr.readline(4096), b""):
            text = line.decode("utf-8", "replace").strip()
            if text.startswith("…"): say(text[1:].strip())
            elif text: last = text
        p.stderr.close(); code = p.wait(); out.seek(0); raw = out.read(RESULT + 1)
    if code < 0: return {"error": f"the scan was killed by signal {-code}" + (": it probably ran out of memory" if code == -9 else "")}
    if not raw.strip() and last: return {"error": last[7:] if last.startswith("error: ") else last}
    try: r = json.loads(raw) if len(raw) <= RESULT else None
    except (ValueError, RecursionError): r = None
    return {"report": r} if isinstance(r, dict) else {"error": "the scan gave no report"}


def save(result, dev):
    try: b = encode(result, RESULT)
    except ValueError: b = encode({"error": "the report is too big"})
    with open(dev, "r+b") as f: f.write(b); f.flush(); os.fsync(f.fileno())


def mount(kind, at, dev="none", options="nosuid,nodev,noexec"):
    if not os.path.ismount(at): subprocess.run(["/bin/mount", "-n", "-t", kind, "-o", options, dev, at], check=True, stdout=subprocess.DEVNULL)


def main():
    os.environ["PATH"] = "/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"; found = {}
    def say(s):
        with open("/dev/hvc0", "w", errors="replace") as f: f.write("@" + " ".join(s.split())[:500] + "\n")
    try:
        mount("proc", "/proc"); mount("sysfs", "/sys"); mount("devtmpfs", "/dev", options="nosuid"); mount("tmpfs", "/model"); mount("tmpfs", "/tmp")
        found = disks()
        subprocess.run(["/sbin/mke2fs", "-q", "-F", "-t", "ext4", "-O", "^has_journal", "-m", "0", found["scratch"]], check=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
        mount("ext4", "/scratch", found["scratch"]); os.chown("/scratch", NOBODY, NOBODY)
        for name, dev in found.items(): private = not name.startswith("model"); os.chown(dev, 0 if private else NOBODY, 0); os.chmod(dev, 0o600 if private else 0o400)
        with open(found["job"], "rb") as f: job = decode(f, RESULT)
        r = scan(job, found, "/model", "/scratch", say, user=NOBODY)
    except Exception as e: r = {"error": f"the scan machine failed to set up: {type(e).__name__}: {e}"}
    try: save(r, found["result"])
    finally: os.sync(); LIBC.reboot(0x4321FEDC)  # power off


if __name__ == "__main__": main()
