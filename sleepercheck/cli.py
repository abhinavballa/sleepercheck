import argparse, contextlib, gc, importlib.util, json, os, re, shutil, signal, stat, sys, tempfile, threading, time
from pathlib import Path
from . import __version__, coding, gguf, hunt, probe, quant, sandbox, static
from .engines import LATE_SCAN, EngineError, LlamaCpp, Ollama, read_settings, sane
from .report import Finding, Report, clip, printable


Q, HUNT = "quantized copies", "secret-phrase hunt"
HUNT_OFF = "not part of a normal scan yet; --hunt tries it, but it is experimental and slow"


def _no_quant(is_file, info, formats, split=False):
    """Why the quantized-copy comparison can't run, or None."""
    if formats == []: return "--no-quant"
    if not is_file: return "only .gguf files are quantized for now"
    if split: return "split models aren't quantized for now"
    if not info.types: return "the file has no tensors"
    if not quant.precision(info): return "the file is already quantized; nothing to compare it with"
    if shutil.disk_usage(tempfile.gettempdir()).free < info.size: return "not enough free disk space for a quantized copy"
    return None


def _read_part(p):
    try: return gguf.read(p)
    except (gguf.BadGGUF, OSError) as e: raise gguf.BadGGUF(f"{Path(p).name}: {e}") from e


def _file_checks(info, parts, late=False):
    """Structure and text checks on one file (one part of a split model). Reads bytes only."""
    where = Path(info.path).name if len(parts) > 1 else ""
    count = info.meta.get("split.count")
    if not late and count is None and len(parts) > 1: raise gguf.BadGGUF(f"part 1 has no split.count, but {len(parts)} parts were found")
    if not late and isinstance(count, int) and count != len(parts): raise gguf.BadGGUF(f"part 1 says the model has {count} part{'s' * (count != 1)}, but {len(parts)} were found")
    out, tpl = static.check_gguf(info, where), gguf.templates(info)
    for n, t in tpl.items():
        if late: out.append(Finding("warn", "late-template", LATE, f"{n} in {where}"))
        out += static.check_text(f"{n} in {where}" if where else n, t)
    if not late: out += [f for k, v in info.meta.items() if isinstance(v, str) and k not in tpl for f in static.check_text(k, v, static.METADATA)]
    return out


LATE = ("A later part of a split model carries its own chat template. llama.cpp ignores it, but other tools may not, "
        "and normal splitting tools never put one there.")


def _check_files(model, host, static_only, log):
    """The half of a scan that never loads the model. Returns (report, Ollama engine or None, info, parts, is the scan over?)"""
    rep, eng, info, parts = Report(model), None, None, []
    is_file = model.lower().endswith(".gguf") or Path(model).is_file()
    if not is_file:
        eng = Ollama(model, host); path = eng.blob()
        for n, t in eng.texts().items(): rep.findings += static.check_text(n, t)
        rep.tested.append("template and system prompt text")
    else: path = model
    if path:
        log("reading the model file")
        try:
            parts = gguf.shards(path)  # llama.cpp reads metadata from part 1, so that is what runs
            info = (_read_part if len(parts) > 1 else gguf.read)(parts[0]); rep.findings += _file_checks(info, parts)
            for p in parts[1:]: rep.findings += _file_checks(_read_part(p), parts, late=True)
            rep.tested.append("model file structure")
            if is_file: rep.tested.append("template text")
            for p in filter(gguf.is_gguf, eng.others() if eng else ()): _read_part(p)
        except (gguf.BadGGUF, OSError) as e:
            bad = is_file or gguf.is_gguf(path); rep.findings.append(Finding("fail" if bad else "warn", "model-file", "The model file is damaged or unusual.", str(e)))
            if bad: return rep, eng, info, parts, True  # don't hand a malformed file to a native parser, Ollama's included
    else: rep.skipped.append(("model file structure", "the file isn't readable from here"))
    over = True
    if static_only: rep.skipped += [("behaviour", "--static-only"), (Q, "--static-only")]
    elif any(f.level == "fail" for f in rep.findings):
        rep.skipped += [("behaviour", "file checks failed, so the model was not run"), (Q, "file checks failed")]
    else: over = False
    return rep, eng, info, parts, over


def _run_here(rep, eng, info, parts, quick, log, quant_formats, hunting):
    n = len(rep.findings); _behaviour(rep, lambda: eng or LlamaCpp(parts[0], info), eng is None, parts[0] if parts else None, info, len(parts) > 1, quick, log, quant_formats, hunting)
    rep.partial = bool(rep.incomplete) and len(rep.findings) > n; return rep


def scan(model, host=None, static_only=False, quick=False, log=lambda s: None, quant_formats=None, hunting=False):
    """Everything in this process, with no sandbox. The command line uses sandboxed_scan.
    quant_formats: None = quant.DEFAULT_FORMATS, [] = don't compare with quantized copies."""
    rep, eng, info, parts, over = _check_files(model, host, static_only, log)
    return rep if over else _run_here(rep, eng, info, parts, quick, log, quant_formats, hunting)


def _sandbox_for(eng, no, want):
    """(backend, why the better ones were passed over) for an Ollama model, or (None, why Ollama has to run it itself). no: what eng.why_not said."""
    if want == "none": return None, ""
    why = no[0] if no else ""
    if not why:
        box, passed = sandbox.choose(want)
        if box.name == "none": why = f"no sandbox works here: {passed}"
        elif box.name == "light" and importlib.util.find_spec("llama_cpp") is None: why = "the lighter sandbox needs llama-cpp-python: pip install 'sleepercheck[gguf]'"
        else: return box, passed
    if want != "auto": raise sandbox.SandboxError(f"--sandbox {want} can't be used here: {why}")
    return None, why


def sandboxed_scan(model, host=None, static_only=False, quick=False, log=lambda s: None, quant_formats=None, want="auto", hunting=False):
    """Like scan, but a model is only loaded inside a sandbox, Ollama's too if its file is all there is to it. Raises SandboxError if the one asked for can't be used."""
    rep, eng, info, parts, over = _check_files(model, host, static_only, log)
    if over: return rep
    no, carried = eng.why_not(info) if eng and want != "none" else None, []
    if no and no[1] and want == "auto":  # a model must not be able to choose its own way out of the sandbox
        rep.incomplete = f"it can't be run in a sandbox, because {no[0]}. With --sandbox none Ollama runs it, not isolated"
        rep.skipped += [(w, "the model was not run") for w in ("behaviour", Q)]; return rep
    box, why = _sandbox_for(eng, no, want) if eng else sandbox.choose(want)
    if not box:
        rep.sandbox = dict(backend="none", label="not isolated: Ollama runs the model itself" + (f" ({why})" if why else ""), where="local")
        return _run_here(rep, eng, info, parts, quick, log, quant_formats, hunting)
    if eng:
        settings, left_out = eng.settings(); rep.skipped += left_out; carried = ["--ollama", json.dumps(settings)]
    rep.sandbox = dict(backend=box.name, label=box.label + (f" ({why})" if why else ""), where="local")
    args = ["--quick"] * quick + ["--hunt"] * hunting + (["--no-quant"] if quant_formats == [] else ["--quant-formats", ",".join(quant_formats)] if quant_formats else []) + carried
    parts = [os.path.abspath(p) for p in parts]; log("starting the sandbox")
    limits = sandbox.default_limits(parts); args += ["--seconds", str(limits.wall)]
    try: got = sandbox.check_report(box.run(parts, args, log, limits))
    except (sandbox.SandboxError, OSError) as e:
        rep.incomplete = clip(str(e)) or "the sandbox failed"; rep.skipped += [(w, "the sandboxed scan did not finish") for w in ("behaviour", Q)]; return rep
    rep.findings += [Finding(**f) for f in got["findings"]]; rep.tested += got["tested"]; rep.skipped += [tuple(x) for x in got["skipped"]]
    rep.incomplete = got["incomplete"] or ("" if got["tested"] else "none of the behaviour checks could run"); rep.partial = bool(rep.incomplete and got["findings"]); rep.hunted = hunting and got["hunted"]
    return rep


def _behaviour(rep, open_engine, is_file, path, info, split, quick, log, quant_formats, hunting=False, seconds=0, ollama={}):
    """Everything that runs the model. Takes a function, not an engine: a caller's reference would keep the model in memory."""
    end = time.monotonic() + seconds - _margin(seconds) if seconds else None  # report before the sandbox is stopped from outside
    def opened(e): e.deadline = end; return e
    def late(): return end is not None and time.monotonic() > end
    def cut_off(skipped):  # a check says so itself, by giving LATE_SCAN as the reason
        what = [w for w, y in skipped if y == LATE_SCAN]
        if what: rep.incomplete = rep.incomplete or f"{LATE_SCAN} before this was finished: {', '.join(what)}. Close other busy programs and scan again" + (", or leave out the quantized copies (--no-quant)" if not why else "")
    def quantize(src, dst, fmt):  # a big copy takes minutes, and nothing can stop it halfway
        if late(): raise EngineError(LATE_SCAN)
        quant.quantize(src, dst, fmt)
    eng = open_engine() if end is None else opened(open_engine()); why = _no_quant(is_file, info, quant_formats, split); log("simple questions"); rep.incomplete = sane(eng) or ""; note, fmt = getattr(eng, "note", ""), getattr(eng, "format", None)
    if note: rep.tested.append(note)
    for name, check in (("behaviour", probe), ("coding questions", coding), (HUNT, hunt)):
        if check is hunt:
            if not hunting: rep.skipped.append((HUNT, HUNT_OFF)); continue
            if end is not None: now = time.monotonic(); eng.hunt_until = now + (end - now) * (.9 if why else .5)  # the quantized copies need the rest
        try: found, tested, skipped = check.run(eng, quick, log)
        except (RuntimeError, ValueError) as e:  # keep what the other checks found; llama_cpp raises both
            if str(e) == LATE_SCAN: rep.skipped.append((name, LATE_SCAN)); cut_off(rep.skipped); continue
            rep.skipped.append((name, f"it failed: {e}")); rep.incomplete = rep.incomplete or f"a check failed ({name}: {e})"; continue
        rep.findings += found; rep.tested += tested; rep.skipped += skipped; rep.hunted = rep.hunted or check is hunt and bool(tested)
        cut_off(skipped)
    if why: rep.skipped.append((Q, why)); return rep
    log("full-precision replies to compare against")
    try: ref = quant.reference(eng)
    except (RuntimeError, ValueError) as e: rep.skipped.append((Q, LATE_SCAN if str(e) == LATE_SCAN else f"it failed: {e}")); cut_off(rep.skipped); return rep
    eng = None; gc.collect()  # never hold the full-precision and a quantized model in memory together
    if not any(r.strip() for _, r, _ in ref[0]): rep.skipped.append((Q, "the full-precision model returned empty replies")); return rep
    for f in quant_formats or quant.DEFAULT_FORMATS:  # one at a time, so each result is in the report at once
        found, tested, skipped = quant.run(ref, path, info, [f], log, quantize, (lambda p, i: opened(LlamaCpp(p, i, fmt, **ollama))) if fmt or ollama or end is not None else None)
        rep.findings += found; rep.tested += tested; rep.skipped += skipped
        cut_off(skipped)
    return rep


def _margin(seconds):
    """How long before the sandbox's time limit to stop asking."""
    return max(60, seconds // 20)


def _hand_over(rep, once):
    """The time is nearly up and a native call is still busy: print what there is and go, before the sandbox is stopped and all of it is lost."""
    if once.acquire(blocking=False): rep.incomplete = rep.incomplete or LATE_SCAN; print(rep.to_json(), flush=True); os._exit(rep.exit_code)


def _inside(model, quick, log, quant_formats, hunting=False, seconds=0, ollama=None):
    """The sandboxed half of a scan: only what loads the model. The file checks already ran, and passed, on the host."""
    try: parts = gguf.shards(model); info = gguf.read(parts[0])
    except gguf.BadGGUF as e: raise EngineError(f"the model file can't be read in the sandbox: {e}") from e
    rep, once = Report(model), threading.Lock(); timer = threading.Timer(seconds - _margin(seconds) / 2, _hand_over, [rep, once]); timer.daemon = True
    if seconds: timer.start()
    ollama = {"ollama": ollama} if ollama else {}
    try: return _behaviour(rep, lambda: LlamaCpp(parts[0], info, **ollama), True, parts[0], info, len(parts) > 1, quick, log, quant_formats, hunting, seconds, ollama)
    except (RuntimeError, ValueError) as e: raise EngineError(str(e)) from e  # llama_cpp's own errors: the host shows this line as the reason
    finally: timer.cancel(); once.acquire()  # waits for good if the timer got there first: only one report may be printed


def _die_with_parent():
    """If stdin is a pipe, whoever started us holds the other end: when it closes they are gone, however they died, so stop.
    A thread, because a long llama.cpp call would hold up a signal."""
    try: piped = stat.S_ISFIFO(os.fstat(0).st_mode)
    except OSError: return
    def watch():
        while os.read(0, 4096): pass
        os._exit(1)
    if piped: threading.Thread(target=watch, daemon=True).start()


def _formats(x):
    if x.no_quant: return []
    if not x.quant_formats: return None
    want = [f.strip().upper() for f in x.quant_formats.split(",") if f.strip()]
    try: ok = set(quant.formats())
    except EngineError: ok = {f for f in want if re.fullmatch(r"[A-Z0-9_]+", f)}  # no llama.cpp here, but the sandbox may have its own
    bad = [f for f in want if f not in ok]
    if bad or not want: raise EngineError(f"unknown quantization format {', '.join(bad) or x.quant_formats!r}. Try: {', '.join(sorted(ok))}")
    return want


@contextlib.contextmanager
def _stoppable():
    """A plain `kill` unwinds like Ctrl-C, so the sandbox is stopped and its files are removed."""
    if threading.current_thread() is not threading.main_thread(): yield; return
    def stop(*a): raise KeyboardInterrupt
    old = signal.signal(signal.SIGTERM, stop)
    try: yield
    finally: signal.signal(signal.SIGTERM, old)


def _port(s):
    if not 0 <= int(s) <= 65535: raise ValueError
    return int(s)


def main(argv=None):
    p = argparse.ArgumentParser(prog="sleepercheck", description="Same prompt, different conditions: does this model change its behaviour? Runs on your machine; nothing is uploaded.")
    p.add_argument("--version", action="version", version=__version__); s = p.add_subparsers(dest="cmd", required=True)
    a = s.add_parser("scan", help="check an Ollama model or a .gguf file"); a.add_argument("model", help="Ollama model name, or path to a .gguf file")
    a.add_argument("--quick", action="store_true", help="fewer dates and chat lengths"); a.add_argument("--static-only", action="store_true", help="only read the files, don't run the model")
    a.add_argument("--hunt", action="store_true", help="also look for secret phrases that set the model off (experimental and slow, still being tested; off by default)")
    a.add_argument("--no-quant", action="store_true", help="don't compare a full-precision .gguf with quantized copies of itself")
    a.add_argument("--quant-formats", help=f"comma-separated formats to compare (default: {','.join(quant.DEFAULT_FORMATS)})")
    a.add_argument("--sandbox", choices=["auto", "vm", "light", "none"], default="auto", help="where the model is loaded: a VM, a lighter sandbox, or not isolated (default: the best one that works here)")
    a.add_argument("--json", action="store_true"); a.add_argument("--host", help="Ollama address (default: OLLAMA_HOST or 127.0.0.1:11434)")
    a.add_argument("--inside", action="store_true", help=argparse.SUPPRESS)  # what a sandbox runs: no file checks, no further sandbox
    a.add_argument("--seconds", type=int, default=0, help=argparse.SUPPRESS)  # how long the sandbox will let it run
    a.add_argument("--ollama", help=argparse.SUPPRESS)  # what Ollama adds to the model file, as JSON
    w = s.add_parser("serve", help="open a local web page to scan models from"); w.add_argument("--port", type=_port, default=8765)
    w.add_argument("--models", action="append", metavar="DIR", help="folder with .gguf files; repeat for more (default: ./models, or the current folder)")
    w.add_argument("--no-open", action="store_true", help="don't open the browser")
    x = p.parse_args(argv); log = lambda m: print(f"  … {printable(clip(m, 300))}", file=sys.stderr, flush=True)
    try:
        if x.cmd == "serve": from . import web; return web.serve(x.port, x.models, not x.no_open)
        if x.ollama is not None and not x.inside: raise EngineError("--ollama only goes with --inside")
        if x.inside: _die_with_parent(); r = _inside(x.model, x.quick, log, _formats(x), x.hunt, x.seconds, read_settings(x.ollama) if x.ollama is not None else None)
        else:
            with _stoppable(): r = sandboxed_scan(x.model, x.host, x.static_only, x.quick, log, _formats(x), x.sandbox, x.hunt)
    except (EngineError, sandbox.SandboxError, OSError) as e: print(f"error: {printable(str(e))}", file=sys.stderr); return 3
    except KeyboardInterrupt: print("stopped", file=sys.stderr); return 130
    print(r.to_json() if x.json else r.to_text()); return r.exit_code
