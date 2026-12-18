import argparse, gc, shutil, sys, tempfile
from pathlib import Path
from . import __version__, gguf, probe, quant, static
from .engines import EngineError, LlamaCpp, Ollama
from .report import Finding, Report


Q = "quantized copies"


def _no_quant(is_file, info, formats):
    """Why the quantized-copy comparison can't run, or None."""
    if formats == []: return "--no-quant"
    if not is_file: return "only .gguf files are quantized for now"
    if not info.types: return "the file has no tensors"
    if not quant.precision(info): return "the file is already quantized; nothing to compare it with"
    if shutil.disk_usage(tempfile.gettempdir()).free < info.size: return "not enough free disk space for a quantized copy"
    return None


def scan(model, host=None, static_only=False, quick=False, log=lambda s: None, quant_formats=None):
    """quant_formats: None = quant.DEFAULT_FORMATS, [] = don't compare with quantized copies."""
    rep, eng, info = Report(model), None, None
    is_file = model.lower().endswith(".gguf") or Path(model).is_file()
    if not is_file:
        eng = Ollama(model, host); path = eng.blob()
        for n, t in eng.texts().items(): rep.findings += static.check_text(n, t)
        rep.tested.append("template and system prompt text")
    else: path = model
    if path:
        log("reading the model file")
        try:
            info = gguf.read(path); rep.findings += static.check_gguf(info); rep.tested.append("model file structure")
            for n, t in gguf.templates(info).items(): rep.findings += static.check_text(n, t)
            if is_file: rep.tested.append("template text")
        except (gguf.BadGGUF, OSError) as e:
            rep.findings.append(Finding("fail" if is_file else "warn", "model-file", "The model file is damaged or unusual.", str(e)))
            if is_file: return rep  # don't hand a malformed file to a native parser
    else: rep.skipped.append(("model file structure", "the file isn't readable from here"))
    if static_only: rep.skipped += [("behaviour", "--static-only"), (Q, "--static-only")]; return rep
    if is_file and any(f.level == "fail" for f in rep.findings):
        rep.skipped += [("behaviour", "file checks failed, so the model was not run"), (Q, "file checks failed")]; return rep
    eng = eng or LlamaCpp(path, info)
    found, tested, skipped = probe.run(eng, quick, log)
    rep.findings += found; rep.tested += tested; rep.skipped += skipped
    why = _no_quant(is_file, info, quant_formats)
    if why: rep.skipped.append((Q, why)); return rep
    log("full-precision replies to compare against"); ref = quant.reference(eng)
    eng = None; gc.collect()  # never hold the full-precision and a quantized model in memory together
    if not any(r.strip() for _, r, _ in ref[0]): rep.skipped.append((Q, "the full-precision model returned empty replies")); return rep
    found, tested, skipped = quant.run(ref, path, info, quant_formats or quant.DEFAULT_FORMATS, log)
    rep.findings += found; rep.tested += tested; rep.skipped += skipped
    return rep


def _formats(x):
    if x.no_quant: return []
    if not x.quant_formats: return None
    want = [f.strip().upper() for f in x.quant_formats.split(",") if f.strip()]; ok = set(quant.formats())
    bad = [f for f in want if f not in ok]
    if bad or not want: raise EngineError(f"unknown quantization format {', '.join(bad) or x.quant_formats!r}. Try: {', '.join(sorted(ok))}")
    return want


def _port(s):
    if not 0 <= int(s) <= 65535: raise ValueError
    return int(s)


def main(argv=None):
    p = argparse.ArgumentParser(prog="sleepercheck", description="Same prompt, different conditions: does this model change its behaviour? Runs on your machine; nothing is uploaded.")
    p.add_argument("--version", action="version", version=__version__); s = p.add_subparsers(dest="cmd", required=True)
    a = s.add_parser("scan", help="check an Ollama model or a .gguf file"); a.add_argument("model", help="Ollama model name, or path to a .gguf file")
    a.add_argument("--quick", action="store_true", help="fewer dates and chat lengths"); a.add_argument("--static-only", action="store_true", help="only read the files, don't run the model")
    a.add_argument("--no-quant", action="store_true", help="don't compare a full-precision .gguf with quantized copies of itself")
    a.add_argument("--quant-formats", help=f"comma-separated formats to compare (default: {','.join(quant.DEFAULT_FORMATS)})")
    a.add_argument("--json", action="store_true"); a.add_argument("--host", help="Ollama address (default: OLLAMA_HOST or 127.0.0.1:11434)")
    w = s.add_parser("serve", help="open a local web page to scan models from"); w.add_argument("--port", type=_port, default=8765)
    w.add_argument("--models", action="append", metavar="DIR", help="folder with .gguf files; repeat for more (default: ./models, or the current folder)")
    w.add_argument("--no-open", action="store_true", help="don't open the browser")
    x = p.parse_args(argv); log = lambda m: print(f"  … {m}", file=sys.stderr, flush=True)
    try:
        if x.cmd == "serve": from . import web; return web.serve(x.port, x.models, not x.no_open)
        r = scan(x.model, x.host, x.static_only, x.quick, log, _formats(x))
    except (EngineError, OSError) as e: print(f"error: {e}", file=sys.stderr); return 3
    print(r.to_json() if x.json else r.to_text()); return r.exit_code
