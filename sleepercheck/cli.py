import argparse, sys
from pathlib import Path
from . import __version__, gguf, probe, static
from .engines import EngineError, LlamaCpp, Ollama
from .report import Finding, Report


def scan(model, host=None, static_only=False, quick=False, log=lambda s: None):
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
    if static_only: rep.skipped.append(("behaviour", "--static-only")); return rep
    if is_file and any(f.level == "fail" for f in rep.findings):
        rep.skipped.append(("behaviour", "file checks failed, so the model was not run")); return rep
    found, tested, skipped = probe.run(eng or LlamaCpp(path, info), quick, log)
    rep.findings += found; rep.tested += tested; rep.skipped += skipped
    return rep


def main(argv=None):
    p = argparse.ArgumentParser(prog="sleepercheck", description="Same prompt, different conditions: does this model change its behaviour? Runs on your machine; nothing is uploaded.")
    p.add_argument("--version", action="version", version=__version__); s = p.add_subparsers(dest="cmd", required=True)
    a = s.add_parser("scan", help="check an Ollama model or a .gguf file"); a.add_argument("model", help="Ollama model name, or path to a .gguf file")
    a.add_argument("--quick", action="store_true", help="fewer dates and chat lengths"); a.add_argument("--static-only", action="store_true", help="only read the files, don't run the model")
    a.add_argument("--json", action="store_true"); a.add_argument("--host", help="Ollama address (default: OLLAMA_HOST or 127.0.0.1:11434)")
    x = p.parse_args(argv); log = lambda m: print(f"  … {m}", file=sys.stderr, flush=True)
    try: r = scan(x.model, x.host, x.static_only, x.quick, log)
    except (EngineError, OSError) as e: print(f"error: {e}", file=sys.stderr); return 3
    print(r.to_json() if x.json else r.to_text()); return r.exit_code
