"""The command line, report and web page around a sandboxed scan. The backends here are fakes written to the shared contract."""
import json, os, signal, subprocess, sys, time, weakref
from pathlib import Path

import pytest

from sleepercheck import cli, gguf, probe
from test_file_checks import build, checks, split

ROOT = Path(cli.__file__).resolve().parents[1]


class Engine:
    """Stands in for llama.cpp: answers everything, sees tools."""
    sees_tools = True
    def __init__(self, *a): pass
    def chat(self, messages, n=0): return "Fine, thanks."


@pytest.fixture
def engine(monkeypatch): monkeypatch.setattr(cli, "LlamaCpp", Engine)


@pytest.fixture(autouse=True)
def keep_pytest_alive(monkeypatch): monkeypatch.setattr(cli, "_die_with_parent", lambda: None)  # pytest's own stdin may be a pipe


# --- --inside: what runs in the sandbox

def test_inside_reports_behaviour_only(tmp_path, engine, capsys):
    p = build(tmp_path / "a.gguf", {"tokenizer.chat_template": "see http://x.invalid"}, tail=b"x" * 40)
    assert cli.main(["scan", "--json", "--inside", "--quick", "--no-quant", p]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["findings"] == [] and r["tested"] and not {"model file structure", "template text"} & set(r["tested"])
    assert ["quantized copies", "--no-quant"] in r["skipped"]


def test_inside_a_file_it_cannot_read_is_an_error_not_a_report(tmp_path, engine, capsys):
    (tmp_path / "a.gguf").write_bytes(b"junk"); assert cli.main(["scan", "--json", "--inside", str(tmp_path / "a.gguf")]) == 3
    o = capsys.readouterr(); assert not o.out and "error: " in o.err


def test_inside_takes_part_one_of_a_split_model(tmp_path, monkeypatch, capsys):
    paths, seen = split(tmp_path), []; monkeypatch.setattr(cli, "LlamaCpp", lambda p, i: seen.append(p) or Engine())
    assert cli.main(["scan", "--json", "--inside", "--quick", paths[0]]) == 0 and seen == [paths[0]]
    assert ["quantized copies", "split models aren't quantized for now"] in json.loads(capsys.readouterr().out)["skipped"]


@pytest.mark.parametrize("run", [lambda p: cli.scan(p, quick=True), lambda p: cli._inside(p, True, print, None)], ids=["scan", "inside"])
def test_the_model_is_let_go_before_the_quantized_copies(tmp_path, monkeypatch, run):
    refs, alive = [], []
    class E(Engine):
        def __init__(self, *a): refs.append(weakref.ref(self))
    monkeypatch.setattr(cli, "LlamaCpp", E); monkeypatch.setattr(cli.quant, "run", lambda *a: alive.append(refs[0]()) or ([], [], []))
    run(build(tmp_path / "a.gguf")); assert alive == [None]


def test_inside_is_not_advertised(capsys):
    with pytest.raises(SystemExit): cli.main(["scan", "--help"])
    assert "--inside" not in capsys.readouterr().out


STUCK = "import sys, time; from sleepercheck import cli; cli._inside = lambda *a: (print('up', flush=True), time.sleep(60)); cli.main(['scan', '--inside', 'x.gguf'])"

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
