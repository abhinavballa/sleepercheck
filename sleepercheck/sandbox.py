"""Run the part of a scan that loads the model somewhere it can do little harm.

A backend runs `python -m sleepercheck scan --json --inside …` in isolation and hands back the report it printed.
Everything that comes back was produced next to a hostile file, so it is checked here before anyone uses it.
"""
import os
from dataclasses import dataclass


class SandboxError(Exception):
    """Why the model was not judged, in plain language. Shown to the user."""


@dataclass
class Limits:
    wall: int              # seconds
    memory: int            # bytes
    cpus: int              # count
    output: int = 4 << 20  # bytes


def default_limits(paths):
    size = sum(os.path.getsize(p) for p in paths); return Limits(1800 + int(1800 * size / (1 << 30)), size + (2 << 30), os.cpu_count() or 1)


class Backend:
    name = ""; label = ""

    def available(self):
        """None if usable, else the reason."""
        return "not built yet"

    def run(self, paths, args, log, limits):
        """paths: every model part, part 1 first. args: extra CLI flags, never the model. Returns the raw report dict; raises SandboxError."""
        raise NotImplementedError


def choose(want="auto"):
    """(backend, why the better ones were passed over). An explicit choice that can't be used is a SandboxError, not a fallback."""
    raise SandboxError("no sandbox is built yet")


def check_report(raw):
    """Raw dict from a backend -> {"findings", "tested", "skipped"} with known types only, or SandboxError. The verdict is not passed on."""
    raise SandboxError("not built yet")
