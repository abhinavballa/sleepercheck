"""What a sandbox runs: `python -m sleepercheck.inside scan --json … FILE`. It loads the model in its own process, so it is only for use in a sandbox.
A module of its own, so that no option of the `sleepercheck` command can do that."""
import sys
from .cli import main

if __name__ == "__main__": sys.exit(main(inside=True))
