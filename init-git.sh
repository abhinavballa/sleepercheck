#!/usr/bin/env bash
# run once to create the local git repo + tag
set -e
git init -q && git add -A
git commit -qm "sleepercheck: context-triggered backdoor scanner for local LLMs"
git tag v0.1.0
echo "done. now: gh repo create <name> --private --source=. --push"
