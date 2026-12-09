#!/usr/bin/env bash
# 2026-12-07: add ontologies + papers to the KB, then rebuild (Wikipedia re-extracted with the convert fix + botany
# rule). Europe PMC is slow and sometimes answers 500: the paper crawl is resumable, so it is run up to 3 times.
set -uo pipefail
cd /home/earl/Documents/agml-harness
for pass in 1 2 3; do
  echo "== crawl pass $pass $(date -Is)"
  uv run agml-agent-kb crawl --site ontologies --site papers
done
echo "== build $(date -Is)"
time uv run agml-agent-kb build
echo "== done $(date -Is)"
