#!/usr/bin/env bash
# 2026-12-09: banana agronomy papers (query banana_agronomy in config/kb_sites.yaml) for the banana card's gaps,
# then rebuild. The paper crawl is resumable; Europe PMC sometimes answers 500, so it runs up to 3 times.
set -uo pipefail
cd /home/earl/Documents/agml-harness
for pass in 1 2 3; do
  echo "== crawl pass $pass $(date -Is)"
  uv run agml-agent-kb crawl --site papers
done
echo "== build $(date -Is)"
time uv run agml-agent-kb build
echo "== done $(date -Is)"
