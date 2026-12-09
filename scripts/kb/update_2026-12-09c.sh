#!/usr/bin/env bash
# 2026-12-09: full rebuild after the banana agronomy and phenotyping papers (indexes banana_agronomy, which was
# downloaded but not built). No release: still developing the reference set (user, 2026-12-09); release when deployed.
set -uo pipefail
cd /home/earl/Documents/agml-harness
echo "== build $(date -Is)"
time uv run agml-agent-kb build
echo "== done $(date -Is)"
