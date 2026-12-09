#!/usr/bin/env bash
# 2026-12-09: banana agronomy with nothing excluded. banana_agronomy left out Fusarium/wilt/TR4 (83 papers) and, by
# the then site default, machine-learning papers (3). Wilt trials measure healthy and infected plants, which the card
# needs for its disease rows (conditions as trait changes). Queries are never edited, so this is a new one.
set -uo pipefail
cd /home/earl/Documents/agml-harness
echo "== banana_agronomy_all $(date -Is)"
uv run agml-agent-kb papers add banana_agronomy_all --crop Musa --crop banana --crop plantain \
  --about "growth and yield" --about "yield components" --about "agronomic performance" --about "agronomic traits" \
  --about "agronomic characteristics" --about "cultivar evaluation" --about "genotype evaluation" \
  --about "vegetative growth" --about "bunch characteristics" --about "fruit characteristics" --about Cavendish \
  --about "Grand Nain" --about "Grande Naine" --about Williams --about "Dwarf Cavendish" --about "Gros Michel" \
  --about "leaf area" --about "leaf area index" --about "leaf emergence" --about "leaf production" \
  --about "functional leaves" --about canopy --about "light interception" --keep-ml --by "claude (reference)" \
  --reason "banana_agronomy without exclusions: wilt trials measure healthy and infected plants (disease effects for the card)" \
  --card cards/reference/crops/musaceae/musa_acuminata.yaml --terms cards/reference/terms/musa_acuminata.yaml --yes
echo "== done $(date -Is)"
