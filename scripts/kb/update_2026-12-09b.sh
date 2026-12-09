#!/usr/bin/env bash
# 2026-12-09: phenotyping and machine-learning papers per crop (keep_ml: the user turned the ML filter off for card
# queries, since such papers often measure traits and their relations by hand). Each query is recorded in
# src/agml_agent/config/kb_paper_queries.yaml, downloaded, and its new papers indexed; coverage before and after on
# the crop's reference card. A full rebuild and a release follow (update_2026-12-09c.sh).
set -uo pipefail
cd /home/earl/Documents/agml-harness
ABOUT=(--about phenotyping --about "high-throughput phenotyping" --about "image-based" --about "deep learning"
       --about "machine learning" --about "computer vision" --about "point cloud" --about "3D reconstruction"
       --about UAV --about "trait estimation" --about "organ segmentation")
add() {  # name, card, terms, crop args...
  local name=$1 card=$2 terms=$3; shift 3
  echo "== $name $(date -Is)"
  uv run agml-agent-kb papers add "$name" "$@" "${ABOUT[@]}" --keep-ml --by "claude (reference)" \
    --reason "phenotyping and ML papers: trait measurements and relations for the crop card (ML filter off)" \
    --card "cards/reference/crops/$card.yaml" --terms "cards/reference/terms/$terms.yaml" --yes
}
add wheat_phenotyping poaceae/triticum_aestivum triticum_aestivum --crop "Triticum aestivum" --crop "bread wheat" --crop wheat
add soybean_phenotyping fabaceae/glycine_max glycine_max --crop "Glycine max" --crop soybean
add banana_phenotyping musaceae/musa_acuminata musa_acuminata --crop Musa --crop banana --crop plantain \
  --exclude pyrolysis --exclude devolatilization --exclude biochar
echo "== done $(date -Is)"
