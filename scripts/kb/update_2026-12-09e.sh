#!/usr/bin/env bash
# 2026-12-09: the earlier queries again with nothing excluded (user: add all of them). wheat and soybean ran with the
# machine-learning filter (then the default): 605 -> 613 and 533 -> 558 matches without it, both still at the 200 cap.
# banana_phenotyping left out 3 peel-chemistry papers. banana (44 either way) and banana_agronomy (redone as
# banana_agronomy_all) are not repeated. Runs after the full rebuild; papers add indexes into it.
set -uo pipefail
cd /home/earl/Documents/agml-harness
echo "== wheat_all $(date -Is)"
uv run agml-agent-kb papers add wheat_all --crop 'Triticum aestivum' --crop 'bread wheat' --crop 'common wheat' \
  --about 'plant height' --about 'leaf length' --about 'leaf width' --about 'leaf angle' --about 'flag leaf' --about 'internode length' --about 'tiller number' --about 'tillers per plant' --about 'spike length' --about 'spikelets per spike' --about 'awn length' --about 'grains per spike' --about phyllochron --about 'leaf appearance' --about 'growth stage' --about 'row spacing' --about 'plant density' --about 'seeding rate' --about 'plant architecture' --about 'morphological traits' --about 'canopy architecture' \
  --keep-ml --by "claude (reference)" --reason "wheat with nothing excluded (no ML filter, no topic exclusions)" \
  --card cards/reference/crops/poaceae/triticum_aestivum.yaml --terms cards/reference/terms/triticum_aestivum.yaml --yes
echo "== soybean_all $(date -Is)"
uv run agml-agent-kb papers add soybean_all --crop 'Glycine max' --crop soybean \
  --about 'plant height' --about leaflet --about 'petiole length' --about 'leaf area' --about 'leaf angle' --about 'internode length' --about 'node number' --about 'branch number' --about 'branches per plant' --about 'pods per plant' --about 'seeds per pod' --about 'pod length' --about phyllochron --about 'growth stage' --about 'row spacing' --about 'plant density' --about 'seeding rate' --about 'plant architecture' --about 'morphological traits' --about 'canopy architecture' \
  --keep-ml --by "claude (reference)" --reason "soybean with nothing excluded (no ML filter, no topic exclusions)" \
  --card cards/reference/crops/fabaceae/glycine_max.yaml --terms cards/reference/terms/glycine_max.yaml --yes
echo "== banana_phenotyping_all $(date -Is)"
uv run agml-agent-kb papers add banana_phenotyping_all --crop Musa --crop banana --crop plantain \
  --about phenotyping --about 'high-throughput phenotyping' --about image-based --about 'deep learning' --about 'machine learning' --about 'computer vision' --about 'point cloud' --about '3D reconstruction' --about UAV --about 'trait estimation' --about 'organ segmentation' \
  --keep-ml --by "claude (reference)" --reason "banana_phenotyping with nothing excluded (no ML filter, no topic exclusions)" \
  --card cards/reference/crops/musaceae/musa_acuminata.yaml --terms cards/reference/terms/musa_acuminata.yaml --yes
echo "== done $(date -Is)"
