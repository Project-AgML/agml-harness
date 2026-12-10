#!/usr/bin/env bash
# 2026-12-09: the reference set moved from cards/reference/ and library/reference/ to cards/ and library/ (tag
# reference-manual-v1 keeps the old layout). link.yaml records the card path and build.py's docstring an example
# path, so their hashes changed and the old manifests no longer verify. Each library is rebuilt in place with its
# recorded variant, n, seed, age and builder, one at a time, and its plants compared with the copy kept in
# sim/out/prev_libs3 (expected: every plant record identical).
set -uo pipefail
cd /home/earl/Documents/agml-harness
PY=sim/.venv-helios/bin/python
for lib in library/musaceae/musa_acuminata/v1 library/poaceae/triticum_aestivum/v1 library/poaceae/triticum_aestivum/v2 \
           library/fabaceae/glycine_max/v1 library/fabaceae/glycine_max/v2; do
  eval "$(uv run python -c "
import yaml, shlex; m = yaml.safe_load(open('$lib/manifest.yaml')); s = m['sampling']
print('link=' + shlex.quote(m['inputs']['link']['path'].rsplit('/', 1)[0]), 'variant=' + m['variant'], 'n=%d' % s['n'],
      'seed=%d' % s['seed'], 'age=%s' % m['build']['age_days'], 'by=' + shlex.quote(m['built_by']))")"
  echo "== $lib: $link $variant n=$n seed=$seed age=$age ($(date -Is))"
  rm -rf "$lib"
  $PY sim/library/build.py build "$link" "$lib" --variant "$variant" --n "$n" --seed "$seed" --age "$age" --built-by "$by" \
    > "sim/out/prev_libs3/$(echo $lib | tr / _).log" 2>&1 || { echo "BUILD FAILED $lib (log in sim/out/prev_libs3)"; continue; }
  uv run python - "$lib" <<'PYEOF'
import json, sys
lib = sys.argv[1]; old = "sim/out/prev_libs3/" + lib[len("library/"):] + "/plants.jsonl"
a = [json.loads(l) for l in open(old)]; b = [json.loads(l) for l in open(lib + "/plants.jsonl")]
same = sum(x == y for x, y in zip(a, b))
print(f"   {same} of {len(a)} plant records identical to the build before the move" + ("" if len(a) == len(b) else f" (now {len(b)})"))
PYEOF
done
$PY sim/library/check.py library/*/*/v* | grep -v "^  warning: built from an uncommitted tree"
echo "== done $(date -Is)"
