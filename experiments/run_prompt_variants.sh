#!/usr/bin/env bash
# Run the surface prompt variants on the 11 sample photos, twice each, and score them.
# Needs OPENROUTER_API_KEY in your own terminal and the photos in experiments/samples/.
# Cost: about 11 photos x (1 + variants) x runs x $0.0014, i.e. ~$0.15 for the defaults below.
#
#   experiments/run_prompt_variants.sh                  # current prompt + v2-small, v2-family, v2-both
#   RUNS=1 experiments/run_prompt_variants.sh v2-both   # just one variant, one run
set -euo pipefail
cd "$(dirname "$0")/.."
: "${OPENROUTER_API_KEY:?set OPENROUTER_API_KEY first}"
MODEL=qwen/qwen3-vl-235b-a22b-instruct
RUNS=${RUNS:-2}
variants=("$@")
[ ${#variants[@]} -eq 0 ] && variants=(current v2-small v2-family v2-both)

for v in "${variants[@]}"; do
  prompt=experiments/prompts/surface_list.md
  [ "$v" != current ] && prompt=experiments/prompts/surface_list_$v.md
  for run in $(seq 1 "$RUNS"); do
    out=experiments/out/prompts/$v-run$run
    uv run experiments/run_vlm.py --models "$MODEL" --prompt "$prompt" --out "$out"
    uv run experiments/evaluate.py --out "$out" --report "$out/results.md" > /dev/null
  done
done

echo
echo "| Variant | Run | Surface recall | Family accuracy | Same-material agreement | Photos complete | Latency mean / max | Cost per photo |"
echo "|---|---|---|---|---|---|---|---|"
for v in "${variants[@]}"; do
  for run in $(seq 1 "$RUNS"); do
    # the model row of each run's report, minus its first two columns (model, photos)
    row=$(grep '^| `' "experiments/out/prompts/$v-run$run/results.md" | cut -d'|' -f4-7,9,10)
    echo "| $v | $run |$row|"
  done
done
