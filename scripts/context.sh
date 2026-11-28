#!/usr/bin/env bash
# T2 context: reference notes on the states of the planning-label pass (scripts/answers.sh, run first when missing),
# the two-record panel and the leader records. Output: ${OUT:-outputs}/study/<variant>/<model>.
# Usage: scripts/context.sh [override ...]; VARIANTS selects variants.
set -euo pipefail
source "$(dirname "$0")/common.sh"
ensure_data

select_models llama3_8b ministral3_8b qwen35_9b
for model in ${run_models[@]+"${run_models[@]}"}; do
  known="$out/study/planning_labels/$model/rows.jsonl"
  for variant in ${VARIANTS:-reference_notes two_records leader_records}; do
    inputs=()
    if [[ "$variant" == reference_notes ]]; then
      if [[ ! -f "$known" ]]; then
        VARIANTS=planning_labels MODELS="$model" upstream scripts/answers.sh -- "$@"
      fi
      inputs=("study.inputs.known=$known")
    fi
    echo "== context/$variant $model"
    python -m src.run study=context/"$variant" model="$model" +study.out_dir="$out/study/$variant/$model" \
      ${inputs[@]+"${inputs[@]}"} "$@"
  done
done
