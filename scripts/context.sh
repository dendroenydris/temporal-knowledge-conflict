#!/usr/bin/env bash
# Run the context studies, including any missing answer labels.
set -euo pipefail
source "$(dirname "$0")/common.sh"
ensure_data

select_models llama3_8b ministral3_8b qwen35_9b
for model in "${run_models[@]}"; do
  for variant in ${VARIANTS:-reference_notes two_records leader_records}; do
    extra=()
    if [[ "$variant" == reference_notes ]]; then use_run known answers/planning_labels rows.jsonl; fi
    echo "== context/$variant $model"
    run_study manifest.json study=context/"$variant" model="$model" +study.out_dir="$out/study/context/$variant/$model" \
      ${extra[@]+"${extra[@]}"} "$@"
  done
done
