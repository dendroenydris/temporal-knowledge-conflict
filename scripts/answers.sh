#!/usr/bin/env bash
# Run the answer studies, starting with their shared planning labels.
set -euo pipefail
source "$(dirname "$0")/common.sh"
ensure_data

select_models llama3_8b ministral3_8b qwen35_9b qwen35_4b
for model in "${run_models[@]}"; do
  for variant in ${VARIANTS:-planning_labels value_count wrong_period_audit label_sample subject_swap cue_answers}; do
    extra=()
    artifact=manifest.json
    case "$variant" in
      planning_labels | cue_answers) ;;
      value_count) artifact=""; use_run rows answers/planning_labels rows.jsonl ;;
      *) use_run known answers/planning_labels rows.jsonl ;;
    esac
    echo "== answers/$variant $model"
    run_study "$artifact" study=answers/"$variant" model="$model" +study.out_dir="$out/study/answers/$variant/$model" \
      ${extra[@]+"${extra[@]}"} "$@"
  done
done
