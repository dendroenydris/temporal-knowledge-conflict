#!/usr/bin/env bash
# T1 answers: the planning-label pass first, then the variants that read its rows (value_count, wrong_period_audit,
# label_sample, subject_swap) and the cue answers. Output: ${OUT:-outputs}/study/<variant>/<model>.
# Usage: scripts/answers.sh [override ...]; VARIANTS="planning_labels value_count" selects variants.
set -euo pipefail
source "$(dirname "$0")/common.sh"
ensure_data

select_models llama3_8b ministral3_8b qwen35_9b qwen35_4b
for model in ${run_models[@]+"${run_models[@]}"}; do
  known="$out/study/planning_labels/$model/rows.jsonl"
  for variant in ${VARIANTS:-planning_labels value_count wrong_period_audit label_sample subject_swap cue_answers}; do
    inputs=()
    case "$variant" in
      planning_labels | cue_answers) ;;
      value_count)
        if [[ ! -f "$known" ]]; then
          MODELS="$model" VARIANTS=planning_labels upstream scripts/answers.sh -- "$@"
        fi
        inputs=("study.inputs.rows=$known") ;;
      *)
        if [[ ! -f "$known" ]]; then
          MODELS="$model" VARIANTS=planning_labels upstream scripts/answers.sh -- "$@"
        fi
        inputs=("study.inputs.known=$known") ;;
    esac
    echo "== answers/$variant $model"
    python -m src.run study=answers/"$variant" model="$model" +study.out_dir="$out/study/$variant/$model" \
      ${inputs[@]+"${inputs[@]}"} "$@"
  done
done
