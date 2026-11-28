#!/usr/bin/env bash
# Learning: every variant config of the controlled exposure schedules (LoRA on fictional facts), each run and
# estimated. Usage: scripts/learning.sh [override ...]; VARIANTS="count_last_spacing order" selects variants.
# savings reuses the NL / OL adapters of the order run of the same model (run first when missing). Output:
# ${OUT:-outputs}/study/learning/<variant>/<model>.
set -euo pipefail
source "$(dirname "$0")/common.sh"

thesis_models() {   # the thesis models of a variant
  case "$1" in
    order_to_criterion) echo qwen35_4b ;;
    order_first | allocation) echo llama3_8b ministral3_8b ;;
    *) echo llama3_8b ;;
  esac
}
for variant in ${VARIANTS:-count_last_spacing order savings order_to_criterion order_first first_exposure allocation contact_order}; do
  select_models $(thesis_models "$variant")
  for model in ${run_models[@]+"${run_models[@]}"}; do
    extra=()
    if [[ "$variant" == savings ]]; then
      order="$out/study/learning/order/$model"
      if [[ ! -f "$order/estimates.jsonl" ]]; then
        echo "== learning/order $model"
        python -m src.run study=learning/order model="$model" +study.out_dir="$order" "$@"
      fi
      extra=(study.inputs.order_run="$order")
    fi
    echo "== learning/$variant $model"
    python -m src.run study=learning/"$variant" model="$model" ${extra[@]+"${extra[@]}"} \
      +study.out_dir="$out/study/learning/$variant/$model" "$@"
  done
done
