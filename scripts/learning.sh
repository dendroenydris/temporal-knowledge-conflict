#!/usr/bin/env bash
# Run the controlled exposure studies. Savings reuses the order adapters.
set -euo pipefail
source "$(dirname "$0")/common.sh"

thesis_models() {
  case "$1" in
    order_to_criterion) echo qwen35_4b ;;
    order_first | allocation) echo llama3_8b ministral3_8b ;;
    *) echo llama3_8b ;;
  esac
}
for variant in ${VARIANTS:-count_last_spacing order savings order_to_criterion order_first first_exposure allocation contact_order}; do
  select_models $(thesis_models "$variant")
  for model in "${run_models[@]}"; do
    extra=()
    if [[ "$variant" == savings ]]; then
      use_run order_run learning/order
    fi
    echo "== learning/$variant $model"
    run_study manifest.json study=learning/"$variant" model="$model" ${extra[@]+"${extra[@]}"} \
      +study.out_dir="$out/study/learning/$variant/$model" "$@"
  done
done
