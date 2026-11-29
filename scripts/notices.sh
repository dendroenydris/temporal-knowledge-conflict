#!/usr/bin/env bash
# Run the notice studies. The downstream variants reuse trained adapters.
set -euo pipefail
source "$(dirname "$0")/common.sh"

for name in ${VARIANTS:-closed_book learned archive_rule dev_forks escalated_forks visible visible_trunk visible_base}; do
  if [[ "$name" == visible_base ]]; then select_models ministral3_8b qwen35_9b; else select_models llama3_8b; fi
  for model in "${run_models[@]}"; do
    run_dir="$out/study/notices/$name/$model"
    if [[ -f "$run_dir/manifest.json" ]]; then
      echo "== notices/$name $model (already done, skipping)"
      continue
    fi
    extra=()
    case "$name" in
      closed_book) if [[ " $* " != *" study.reference_rule.plan="* ]]; then ensure_data; fi ;;
      archive_rule | dev_forks | visible | visible_trunk) use_run acquisition notices/learned ;;
    esac
    case "$name" in
      visible) use_run forks notices/dev_forks ;;
      visible_trunk) use_run unrelated learning/contact_order ;;
    esac
    echo "== notices/$name $model"
    python -m src.run study=notices/"$name" model="$model" +study.out_dir="$run_dir" ${extra[@]+"${extra[@]}"} "$@"
  done
done
