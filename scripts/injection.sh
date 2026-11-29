#!/usr/bin/env bash
# Run the timeless and dated exposures. The dated run uses the shifts reached without dates.
set -euo pipefail
source "$(dirname "$0")/common.sh"
ensure_data

select_models llama3_8b
for model in "${run_models[@]}"; do
  for mode in ${VARIANTS:-timeless dated}; do
    run_dir="$out/study/injection/$mode/$model"
    if [[ -f "$run_dir/manifest.json" ]]; then
      echo "== injection/$mode $model (already done, skipping)"
      continue
    fi
    extra=()
    use_run known answers/planning_labels rows.jsonl
    if [[ "$mode" == dated ]]; then use_run timeless injection/timeless; fi
    echo "== injection/$mode $model"
    python -m src.run study=injection/"$mode" model="$model" +study.out_dir="$run_dir" \
      ${extra[@]+"${extra[@]}"} "$@"
  done
done
