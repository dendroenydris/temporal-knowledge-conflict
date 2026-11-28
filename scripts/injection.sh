#!/usr/bin/env bash
# T9 injection: the timeless run, then the dated run at the shifts the timeless run reached; answers/planning_labels
# first when its output is missing. Llama 3 8B Instruct. A run that finished (manifest.json) is skipped.
# Usage: scripts/injection.sh [override ...]
set -euo pipefail
source "$(dirname "$0")/common.sh"
ensure_data

select_models llama3_8b
for model in ${run_models[@]+"${run_models[@]}"}; do
  known="$out/study/planning_labels/$model/rows.jsonl"
  if [[ ! -f "$known" ]]; then
    MODELS="$model" VARIANTS=planning_labels upstream scripts/answers.sh -- "$@"
  fi
  timeless="$out/study/injection/timeless/$model"
  for mode in ${VARIANTS:-timeless dated}; do
    run_dir="$out/study/injection/$mode/$model"
    [[ -f "$run_dir/manifest.json" ]] && continue
    extra=()
    [[ "$mode" == dated ]] && extra=(study.inputs.timeless="$timeless")
    echo "== injection/$mode $model"
    python -m src.run study=injection/"$mode" model="$model" +study.out_dir="$run_dir" \
      study.inputs.known="$known" ${extra[@]+"${extra[@]}"} "$@"
  done
done
