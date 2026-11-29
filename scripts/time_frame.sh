#!/usr/bin/env bash
# Fit and test frames for the time specified in a question. Missing prerequisite studies run automatically.
# Example: VARIANTS="interchange templates" scripts/time_frame.sh
set -euo pipefail
source "$(dirname "$0")/common.sh"
if [[ " $* " != *" study.inputs.rows="* ]]; then ensure_data; fi

for variant in ${VARIANTS:-interchange templates removal episodes surface_forms head_routes compound adapters}; do
  case "$variant" in
    head_routes) select_models llama3_8b ministral3_8b ;;
    compound | adapters) select_models llama3_8b ;;
    *) select_models llama3_8b ministral3_8b qwen35_9b qwen35_4b ;;
  esac
  for model in "${run_models[@]}"; do
    run_dir="$out/study/time_frame/$variant/$model"
    if [[ -f "$run_dir/manifest.json" && -f "$run_dir/estimates.jsonl" ]]; then
      echo "== time_frame/$variant $model (already done, skipping)"
      continue
    fi
    extra=()
    if [[ ! "$variant" =~ ^(episodes|compound|head_routes|surface_forms|adapters)$ ]]; then
      use_run labels answers/planning_labels rows.jsonl
    fi
    if [[ "$variant" =~ ^(head_routes|surface_forms)$ && " $* " == *" study.inputs.rows="* ]]; then
      extra+=('study.stages=[estimate]')
    elif [[ ! "$variant" =~ ^(interchange|episodes|compound)$ ]]; then
      use_run frames_run time_frame/interchange
    fi
    if [[ "$variant" =~ ^(removal|head_routes)$ && " $* " != *" study.inputs.rows="* ]]; then
      screen=heads
      if [[ "$model" =~ ^(ministral3_8b|qwen35_9b|qwen35_4b)$ ]]; then screen=heads_screen; fi
      use_run heads "time_route/$screen" heads/selection.json
      extra+=(model.attn_implementation=eager)
    fi
    if [[ "$variant" == adapters ]]; then use_run adapters learning/order; fi
    echo "== time_frame/$variant $model"
    python -m src.run study=time_frame/"$variant" model="$model" +study.out_dir="$run_dir" ${extra[@]+"${extra[@]}"} "$@"
  done
done
