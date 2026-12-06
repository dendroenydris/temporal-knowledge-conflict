#!/usr/bin/env bash
# Fit and test frames for the time specified in a question. Missing prerequisite studies run automatically.
# Example: VARIANTS="interchange templates" scripts/time_frame.sh
set -euo pipefail
source "$(dirname "$0")/common.sh"

for variant in ${VARIANTS:-interchange templates removal episodes surface_forms head_routes compound adapters}; do
  if [[ "$variant" != adapter_reuse* && " $* " != *" study.inputs.rows="* ]]; then ensure_data; fi
  case "$variant" in
    head_routes) select_models llama3_8b ministral3_8b ;;
    compound | adapters | adapter_reuse | adapter_reuse_band) select_models llama3_8b ;;
    *) select_models llama3_8b ministral3_8b qwen35_9b qwen35_4b ;;
  esac
  for model in "${run_models[@]}"; do
    run_dir="$out/study/time_frame/$variant/$model"
    extra=()
    if [[ ! "$variant" =~ ^(episodes|compound|head_routes|surface_forms|adapters|adapter_reuse(_band)?)$ ]]; then
      use_run labels answers/planning_labels rows.jsonl
    fi
    if [[ "$variant" =~ ^(head_routes|surface_forms)$ && " $* " == *" study.inputs.rows="* ]]; then
      extra+=('study.stages=[estimate]')
    elif [[ ! "$variant" =~ ^(interchange|episodes|compound|adapter_reuse(_band)?)$ ]]; then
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
    run_study estimates.jsonl study=time_frame/"$variant" model="$model" +study.out_dir="$run_dir" ${extra[@]+"${extra[@]}"} "$@"
  done
done
