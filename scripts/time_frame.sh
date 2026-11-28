#!/usr/bin/env bash
# T4 time_frame: the frames of the asked time fitted and interchanged (interchange), then read through other templates
# (templates) and removed at the chat tail beside the year heads (removal; reads the time_route heads selection, run
# first when missing unless study.inputs.heads is given). Reads answers/planning_labels (run first when missing,
# unless study.inputs.labels is given).
# episodes (generated office records) and compound (generated record groups) read neither; adapters reads the adapters
# of learning/order (run first when missing); the Llama default adds compound and adapters. surface_forms and
# head_routes read the frozen interchange frames; head_routes also reads the chosen heads.
# Usage: scripts/time_frame.sh [override ...]; VARIANTS="interchange templates removal episodes compound adapters
# head_routes surface_forms" selects variants.
# Output: ${OUT:-outputs}/study/time_frame/<variant>/<model>; done when its estimates.jsonl exists.
set -euo pipefail
source "$(dirname "$0")/common.sh"
if [[ " $* " != *" study.inputs.rows="* ]]; then ensure_data; fi

select_models llama3_8b ministral3_8b qwen35_9b qwen35_4b
for model in ${run_models[@]+"${run_models[@]}"}; do
  labels="$out/study/planning_labels/$model/rows.jsonl"
  variants=(${VARIANTS:-interchange templates removal episodes surface_forms
    $([[ "$model" =~ ^(llama3_8b|ministral3_8b)$ ]] && echo head_routes || true)
    $([[ "$model" == llama3_8b ]] && echo compound adapters || true)})
  needs_labels=$(printf '%s\n' "${variants[@]}" | grep -vxE 'episodes|compound|head_routes|surface_forms' || true)
  if [[ -n "$needs_labels" && ! -f "$labels" && " $* " != *" study.inputs.labels="* ]]; then
    MODELS="$model" VARIANTS=planning_labels upstream scripts/answers.sh -- "$@"
  fi
  frames="$out/study/time_frame/interchange/$model"
  for variant in "${variants[@]}"; do
    run_dir="$out/study/time_frame/$variant/$model"
    if [[ -f "$run_dir/estimates.jsonl" ]]; then
      echo "== time_frame/$variant $model (already done, skipping)"
      continue
    fi
    extra=(study.inputs.labels="$labels")
    if [[ "$variant" =~ ^(head_routes|surface_forms)$ && " $* " == *" study.inputs.rows="* ]]; then
      extra=('study.stages=[estimate]')
    elif [[ "$variant" =~ ^(episodes|compound)$ ]]; then
      extra=()
    elif [[ "$variant" != interchange ]]; then
      if [[ "$variant" =~ ^(head_routes|surface_forms)$ ]]; then extra=(); fi
      if [[ " $* " != *" study.inputs.frames_run="* ]]; then
        if [[ ! -f "$frames/manifest.json" ]]; then
          MODELS="$model" VARIANTS=interchange upstream scripts/time_frame.sh -- "$@"
        fi
        extra+=(study.inputs.frames_run="$frames")
      fi
    fi
    if [[ "$variant" =~ ^(removal|head_routes)$ && " $* " != *" study.inputs.rows="* ]]; then
      screen=heads
      if [[ "$variant" == head_routes && "$model" =~ ^(ministral3_8b|qwen35_9b|qwen35_4b)$ ]]; then screen=heads_screen; fi
      heads="$out/study/time_route/$screen/$model/heads/selection.json"
      if [[ " $* " != *"study.inputs.heads="* ]]; then
        [[ -f "$heads" ]] || MODELS="$model" VARIANTS="$screen" upstream bash scripts/time_route.sh -- model.attn_implementation=eager "$@"
        extra+=(study.inputs.heads="$heads")
      fi
      extra+=(model.attn_implementation=eager)
    fi
    if [[ "$variant" == adapters ]]; then
      order="$out/study/learning/order/$model"
      [[ -f "$order/manifest.json" ]] || MODELS="$model" VARIANTS=order upstream scripts/learning.sh -- "$@"
      extra+=(study.inputs.adapters="$order")
    fi
    echo "== time_frame/$variant $model"
    python -m src.run study=time_frame/"$variant" model="$model" +study.out_dir="$run_dir" ${extra[@]+"${extra[@]}"} "$@"
  done
done
