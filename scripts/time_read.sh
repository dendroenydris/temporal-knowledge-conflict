#!/usr/bin/env bash
# T6 time_read: every variant config on the frames and captures of time_frame/interchange, time_write/templates and
# learning/order (each run first when missing). At one_unit, paired_offset captures its training states from planning labels.
# Usage: scripts/time_read.sh [override ...]; VARIANTS="paired_offset offset_crossing" selects variants.
set -euo pipefail
source "$(dirname "$0")/common.sh"
ensure_data

size="${TKC_SIZE:-full}"
for arg in "$@"; do
  case "$arg" in size=*) size="${arg#size=}";; esac
done

thesis_models() {
  case "$1" in
    controlled_wp) echo llama3_8b ;;
    *) echo llama3_8b ministral3_8b qwen35_9b ;;
  esac
}

for variant in ${VARIANTS:-paired_offset offset_crossing decoder_power cue_geometry purity controlled_wp}; do
  select_models $(thesis_models "$variant")
  for model in ${run_models[@]+"${run_models[@]}"}; do
    frames="$out/study/time_frame/interchange/$model"
    extra=()
    case "$variant" in
      controlled_wp)
        order="$out/study/learning/order/$model"
        if [[ ! -f "$order/manifest.json" ]]; then
          MODELS="$model" VARIANTS=order upstream scripts/learning.sh -- "$@"
        fi
        extra=(study.inputs.learning_run="$order") ;;
      offset_crossing)
        paired="$out/study/time_read/paired_offset/$model"
        if [[ ! -f "$paired/manifest.json" ]]; then
          MODELS="$model" VARIANTS=paired_offset upstream scripts/time_read.sh -- "$@"
        fi
        extra=(study.inputs.paired_offset_run="$paired") ;;
    frame_year)
      if [[ ! -f "$frames/manifest.json" ]]; then
        MODELS="$model" VARIANTS=interchange upstream scripts/time_frame.sh -- "$@"
      fi
      extra=(study.inputs.frames_run="$frames") ;;
      paired_offset)
        known="$out/study/planning_labels/$model/rows.jsonl"
        extra=(study.inputs.frames_run="$frames" study.inputs.known="$known")
        if [[ "$size" == one_unit ]]; then
          if [[ ! -f "$frames/manifest.json" ]]; then
            MODELS="$model" VARIANTS=interchange upstream scripts/time_frame.sh -- "$@"
          fi
          if [[ ! -f "$known" && " $* " != *" study.inputs.known="* ]]; then
            MODELS="$model" VARIANTS=planning_labels upstream scripts/answers.sh -- "$@"
          fi
        else
          template="$out/study/time_write/templates/$model"
          if [[ ! -f "$template/captures-index.jsonl" ]]; then
            MODELS="$model" VARIANTS=templates upstream scripts/time_write.sh -- "$@"
          fi
          extra+=(study.inputs.template_run="$template")
        fi
        ;;
      *)
        if [[ ! -f "$frames/manifest.json" ]]; then
          MODELS="$model" VARIANTS=interchange upstream scripts/time_frame.sh -- "$@"
        fi
        extra=(study.inputs.frames_run="$frames") ;;
    esac
    echo "== time_read/$variant $model"
    python -m src.run study=time_read/"$variant" model="$model" ${extra[@]+"${extra[@]}"} \
      +study.out_dir="$out/study/time_read/$variant/$model" "$@"
  done
done
