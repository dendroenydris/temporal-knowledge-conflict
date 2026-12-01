#!/usr/bin/env bash
# Run the time-read studies, building any missing captures and adapters.
set -euo pipefail
source "$(dirname "$0")/common.sh"
ensure_data

thesis_models() {
  case "$1" in
    paired_offset | offset_crossing | decoder_power) echo llama3_8b ministral3_8b qwen35_9b qwen35_4b ;;
    controlled_wp) echo llama3_8b qwen35_4b ;;
    *) echo llama3_8b ministral3_8b qwen35_9b ;;
  esac
}

for variant in ${VARIANTS:-paired_offset offset_crossing decoder_power cue_geometry purity controlled_wp}; do
  select_models $(thesis_models "$variant")
  for model in "${run_models[@]}"; do
    extra=()
    case "$variant" in
      controlled_wp)
        design=order
        if [[ "$model" == qwen35_4b ]]; then design=order_to_criterion; fi
        use_run learning_run "learning/$design" ;;
      offset_crossing) use_run paired_offset_run time_read/paired_offset ;;
      *) use_run frames_run time_frame/interchange ;;
    esac
    case "$variant" in
      paired_offset)
        use_run known answers/planning_labels rows.jsonl
        if [[ "$size" != one_unit ]]; then
          if [[ "$model" == qwen35_4b ]]; then
            use_run year_scan_run time_write/scan
          elif [[ " $* " != *" study.inputs.year_scan_run="* || " $* " == *" study.inputs.year_scan_run=null "* ]]; then
            use_run template_run time_write/templates
          fi
        fi ;;
      decoder_power)
        if [[ "$size" != one_unit ]]; then
          use_run year_scan_run time_write/scan
          if [[ "$model" != qwen35_4b ]]; then use_run template_run time_write/templates; fi
        fi ;;
    esac
    echo "== time_read/$variant $model"
    run_study manifest.json study=time_read/"$variant" model="$model" ${extra[@]+"${extra[@]}"} \
      +study.out_dir="$out/study/time_read/$variant/$model" "$@"
  done
done
