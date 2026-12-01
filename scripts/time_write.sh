#!/usr/bin/env bash
# Run the time-write studies, building any missing frames, scan rows or decoder.
set -euo pipefail
source "$(dirname "$0")/common.sh"
ensure_data

for variant in ${VARIANTS:-recovery writes steps scan edges restoration repair templates gain misresolution_calibration}; do
  case "$variant" in
    scan) select_models llama3_8b ministral3_8b qwen35_9b qwen35_4b ;;
    *) select_models llama3_8b ministral3_8b qwen35_9b ;;
  esac
  for model in "${run_models[@]}"; do
    extra=()
    use_run frames_run time_frame/interchange
    case "$variant" in
      gain) use_run scan_rows time_write/scan rows.jsonl ;;
      templates)
        use_run year_last_scan_rows time_write/scan rows.jsonl
        use_run known answers/planning_labels rows.jsonl ;;
      misresolution_calibration) use_run decoder time_read/frame_year decoder.json ;;
    esac
    echo "== time_write/$variant $model"
    run_study manifest.json study=time_write/"$variant" model="$model" ${extra[@]+"${extra[@]}"} \
      +study.out_dir="$out/study/time_write/$variant/$model" "$@"
  done
done
