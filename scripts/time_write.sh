#!/usr/bin/env bash
# T5 time_write: every variant config on the label pass and frames of the time_frame interchange run (run first when
# missing). templates and gain also read the year-last scan rows (time_write/scan, run first when missing).
# misresolution_calibration also reads the held-out band decoder from time_read/frame_year.
# Usage: scripts/time_write.sh [override ...]; VARIANTS="recovery writes" selects variants.
set -euo pipefail
source "$(dirname "$0")/common.sh"
ensure_data

select_models llama3_8b ministral3_8b qwen35_9b
for model in ${run_models[@]+"${run_models[@]}"}; do
  frames="$out/study/time_frame/interchange/$model"
  if [[ ! -f "$frames/manifest.json" ]]; then
    MODELS="$model" VARIANTS=interchange upstream scripts/time_frame.sh -- "$@"
  fi
  scan="$out/study/time_write/scan/$model"
  known="$out/study/planning_labels/$model/rows.jsonl"
  variants=(${VARIANTS:-recovery writes steps scan edges restoration repair templates gain
    $([[ "$model" == llama3_8b ]] && echo misresolution_calibration || true)})
  for variant in "${variants[@]}"; do
    extra=(study.inputs.frames_run="$frames")
    if [[ "$variant" == gain || "$variant" == templates ]]; then
      if [[ ! -f "$scan/rows.jsonl" ]]; then
        MODELS="$model" VARIANTS=scan upstream scripts/time_write.sh -- "$@"
      fi
    fi
    if [[ "$variant" == gain ]]; then
      extra+=(study.inputs.scan_rows="$scan/rows.jsonl")
    elif [[ "$variant" == templates ]]; then
      if [[ ! -f "$known" ]]; then
        MODELS="$model" VARIANTS=planning_labels upstream scripts/answers.sh -- "$@"
      fi
      extra+=(study.inputs.year_last_scan_rows="$scan/rows.jsonl" study.inputs.known="$known")
    elif [[ "$variant" == misresolution_calibration ]]; then
      decoder="$out/study/time_read/frame_year/$model/decoder.json"
      if [[ ! -f "$decoder" ]]; then
        MODELS="$model" VARIANTS=frame_year upstream scripts/time_read.sh -- "$@"
      fi
      extra+=(study.inputs.decoder="$decoder")
    fi
    echo "== time_write/$variant $model"
    python -m src.run study=time_write/"$variant" model="$model" ${extra[@]+"${extra[@]}"} \
      +study.out_dir="$out/study/time_write/$variant/$model" "$@"
  done
done
