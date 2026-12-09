#!/usr/bin/env bash
# Analyse the saved study tables, then compare their estimate units across models.
set -euo pipefail
source "$(dirname "$0")/common.sh"
default_studies="support holder_choice answer_classes conflict_share context_support"
if [[ -z "${MODELS:-}" ]]; then
  default_studies+=" comparisons"
fi
for study in ${VARIANTS:-${STUDIES:-$default_studies}}; do
  if [[ "$study" == comparisons ]]; then
    if [[ -n "${MODELS:-}" ]]; then
      echo "Run VARIANTS=comparisons without a model selector." >&2
      exit 1
    fi
    python -m src.run study=reanalysis/comparisons +study.out_dir="$out/study/reanalysis/comparisons" "$@"
    continue
  fi
  models="llama3_8b ministral3_8b qwen35_9b"
  case "$study" in
    context_support | route_by_gap | write_back | edge_direction) ;;
    exposure_order) models="llama3_8b ministral3_8b" ;;
    frozen_frame) models="llama3_8b" ;;
    *) models+=" qwen35_4b" ;;
  esac
  select_models $models
  for model in "${run_models[@]}"; do
    python -m src.run study=reanalysis/"$study" model="$model" +study.out_dir="$out/study/reanalysis/$study/$model" "$@"
  done
done
