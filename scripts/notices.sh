#!/usr/bin/env bash
# T8 notices: every variant config, in dependency order. learned holds the acquisitions archive_rule, dev_forks,
# visible and visible_trunk start from; visible reads the dev_forks adapters; visible_trunk reads the trunk of
# learning/contact_order (run first when missing). visible_base runs on Ministral 3 8B and Qwen3.5 9B, the
# others on Llama 3 8B. A variant whose run finished (manifest.json) is skipped.
# Usage: scripts/notices.sh [override ...]; VARIANTS="learned visible" selects variants (their inputs run when missing).
set -euo pipefail
source "$(dirname "$0")/common.sh"

run_dir() { echo "$out/study/notices/$1/$2"; }
ran=" "   # variant/model pairs run or skipped in this invocation

# variant VARIANT MODEL [OVERRIDE...]: the variant on one model, after the variants it reads.
variant() {
  local name="$1" model="$2" extra=()
  shift 2
  if [[ "$ran" == *" $name/$model "* || -f "$(run_dir "$name" "$model")/manifest.json" ]]; then
    return
  fi
  ran+="$name/$model "
  case "$name" in
    closed_book)
      if [[ " $* " != *" study.reference_rule.plan="* ]]; then ensure_data; fi ;;
    archive_rule | dev_forks) variant learned "$model" "$@"
      extra=(study.inputs.acquisition="$(run_dir learned "$model")") ;;
    visible) variant learned "$model" "$@"; variant dev_forks "$model" "$@"
      extra=(study.inputs.acquisition="$(run_dir learned "$model")" study.inputs.forks="$(run_dir dev_forks "$model")") ;;
    visible_trunk) variant learned "$model" "$@"
      local trunk="$out/study/learning/contact_order/$model"
      if [[ ! -f "$trunk/selections/acquisition.json" ]]; then
        MODELS="$model" VARIANTS=contact_order upstream scripts/learning.sh -- "$@"
      fi
      extra=(study.inputs.acquisition="$(run_dir learned "$model")" study.inputs.unrelated="$trunk") ;;
  esac
  echo "== notices/$name $model"
  python -m src.run study=notices/"$name" model="$model" +study.out_dir="$(run_dir "$name" "$model")" \
    ${extra[@]+"${extra[@]}"} "$@"
}

for name in ${VARIANTS:-closed_book learned archive_rule dev_forks escalated_forks visible visible_trunk visible_base}; do
  if [[ "$name" == visible_base ]]; then select_models ministral3_8b qwen35_9b; else select_models llama3_8b; fi
  for model in ${run_models[@]+"${run_models[@]}"}; do
    variant "$name" "$model" "$@"
  done
done
