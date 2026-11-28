#!/usr/bin/env bash
# T3 time_route: where the asked time is read and carried. Every variant config, each on its thesis models:
# route_cube, time_mean, displacement, transfer, composition (attention-only models), site_scan, site_band,
# site_profile and heads (Llama, eager attention) on the model's own answers (answers/planning_labels, run first when
# missing); heads_screen on the development subjects of Llama's heads run; site_learned under the acquisition adapters
# of the learning order run (scripts/learning.sh, run first when missing); stem_dependence, record_views and
# site_candidates on the leader-records outputs (scripts/context.sh); content_routing on content_formation.
# Usage: scripts/time_route.sh [override ...]; VARIANTS="route_cube heads" selects variants.
# Output: ${OUT:-outputs}/study/time_route/<variant>/<model>.
set -euo pipefail
source "$(dirname "$0")/common.sh"
ensure_data
size=${TKC_SIZE:-full}
for arg in "$@"; do
  if [[ "$arg" == size=* ]]; then size=${arg#size=}; fi
done

thesis_models() {   # the thesis models of a variant
  case "$1" in
    composition | record_views | site_allocation_patch) echo llama3_8b ministral3_8b ;;
    heads | site_profile | site_templates | site_template_route | site_learned | site_order_patch | content_formation | content_routing | record_witness | episode_witness) echo llama3_8b ;;
    heads_screen) echo ministral3_8b qwen35_9b ;;
    site_criterion) echo qwen35_4b ;;
    *) echo llama3_8b ministral3_8b qwen35_9b ;;
  esac
}
for variant in ${VARIANTS:-route_cube time_mean displacement transfer composition site_scan site_band site_profile site_templates site_template_route heads heads_screen site_learned site_criterion site_order_patch site_allocation_patch site_candidates stem_dependence record_views content_formation content_routing record_witness episode_witness}; do
  select_models $(thesis_models "$variant")
  for model in ${run_models[@]+"${run_models[@]}"}; do
    if [[ "$variant" == composition && "$model" =~ ^qwen35_(9b|4b)$|_hybrid$ ]]; then
      echo "== time_route/composition $model (skipping: requires attention edge cuts)"
      continue
    fi
    extra=()
    case "$variant" in
      stem_dependence | record_views | site_candidates)
        lr="$out/study/leader_records/$model"
        if [[ ! -f "$lr/frames.json" ]]; then
          MODELS="$model" VARIANTS=leader_records upstream scripts/context.sh -- "$@"
        fi
        extra=(study.inputs.leader_records="$lr") ;;
      site_learned | site_criterion | site_order_patch | site_allocation_patch)
        design=order
        if [[ "$variant" == site_allocation_patch ]]; then design=allocation; fi
        if [[ "$variant" == site_criterion ]]; then design=order_to_criterion; fi
        learning="$out/study/learning/$design/$model"
        if [[ " $* " != *" study.inputs.learning="* ]]; then
          if [[ ! -f "$learning/manifest.json" ]]; then MODELS="$model" VARIANTS="$design" upstream scripts/learning.sh -- "$@"; fi
          extra=(study.inputs.learning="$learning")
        fi ;;
      content_routing)
        cf="$out/study/time_route/content_formation/$model"
        if [[ ! -f "$cf/forms.json" ]]; then
          MODELS="$model" VARIANTS=content_formation upstream scripts/time_route.sh -- "$@"
        fi
        extra=(study.inputs.units="$cf/units.json" study.inputs.cf_forms="$cf/forms.json") ;;
      content_formation | record_witness | episode_witness) ;;
      *)
        case " $* " in
          *" study.inputs.labels="* | *" study.inputs.known="* | *" study.known=false "*) ;;
          *)
            if [[ "$variant" != site_band || "$size" == one_unit ]]; then
              known="$out/study/planning_labels/$model/rows.jsonl"
              if [[ ! -f "$known" ]]; then
                MODELS="$model" VARIANTS=planning_labels upstream scripts/answers.sh -- "$@"
              fi
              extra=(study.inputs.known="$known")
            fi ;;
        esac
        if [[ "$variant" == heads_screen && "$size" != one_unit && " $* " != *" study.inputs.heads_dev="* ]]; then
          dev="$out/study/time_route/heads/llama3_8b/heads/selection.json"
          if [[ ! -f "$dev" ]]; then MODELS=llama3_8b VARIANTS=heads upstream scripts/time_route.sh -- "$@"; fi
          extra+=(study.inputs.heads_dev="$dev")
        fi ;;
    esac
    echo "== time_route/$variant $model"
    python -m src.run study=time_route/"$variant" model="$model" ${extra[@]+"${extra[@]}"} \
      +study.out_dir="$out/study/time_route/$variant/$model" "$@"
  done
done
