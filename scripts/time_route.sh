#!/usr/bin/env bash
# Test which paths carry the time specified in a question. Missing prerequisite studies run automatically.
# Example: VARIANTS="route_cube heads" scripts/time_route.sh
set -euo pipefail
source "$(dirname "$0")/common.sh"
thesis_models() {
  case "$1" in
    templama_access) echo llama31_8b_base llama3_8b_base llama3_8b ;;
    templama_matched | templama_office | templama_position) echo llama31_8b_base llama3_8b ;;
    composition | record_views | site_allocation_patch) echo llama3_8b ministral3_8b ;;
    heads | site_templates | site_template_route | site_learned | site_order_patch | content_formation | content_routing | record_witness | episode_witness) echo llama3_8b ;;
    heads_screen) echo ministral3_8b qwen35_9b ;;
    site_criterion) echo qwen35_4b ;;
    *) echo llama3_8b ministral3_8b qwen35_9b ;;
  esac
}
for variant in ${VARIANTS:-route_cube time_mean displacement transfer composition site_scan site_band site_profile site_templates site_template_route heads heads_screen site_learned site_criterion site_order_patch site_allocation_patch site_candidates stem_dependence record_views content_formation content_routing record_witness episode_witness}; do
  select_models $(thesis_models "$variant")
  if [[ "$variant" == templama_* ]]; then
    data=templama
    case "$variant" in
      templama_matched | templama_position) data=$variant ;;
    esac
    if [[ " $* " != *" study.stages=[estimate] "* && ! -f "${TKC_DATA_DIR:-data}/$data/manifest.json" ]]; then
      bash scripts/build_data.sh "data=$data" ${upstream_args[@]+"${upstream_args[@]}"}
    fi
  else
    ensure_data
  fi
  for model in "${run_models[@]}"; do
    if [[ "$variant" == composition && "$model" =~ ^qwen35_(9b|4b)$|_hybrid$ ]]; then
      echo "== time_route/composition $model (requires attention edge cuts)"
      continue
    fi
    extra=()
    case "$variant" in
      stem_dependence | record_views | site_candidates)
        use_run leader_records context/leader_records ;;
      site_learned | site_criterion | site_order_patch | site_allocation_patch)
        design=order
        if [[ "$variant" == site_allocation_patch ]]; then design=allocation; fi
        if [[ "$variant" == site_criterion ]]; then design=order_to_criterion; fi
        use_run learning "learning/$design" ;;
      content_routing)
        use_run units time_route/content_formation units.json
        use_run cf_forms time_route/content_formation forms.json ;;
      content_formation | record_witness | episode_witness) ;;
      *)
        case " $* " in
          *" study.inputs.labels="* | *" study.inputs.known="* | *" study.known=false "*) ;;
          *)
            if [[ "$variant" != site_band || "$size" == one_unit ]]; then
              use_run known answers/planning_labels rows.jsonl
            fi ;;
        esac
        if [[ "$variant" == heads_screen && "$size" != one_unit ]]; then
          use_run heads_dev time_route/heads heads/selection.json llama3_8b
        fi ;;
    esac
    echo "== time_route/$variant $model"
    run_study manifest.json study=time_route/"$variant" model="$model" ${extra[@]+"${extra[@]}"} \
      +study.out_dir="$out/study/time_route/$variant/$model" "$@"
  done
done
