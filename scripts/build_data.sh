#!/usr/bin/env bash
# Download the thesis snapshot (facts, subject popularity) and build the study data from it offline;
# data.source.kind=live fetches Wikidata and the pageviews API instead.
set -euo pipefail
source "$(dirname "$0")/common.sh"
kind=offline
if [[ "${1:-}" == data=templama || "${1:-}" == data=templama_matched || "${1:-}" == data=templama_position ]]; then
  exec python -m src.run "$@"
fi
overrides=()
for arg in "$@"; do
  case "$arg" in
    data.source.kind=*) kind=${arg#*=} ;;
    *) overrides+=("$arg") ;;
  esac
done
case "$kind" in
  live)
    echo "== source"
    python -m src.run data=source data.source.kind=live ${overrides[@]+"${overrides[@]}"}
    overrides+=('paths.final_data=${paths.data_dir}/live')
    ;;
  offline)
    echo "== download"
    python -m src.run data=download ${overrides[@]+"${overrides[@]}"}
    ;;
  *) echo "Unknown data.source.kind: $kind" >&2; exit 2 ;;
esac
for step in bundle cohort materials support rebound reserve metadata; do
  echo "== $step"
  if [[ "$kind" == live && "$step" == bundle ]]; then
    python -m src.run data=bundle data.source_path_label=wikidata-live.jsonl ${overrides[@]+"${overrides[@]}"}
  else
    python -m src.run data="$step" ${overrides[@]+"${overrides[@]}"}
  fi
done
