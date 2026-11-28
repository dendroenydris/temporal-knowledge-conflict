#!/usr/bin/env bash
# Run table-based studies. STUDIES selects the configs to run, separated by spaces.
set -euo pipefail
source "$(dirname "$0")/common.sh"
for study in ${STUDIES:-support holder_choice answer_classes conflict_share context_support comparisons}; do
  python -m src.run study=reanalysis/"$study" "$@"
done
