# Sourced by every reproduce script. Runs from the repository root and writes under $OUT (default outputs/), which
# is also the studies' ${paths.output_dir}. MODELS (space-separated) restricts a script to those of its models and
# adds any other configured model (select_models).
# TKC_SIZE=one_unit runs every stage on one unit, upstream steps included (configs/size_study/one_unit).
cd "$(dirname "${BASH_SOURCE[0]}")/.."
out="${OUT:-outputs}"
export TKC_OUTPUT_DIR="$out"

# The given models (a script's thesis models) that MODELS selects; all of them when MODELS is unset.
selected() {
  local m
  for m in "$@"; do
    if [[ -z "${MODELS:-}" || " $MODELS " == *" $m "* ]]; then echo "$m"; fi
  done
}

# select_models THESIS_MODEL...: sets run_models to the models a script runs: its thesis models, or with MODELS set
# the thesis models MODELS names followed by the other models it names.
select_models() {
  local m
  run_models=()
  if [[ -z "${MODELS:-}" ]]; then
    run_models=("$@")
    return
  fi
  for m in "$@"; do
    if [[ " $MODELS " == *" $m "* ]]; then run_models+=("$m"); fi
  done
  for m in $MODELS; do
    if [[ " $* " == *" $m "* ]]; then continue; fi
    if [[ ! -f "configs/model/$m.yaml" ]]; then
      echo "MODELS: no model config configs/model/$m.yaml" >&2
      exit 1
    fi
    run_models+=("$m")
  done
}

# Builds the data chain from the downloaded snapshot when its last manifest is missing (TKC_DATA_DIR, default data/).
ensure_data() {
  if [[ ! -f "${TKC_DATA_DIR:-data}/metadata/manifest.json" ]]; then
    echo "== build_data"
    scripts/build_data.sh
  fi
}

# upstream COMMAND... -- OVERRIDES...: runs an upstream step with the overrides that are not this script's own
# study's (study.*), so model, paths and runtime overrides reach it and the script's own settings do not.
upstream() {
  local cmd=() a
  while [[ "$1" != -- ]]; do cmd+=("$1"); shift; done
  shift
  for a in "$@"; do
    case "$a" in study.* | [+~]study.* | ++study.*) ;; *) cmd+=("$a") ;; esac
  done
  if [[ "${cmd[0]}" == *.sh ]]; then bash "${cmd[@]}"; else "${cmd[@]}"; fi
}
