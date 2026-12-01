# The study and its prerequisites share an output tree for the selected size.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
size=${TKC_SIZE:-full}
study_args=("$@")
upstream_args=()
for arg in "$@"; do
  case "$arg" in
    model=*) export MODELS=${arg#*=} ;;
    size=*) size=${arg#*=} ;;
    paths.output_dir=*) OUT=${arg#*=} ;;
    paths.data_dir=*) export TKC_DATA_DIR=${arg#*=} ;;
    paths.final_data=*) export TKC_FINAL_DATA=${arg#*=} ;;
  esac
  case "$arg" in
    model=* | study.* | [+~]study.* | ++study.*) ;;
    *) upstream_args+=("$arg") ;;
  esac
done
default_out=outputs
if [[ "$size" == one_unit ]]; then default_out=outputs/one_unit; fi
out="${OUT:-${TKC_OUTPUT_DIR:-$default_out}}"
export TKC_OUTPUT_DIR="$out"

# An explicit model list applies to every selected variant. Validate it before any upstream work.
requested_models=()
if [[ -n ${MODELS:-} ]]; then
  read -r -a requested_models <<< "${MODELS//$'\n'/ }"
  if [[ -z "${requested_models[0]:-}" ]]; then
    echo "MODELS requires at least one model name" >&2
    exit 1
  fi
  for requested in "${requested_models[@]}"; do
    if [[ ! -f "configs/model/$requested.yaml" ]]; then
      echo "MODELS: no model config configs/model/$requested.yaml" >&2
      exit 1
    fi
  done
fi

select_models() {
  if [[ -n ${MODELS:-} ]]; then
    run_models=("${requested_models[@]}")
  else
    run_models=("$@")
  fi
}

# Builds the data chain from the downloaded snapshot when its last manifest is missing (TKC_DATA_DIR, default data/).
ensure_data() {
  if [[ ! -f "${TKC_DATA_DIR:-data}/metadata/manifest.json" ]]; then
    echo "== build_data"
    bash scripts/build_data.sh
  fi
}

has_override() {
  local key=$1 arg
  for arg in ${study_args[@]+"${study_args[@]}"}; do
    case "${arg#++}" in
      "$key="* | "+$key="* | "~$key" | "~$key="*) return 0 ;;
    esac
  done
  return 1
}

run_study() {
  local artifact=$1
  shift
  TKC_REUSE_ARTIFACT="${required_artifact:-$artifact}" python -m src.run "$@"
}

# Let the producer check its own resolved config before using the prerequisite.
use_run() {
  local key=$1 source=$2 file=${3:-} producer_model=${4:-$model} dir artifact
  if has_override "study.inputs.$key"; then return 0; fi
  artifact=${file:-manifest.json}
  MODELS="$producer_model" VARIANTS="${source#*/}" required_artifact="$artifact" \
    bash "scripts/${source%%/*}.sh" ${upstream_args[@]+"${upstream_args[@]}"}
  dir=$(python -m src.utils.paths "$out/study" "$source" "$producer_model")
  if [[ ! -f "$dir/$artifact" ]]; then
    printf 'Missing %s after running %s (%s)\n' "$dir/$artifact" "$source" "$producer_model" >&2
    return 1
  fi
  extra+=("study.inputs.$key=$dir${file:+/$file}")
}
