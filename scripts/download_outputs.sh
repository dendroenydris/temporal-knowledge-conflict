#!/usr/bin/env bash
# Download saved thesis outputs, excluding LoRA adapters by default.
set -euo pipefail
source "$(dirname "$0")/common.sh"

python - "$out" <<'PY'
import os
import sys

from huggingface_hub import snapshot_download

studies = os.environ.get("STUDIES", "").split() or ["*"]
roots = ["study", "artifacts"]
if os.environ.get("ADAPTERS") == "1":
    roots.append("adapters")
patterns = ["licenses/*", "README.md", "replay-jobs.json", "replay_outputs.py"]
patterns += [f"{root}/{study}/*" for root in roots for study in studies]
snapshot_download("wepolyu/temporal-knowledge-conflict-outputs", repo_type="dataset",
                  local_dir=sys.argv[1], allow_patterns=patterns)
PY
