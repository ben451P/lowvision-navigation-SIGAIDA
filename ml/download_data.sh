#!/usr/bin/env bash
# Download only the data used by the maintained crop evaluations and smoke test.
# Run from anywhere: bash ml/download_data.sh [all|pods|dreambooth]
set -euo pipefail
script_dir="$(cd "$(dirname "$0")" && pwd)"
data_dir="$script_dir/data"
python_bin="$script_dir/../.venv/bin/python"
selection="${1:-all}"
case "$selection" in
  all|pods|dreambooth) ;;
  *) echo "Usage: bash ml/download_data.sh [all|pods|dreambooth]" >&2; exit 2 ;;
esac
mkdir -p "$data_dir"

if [[ "$selection" == all || "$selection" == pods ]]; then
  if [[ -f "$data_dir/pods/pods_info.json" && -f "$data_dir/pods/data/train-00000-of-00001.parquet" && -f "$data_dir/pods/data/test_dense-00000-of-00001.parquet" ]]; then
    echo "PODS: required files are already present."
  else
    "$python_bin" - "$data_dir/pods" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="chaenayo/PODS", repo_type="dataset", local_dir=sys.argv[1],
    allow_patterns=["README.md", "pods_info.json", "data/train-*.parquet", "data/test_dense-*.parquet"],
)
PY
  fi
fi

if [[ "$selection" == all || "$selection" == dreambooth ]]; then
  if [[ -d "$data_dir/dreambooth/dataset" ]]; then
    echo "DreamBooth: already present."
  else
    git clone --depth 1 https://github.com/google/dreambooth.git "$data_dir/dreambooth"
  fi
fi
