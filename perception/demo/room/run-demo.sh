#!/usr/bin/env bash
set -euo pipefail

demo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd -- "$demo_dir/../../.." && pwd)"
cd "$repo_dir"

mkdir -p results/room-demo
./perception/build/detect_image \
  perception/models/yoloe-26n-seg.onnx \
  "$demo_dir/original.jpg" \
  results/room-demo/cpp-result.jpg \
  --json results/room-demo/cpp-detections.json \
  --confidence 0.25 \
  2>results/room-demo/runtime.log
