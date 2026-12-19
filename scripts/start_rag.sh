#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if ! command -v llama-server >/dev/null; then
  echo "Install llama.cpp first. On macOS with Homebrew: brew install llama.cpp" >&2
  exit 1
fi
model_dir=models/smolvlm-256m
mkdir -p "$model_dir"
revision=b9e4379657e1450d04d02eec8e345667265b0a00
base="https://huggingface.co/ggml-org/SmolVLM-256M-Instruct-GGUF/resolve/$revision"
model=SmolVLM-256M-Instruct-Q8_0.gguf
proj=mmproj-SmolVLM-256M-Instruct-Q8_0.gguf
fetch_weight() {
  local name="$1" digest="$2" file="$model_dir/$1"
  if [[ -f "$file" ]] && echo "$digest  $file" | shasum -a 256 -c - >/dev/null; then return; fi
  curl -fL --retry 2 "$base/$name" -o "$file.part"
  echo "$digest  $file.part" | shasum -a 256 -c -
  mv "$file.part" "$file"
}
fetch_weight "$model" 2a31195d3769c0b0fd0a4906201666108834848db768af11de1d2cef7cd35e65
fetch_weight "$proj" 7e943f7c53f0382a6fc41b6ee0c2def63ba4fded9ab8ed039cc9e2ab905e0edd
exec llama-server -m "$model_dir/$model" --mmproj "$model_dir/$proj" -c 4096 --parallel 1 -t 4 --host 127.0.0.1 --port 8080 --alias paleorag
