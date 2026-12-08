#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
destination=models/Qwen3-0.6B-Base
revision=da87bfb608c14b7cf20ba1ce41287e8de496c0cd
expected=cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba
available=$(df -PB1 "${NQ_BACKING:-.}" | awk 'NR==2 { print $4 }')
test "$available" -ge 5000000000 || { echo 'At least 5 GB free on the target or configured backing volume is required' >&2; exit 1; }
mkdir -p "$destination"
base="https://huggingface.co/Qwen/Qwen3-0.6B-Base/resolve/$revision"
for name in config.json tokenizer.json tokenizer_config.json generation_config.json merges.txt vocab.json LICENSE model.safetensors; do
    if test -s "$destination/$name"; then continue; fi
    curl --fail --location --retry 2 --connect-timeout 20 --max-time 600 --max-filesize 1250000000 \
      --silent --show-error "$base/$name" -o "$destination/$name.part"
    if test "$name" = model.safetensors; then
        printf '%s  %s\n' "$expected" "$destination/$name.part" | sha256sum -c -
    fi
    mv "$destination/$name.part" "$destination/$name"
done
printf '%s  %s\n' "$expected" "$destination/model.safetensors" | sha256sum -c -
printf '%s\n' "$revision" > "$destination/revision.txt"
