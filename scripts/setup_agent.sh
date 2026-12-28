#!/usr/bin/env bash
# Separate Python packages, sharing the already-installed AS2 torch and YOLO.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
base=.venv/bin/python
py=.venv-agent/bin/python
if [[ ! -x "$base" ]]; then
    echo '请先按 README 安装 AS2 的 cu128 环境。' >&2
    exit 2
fi
if [[ ! -x "$py" ]]; then
    "$base" -m venv .venv-agent
fi
base_lib=$("$base" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
extra_lib=$("$py" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
printf '%s\n' "$base_lib" > "$extra_lib/as2_base.pth"
"$base" -m pip --python "$py" install --only-binary=:all: \
    transformers==5.4.0 accelerate==1.13.0 bitsandbytes==0.49.2
"$py" -m pip check
"$py" scripts/qwen35.py
