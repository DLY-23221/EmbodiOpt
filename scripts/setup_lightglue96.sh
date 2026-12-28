#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
.venv-agent/bin/python -c "from transformers import LightGlueForKeypointMatching" || {
    echo "请先运行 bash scripts/setup_agent.sh 安装本机推理依赖。" >&2
    exit 1
}
dest=weights/lightglue_superpoint
mkdir -p "$dest"
base=https://huggingface.co/ETH-CVG/lightglue_superpoint/resolve/5f5f626efee99f37dbc9eafea879d24d297aeab8
while read -r digest name; do
    target="$dest/$name"
    if printf '%s  %s\n' "$digest" "$target" | sha256sum --check --status 2>/dev/null; then continue; fi
    curl --fail --location --retry 2 --proto '=https' "$base/$name" -o "$target.part"
    printf '%s  %s\n' "$digest" "$target.part" | sha256sum --check
    mv -- "$target.part" "$target"
done <<'FILES'
adea6db482a567b4f01c342b5771f18a0cdcdef047a44974f22e3bf490714471 config.json
320864fabf972cd00ce314e889cf89039e44c238e08d74d2b42d9cf2e80fc867 model.safetensors
481e9a7a4b07cf0230870bf7f5cec1eda3303248e13e2a56bee94825448ff8e0 preprocessor_config.json
FILES
