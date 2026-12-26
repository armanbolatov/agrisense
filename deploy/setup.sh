#!/bin/bash
# Runs inside the Runpod container on every start (see deploy/runpod.py).
# Everything heavy lives on the network volume, so only the first start is slow.
set -euo pipefail

DATA=/workspace
CKPT="$DATA/sam_vit_h_4b8939.pth"
CKPT_SHA=a7bf3b02f3ebf1267aba913ff637d9a2d5c33d3173bb679e46d9f338c26f262e
export PATH="$DATA/bin:$PATH"
export UV_PROJECT_ENVIRONMENT="$DATA/agrisense/.venv" UV_PYTHON_INSTALL_DIR="$DATA/python" UV_CACHE_DIR=/tmp/uv-cache UV_LINK_MODE=copy UV_FROZEN=1
export OLLAMA_BIN=/tmp/ollama/bin/ollama OLLAMA_MODELS=/tmp/ollama-models
export OLLAMA_KEEP_ALIVE=-1   # keep the chat model loaded, no cold start mid-demo
export OLLAMA_CONTEXT_LENGTH=8192
export OLLAMA_MODEL=qwen3:4b-instruct   # same model as the vLLM service in docker-compose.yml
export SAM_MODEL_TYPE=vit_h SAM_CHECKPOINT="$CKPT"
export AGRISENSE_DISK_CACHE_GB=5
cd "$(dirname "$0")/.."
step() { echo "[$(date +%T)] $*"; }

step "system packages"
apt-get update -qq
# libexpat1 is needed by the rasterio wheel, zstd by the Ollama archive
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq curl ca-certificates zstd libexpat1 >/dev/null

step "uv and Python packages"
[ -x "$DATA/bin/uv" ] || curl -LsSf https://astral.sh/uv/install.sh | UV_INSTALL_DIR="$DATA/bin" UV_NO_MODIFY_PATH=1 sh
uv sync -q

step "ollama"
if [ ! -x "$DATA/ollama/bin/ollama" ]; then
    rm -rf "$DATA/ollama.part" && mkdir -p "$DATA/ollama.part"
    curl -fsSL https://ollama.com/download/ollama-linux-amd64.tar.zst | zstd -d | tar -x -C "$DATA/ollama.part"
    rm -rf "$DATA/ollama" && mv "$DATA/ollama.part" "$DATA/ollama"
fi

# Ollama reads its CUDA libraries and the model lazily. Straight from the network volume the
# first answers take up to a minute, so run it from a local copy.
for d in ollama ollama-models; do
    if [ -d "$DATA/$d" ] && [ ! -d "/tmp/$d" ]; then
        rm -rf "/tmp/$d.part" && cp -r "$DATA/$d" "/tmp/$d.part" && mv "/tmp/$d.part" "/tmp/$d"
    fi
done

step "SAM weights"
if [ ! -f "$CKPT" ]; then
    curl -fsSL --retry 5 -C - -o "$CKPT.part" https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
    echo "$CKPT_SHA  $CKPT.part" | sha256sum -c --quiet
    mv "$CKPT.part" "$CKPT"
fi

# Load both models before the first visitor does, then create the file runpod.py waits for.
# The chat model is asked directly: a cold load takes longer than the app's 60 s chat timeout.
# The 400 from SAM ("no image") is expected.
rm -f /tmp/agrisense-ready
(
    until curl -sf -o /dev/null localhost:8000/api/presets; do sleep 2; done
    # Real answers to a long and a short prompt: loading alone leaves the first reply slow.
    for prompt in "$(head -c 1500 README.md | tr -d '"\\' | tr '\n' ' ')" "NDVI?"; do
        until curl -sf -m 600 -o /dev/null -d "{\"model\":\"$OLLAMA_MODEL\",\"stream\":false,\"prompt\":\"$prompt\",\"options\":{\"num_predict\":60}}" \
            localhost:11434/api/generate; do sleep 2; done
    done
    curl -s -m 600 -o /dev/null -X POST -H 'content-type: application/json' -d '{}' localhost:8000/api/sam/predict
    touch /tmp/agrisense-ready
    step "AGRISENSE READY"
    # Keep a newly downloaded chat model for the next start.
    mkdir -p "$DATA/ollama-models" && cp -rn "$OLLAMA_MODELS/." "$DATA/ollama-models/"
) &

step "starting the app"
# Restart loop: a crash during the demo heals itself.
while true; do bash start.sh local || true; step "app exited, restarting"; sleep 3; done
