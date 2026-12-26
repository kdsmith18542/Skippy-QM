#!/usr/bin/env bash
# Runs Skippy's Vulkan backend on Mesa's lavapipe, a CPU Vulkan driver, so the
# path can be tested on a machine with no GPU.
#
# It builds the Vulkan runtime and the CLI, generates two tiny random-weight
# llama models (dense and MoE) with a fixed seed, serves each one with every
# layer on lavapipe and then on the CPU, and requires the same greedy text.
# It also compares the receipt digests of the Vulkan backend with a reference
# BLAKE3.
#
# Not covered: ggml's integer-dot kernels (lavapipe does not offer them to
# ggml), quantized weights, split stages, and anything a real GPU does.
#
# Needs: cargo, cmake, ninja, glslc, SPIR-V headers, the Vulkan loader and
# headers, patchelf, curl, python3 and lavapipe. On Ubuntu 24.04:
#   apt-get install cmake ninja-build glslc spirv-headers libvulkan-dev \
#     mesa-vulkan-drivers patchelf curl
#
# SKIPPY_LAVAPIPE_ICD overrides the lavapipe driver manifest.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="$ROOT/target/vulkan-lavapipe"
LLAMA="${LLAMA_WORKDIR:-$ROOT/.deps/llama.cpp}"
TOKENS=16

die() { echo "test-vulkan-lavapipe: $*" >&2; exit 1; }

ICD="${SKIPPY_LAVAPIPE_ICD:-}"
if [[ -z "$ICD" ]]; then
    for candidate in /usr/share/vulkan/icd.d/lvp_icd*.json; do
        [[ -f "$candidate" ]] && ICD="$candidate" && break
    done
fi
[[ -f "$ICD" ]] || die "no lavapipe driver manifest; install mesa-vulkan-drivers or set SKIPPY_LAVAPIPE_ICD"

cd "$ROOT"
rm -rf "$WORK"
mkdir -p "$WORK/home" "$WORK/models"

# The runtime first: it prepares the patched llama.cpp that the generator uses.
SKIPPY_SPEECH_RECOGNITION=OFF scripts/package-native-runtime.sh --build \
    --backend vulkan --no-model-package-tool --out "$WORK/native-runtimes"
cargo build --locked -p skippy-cli --no-default-features \
    --features trace,dynamic-native-runtime
SKIPPY="${CARGO_TARGET_DIR:-$ROOT/target}/debug/skippy"

cmake -S "$LLAMA" -B "$WORK/modelgen" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_CURL=OFF
cmake --build "$WORK/modelgen" --target test-llama-archs
"$WORK/modelgen/bin/test-llama-archs" --arch '^llama$' --seed 1 --out "$WORK/models"

# Only lavapipe is visible. llama.cpp and Skippy both skip CPU Vulkan devices
# unless told otherwise, which the last two settings do.
export HOME="$WORK/home"
export VK_DRIVER_FILES="$ICD"
export GGML_VK_VISIBLE_DEVICES=0
export SKIPPY_VULKAN_AVAILABLE=1

LIBS=("$WORK"/native-runtimes/*/lib)
"${CXX:-c++}" -std=c++17 -O2 -I"$LLAMA/include" -I"$LLAMA/ggml/include" -I"$LLAMA/src" \
    "$LLAMA/src/skippy/tests/receipt_digest.cpp" -o "$WORK/receipt-digest" \
    -L"${LIBS[0]}" -Wl,-rpath,"${LIBS[0]}" -Wl,-rpath-link,"${LIBS[0]}" -lllama -lggml -lggml-base
"$WORK/receipt-digest" || die "the Vulkan receipt digests are wrong or missing"

server=""
stop_server() {
    [[ -z "$server" ]] && return
    kill "$server" 2>/dev/null || true
    wait "$server" 2>/dev/null || true
    server=""
}
trap stop_server EXIT

# complete MODEL LOG PROMPT... -- SERVE_ARGS...; prints one line per prompt.
complete() {
    local model="$1" log="$2" port prompt
    shift 2
    local -a prompts=()
    while [[ "$1" != -- ]]; do prompts+=("$1"); shift; done
    shift
    port="$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')"
    "$SKIPPY" --runtime-bundle "$WORK/native-runtimes" --runtime-selection vulkan \
        serve --model-path "$WORK/models/$model.gguf" --bind-addr "127.0.0.1:$port" \
        --ctx-size 256 "$@" >"$log" 2>&1 &
    server=$!
    for _ in $(seq 120); do
        curl -sf --noproxy '*' -m 2 "http://127.0.0.1:$port/v1/models" >/dev/null && break
        kill -0 "$server" 2>/dev/null || { tail -n 40 "$log" >&2; die "server exited for $model"; }
        sleep 1
    done
    for prompt in "${prompts[@]}"; do
        curl -sf --noproxy '*' -m 120 "http://127.0.0.1:$port/v1/completions" \
            -H 'content-type: application/json' \
            -d "{\"model\":\"$model\",\"prompt\":\"$prompt\",\"max_tokens\":$TOKENS,\"temperature\":0}" |
            python3 -c 'import json, sys
r = json.load(sys.stdin)
text = r["choices"][0]["text"]
assert text and r["usage"]["completion_tokens"] == int(sys.argv[1]), r
print(json.dumps(text))' "$TOKENS" ||
            { tail -n 40 "$log" >&2; die "completion failed for $model"; }
    done
    stop_server
}

for model in llama-dense llama-moe; do
    vulkan="$(complete "$model" "$WORK/$model-vulkan.log" hello "the quick" -- --n-gpu-layers 99)"
    grep -Eq 'Vulkan0 model buffer size' "$WORK/$model-vulkan.log" ||
        die "$model did not load on the Vulkan device"
    grep -Eq 'offloaded ([0-9]+)/\1 layers to GPU' "$WORK/$model-vulkan.log" ||
        die "$model did not put every layer on the Vulkan device"
    cpu="$(complete "$model" "$WORK/$model-cpu.log" hello "the quick" -- --n-gpu-layers 0 --device CPU)"
    [[ "$vulkan" == "$cpu" ]] ||
        die "$model differs between lavapipe and CPU: $vulkan != $cpu"
    echo "$model: lavapipe matches CPU"
done
