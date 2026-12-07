#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 || ! -x "$1/python.sh" ]]; then
    printf 'Usage: %s /path/to/Isaac-Sim [python3.10]\n' "$0" >&2
    exit 2
fi
isaac_dir="$(cd -- "$1" && pwd)"
base_python="${2:-python3.10}"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

fetch() {
    local url="$1" destination="$2"
    if [[ ! -s "$destination" ]]; then
        mkdir -p -- "$(dirname -- "$destination")"
        curl -fLsS --retry 3 --connect-timeout 15 "$url" -o "$destination.part"
        mv -- "$destination.part" "$destination"
    fi
}

robot=piper_girpper_D435
robot_url="https://raw.githubusercontent.com/agilexrobotics/agx_arm_sim/10eb262ca3456da124c9eac08410277eece9b319/agx_arm_description/urdf/USD/$robot"
fetch "$robot_url/$robot.usd" "assets/$robot/$robot.usd"
for layer in base physics robot sensor; do
    file="${robot}_$layer.usd"
    fetch "$robot_url/configuration/$file" "assets/$robot/configuration/$file"
done

if [[ ! -f third_party/python/pyAgxArm/__init__.py || ! -f third_party/python/can/__init__.py ]]; then
    "$isaac_dir/python.sh" -m pip install --target third_party/python python-can==4.6.1 \
        'pyAgxArm @ https://codeload.github.com/agilexrobotics/pyAgxArm/tar.gz/d90e234ba8e408cfa964b38aa9120b3131fc9f85'
fi

vision_env=envs/text_perception
if [[ ! -x "$vision_env/bin/python" ]]; then
    "$base_python" -m venv "$vision_env"
fi
# A server checkout may reuse an existing vision environment through a symlink.
if [[ ! -L "$vision_env" ]]; then
    "$vision_env/bin/python" -m pip install torch==2.4.1 torchvision==0.19.1 \
        --index-url https://download.pytorch.org/whl/cu121
    "$vision_env/bin/python" -m pip install -r requirements-vision.txt
fi

if [[ ! -f third_party/sam2/sam2/configs/sam2.1/sam2.1_hiera_t.yaml ]]; then
    sam_tmp="$(mktemp -d)"
    trap 'rm -rf -- "$sam_tmp"' EXIT
    fetch 'https://codeload.github.com/facebookresearch/sam2/tar.gz/2b90b9f5ceec907a1c18123530e92e794ad901a4' "$sam_tmp/sam2.tar.gz"
    mkdir -p -- third_party/sam2
    tar -xzf "$sam_tmp/sam2.tar.gz" --strip-components=1 -C third_party/sam2
fi

fetch 'https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt' models/sam2.1_hiera_tiny.pt
dino='https://huggingface.co/IDEA-Research/grounding-dino-tiny/resolve/a2bb814dd30d776dcf7e30523b00659f4f141c71'
for file in config.json preprocessor_config.json tokenizer.json tokenizer_config.json special_tokens_map.json added_tokens.json vocab.txt model.safetensors; do
    fetch "$dino/$file" "models/grounding-dino-tiny/$file"
done

"$isaac_dir/python.sh" -c 'import scipy, PIL'
PYTHONPATH="$PWD/$vision_env/lib/python3.10/site-packages" "$vision_env/bin/python" \
    -c 'import torch, transformers, hydra, iopath; print("Vision CUDA:", torch.cuda.is_available())'
printf 'PiPER USD, SDK and vision models are ready.\n'
