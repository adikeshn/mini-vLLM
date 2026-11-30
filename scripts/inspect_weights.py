"""Print every tensor name and shape in a checkpoint. Run once before changing model code: the printout is your map.

Usage: python scripts/inspect_weights.py [repo_id]
"""
import sys

from safetensors import safe_open

from minivllm import download


def print_weight_map(model_dir: str) -> None:
    safe_t = model_dir + "/model.safetensors"

    with safe_open(safe_t, framework="pt", device="cpu") as f:
        for key in f.keys():
            shape = f.get_slice(key).get_shape()
            print(f"{key}: {shape}")


if __name__ == "__main__":
    model_dir = download(sys.argv[1]) if len(sys.argv) > 1 else download()
    print_weight_map(model_dir)
