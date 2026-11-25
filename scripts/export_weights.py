"""
Export a training checkpoint as a small, shareable folder (see minillm/weights.py):
weights only, in bfloat16, as model.safetensors + config.json + tokenizer.json.

Run from the mini-llm/ root:
    python -m scripts.export_weights --ckpt checkpoints/xl-sft/ckpt.pt --out export/mini-llm-1b-chat

Load it back with:
    from minillm.weights import load_exported
    model, tok = load_exported("export/mini-llm-1b-chat")
"""

import argparse
import os

import torch

from minillm.weights import save_exported


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="training checkpoint (ckpt.pt)")
    p.add_argument("--tokenizer", default="data/tokenizer.json")
    p.add_argument("--out", required=True, help="folder to write")
    args = p.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu")
    n_params = save_exported(ckpt["model"], ckpt["config"], args.tokenizer, args.out)
    size = os.path.getsize(os.path.join(args.out, "model.safetensors"))

    print(f"exported {args.ckpt} (step {ckpt.get('step', '?')}) to {args.out}")
    print(f"parameters: {n_params:,}")
    print(f"config: {ckpt['config']}")
    print(f"model.safetensors: {size / 1e9:.2f} GB (bfloat16)")


if __name__ == "__main__":
    main()
