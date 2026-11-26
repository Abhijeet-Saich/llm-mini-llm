"""
Exported model folders: weights only, ready to share and run.

A training checkpoint (ckpt.pt) is a pickle made for resuming training. An
exported folder is what you publish instead:

    model.safetensors   the weights in bfloat16 (half the size of float32,
                        and safetensors can't run code when loaded, unlike pickle)
    config.json         the GPTConfig numbers (layers, width, context, ...)
    tokenizer.json      the tokenizer the model was trained with

Made by scripts/export_weights.py, loaded with load_exported() below.
"""

import json
import os
import shutil

import torch
from safetensors.torch import load_file, save_file

from minillm.model import GPT, GPTConfig
from minillm.tokenizer import Tokenizer

# lm_head.weight is the SAME matrix as wte.weight (weight tying), so it is
# stored once, under wte.weight. GPT() re-creates the tie when built.
TIED_KEY = "lm_head.weight"


def save_exported(state, config, tokenizer_path, folder):
    """Write an exported folder. state: a model state_dict; config: a dict of
    GPTConfig fields. Returns the number of parameters saved."""
    # A torch.compile'd model saves its weights with this prefix; drop it.
    state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
    # Tied weights: keep only wte.weight (safetensors refuses shared tensors).
    state.pop(TIED_KEY, None)
    state = {k: v.detach().to("cpu", torch.bfloat16).contiguous() for k, v in state.items()}

    os.makedirs(folder, exist_ok=True)
    save_file(state, os.path.join(folder, "model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(folder, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    shutil.copy(tokenizer_path, os.path.join(folder, "tokenizer.json"))
    # safetensors writes its file as owner-only (0o600); make all three readable
    # by everyone, e.g. by a different user inside a Docker container.
    for name in ("model.safetensors", "config.json", "tokenizer.json"):
        os.chmod(os.path.join(folder, name), 0o644)
    return sum(v.numel() for v in state.values())


def load_exported(folder, device="cpu", dtype=torch.float32):
    """Load an exported folder. Returns (model, tokenizer), model in eval mode.

    dtype: the weights are stored as bfloat16; float32 (the default) is the
    safe choice on CPU, torch.bfloat16 halves memory on a GPU."""
    with open(os.path.join(folder, "config.json")) as f:
        config = GPTConfig(**json.load(f))
    model = GPT(config)
    state = load_file(os.path.join(folder, "model.safetensors"))
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or set(missing) - {TIED_KEY}:
        raise ValueError(f"weights don't match the config: missing={missing}, unexpected={unexpected}")
    model.to(device=device, dtype=dtype).eval()
    tok = Tokenizer.load(os.path.join(folder, "tokenizer.json"))
    return model, tok
