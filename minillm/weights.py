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

import gc
import json
import os
import shutil
import struct

import torch
from safetensors.torch import save_file

from minillm.model import GPT, GPTConfig
from minillm.quantize import check_mode, quantize_linear_layers, select_engine
from minillm.tokenizer import Tokenizer

# lm_head.weight is the SAME matrix as wte.weight (weight tying), so it is
# stored once, under wte.weight. GPT() re-creates the tie when built.
TIED_KEY = "lm_head.weight"

SAFETENSORS_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32,
                      "F64": torch.float64, "I64": torch.int64, "I32": torch.int32}


class SafetensorsReader:
    """Reads one tensor at a time from a .safetensors file with ordinary file reads.

    (safetensors' own safe_open memory-maps the whole file, and every page it
    touches counts as this process's memory: +1.9 GB at the peak for our model.)
    The format is simple: 8 bytes = header length N, N bytes of JSON
    {name: {dtype, shape, data_offsets}}, then the raw little-endian data."""

    def __init__(self, path):
        self.file = open(path, "rb")
        (n,) = struct.unpack("<Q", self.file.read(8))
        self.header = json.loads(self.file.read(n))
        self.header.pop("__metadata__", None)
        self.data_start = 8 + n

    def keys(self):
        return self.header.keys()

    def shape(self, key):
        return self.header[key]["shape"]

    def get(self, key):
        info = self.header[key]
        start, end = info["data_offsets"]
        self.file.seek(self.data_start + start)
        data = bytearray(self.file.read(end - start))
        return torch.frombuffer(data, dtype=SAFETENSORS_DTYPES[info["dtype"]]).reshape(info["shape"])

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.file.close()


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


def load_exported(folder, device="cpu", dtype=torch.float32, quantize="none"):
    """Load an exported folder. Returns (model, tokenizer), model in eval mode.

    dtype: the weights are stored as bfloat16; float32 (the default) is the
    safe choice on CPU, torch.bfloat16 halves memory on a GPU.
    quantize: "none", "int8" or "int8-keephead" (see minillm/quantize.py; CPU only).

    Memory: the model is first built on the "meta" device (shapes only, no memory),
    then filled in one piece at a time straight from the file: the embeddings,
    then each transformer block, which is converted to `dtype` and (if quantizing)
    turned into int8 before the next block is read. So the whole float32 model
    never exists at once. model.n_params is the parameter count of the float model."""
    check_mode(quantize)
    with open(os.path.join(folder, "config.json")) as f:
        config = GPTConfig(**json.load(f))
    with torch.device("meta"):
        model = GPT(config)                 # no weights allocated yet

    path = os.path.join(folder, "model.safetensors")
    with SafetensorsReader(path) as f:
        keys = set(f.keys())
        expected = set(model.state_dict()) - {TIED_KEY}
        if keys != expected:
            raise ValueError(f"weights don't match the config: missing={sorted(expected - keys)}, "
                             f"unexpected={sorted(keys - expected)}")
        # lm_head shares wte's matrix, so the file holds each parameter once.
        n_params = sum(_numel(f.shape(k)) for k in keys)

        def fill(module, prefix):
            """Read every tensor under `prefix` and put it into `module` as is."""
            part = {k[len(prefix):]: f.get(k).to(device=device, dtype=dtype)
                    for k in keys if k.startswith(prefix)}
            module.load_state_dict(part, strict=True, assign=True)

        if quantize != "none":
            select_engine()
        fill(model.wte, "wte.")
        fill(model.wpe, "wpe.")
        for i, block in enumerate(model.blocks):
            fill(block, f"blocks.{i}.")
            if quantize != "none":
                quantize_linear_layers(block)
                # The replaced float32 Linear modules sit in reference cycles: free
                # them NOW, or every block's float32 weights pile up until the end.
                gc.collect()
        fill(model.ln_f, "ln_f.")

    # assign=True replaced wte.weight with a new tensor: tie lm_head to it again.
    model.lm_head.weight = model.wte.weight
    if quantize == "int8":
        quantize_linear_layers(model)        # only lm_head is still a float nn.Linear
    leftover = [n for n, t in [*model.named_parameters(), *model.named_buffers()] if t.is_meta]
    if leftover:
        raise ValueError(f"these weights were never loaded: {leftover}")
    gc.collect()
    model.eval()
    model.n_params = n_params
    tok = Tokenizer.load(os.path.join(folder, "tokenizer.json"))
    return model, tok


def load_exported_full(folder, dtype=torch.float32, quantize="none"):
    """The previous loader, kept as a reference for tests and benchmarks: build the
    whole float model, load the whole file, then quantize. Same result as
    load_exported, but peaks at file + float32 model in memory."""
    from safetensors.torch import load_file

    from minillm.quantize import quantize_model

    with open(os.path.join(folder, "config.json")) as f:
        config = GPTConfig(**json.load(f))
    model = GPT(config)
    missing, unexpected = model.load_state_dict(load_file(os.path.join(folder, "model.safetensors")),
                                                strict=False)
    if unexpected or set(missing) - {TIED_KEY}:
        raise ValueError(f"weights don't match the config: missing={missing}, unexpected={unexpected}")
    model.to(dtype=dtype).eval()
    model.n_params = model.num_params()
    model = quantize_model(model, quantize)
    return model, Tokenizer.load(os.path.join(folder, "tokenizer.json"))


def _numel(shape):
    n = 1
    for d in shape:
        n *= d
    return n
