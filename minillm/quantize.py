"""
Optional int8 quantization for running on a CPU.

Dynamic quantization stores each nn.Linear's weights as int8 (4x smaller than
float32) and quantizes the activations on the fly. On CPUs the int8 matrix
multiplies are much faster, at a small cost in accuracy.

Modes:
    none            leave the model as it is
    int8            every nn.Linear, including the output head (lm_head)
    int8-keephead   every nn.Linear EXCEPT lm_head, which stays float32 and stays
                    tied to the token embedding (wte). The head picks the next
                    token out of 16,384, so its precision matters most for which
                    word wins; it is also only one matrix, so keeping it in
                    float32 costs little speed.
"""

import gc
import platform
import warnings

import torch
import torch.nn as nn

MODES = ("none", "int8", "int8-keephead")

# The int8 kernels come from a "quantized engine": x86/fbgemm on Intel/AMD CPUs,
# qnnpack on ARM (Apple Silicon, Raspberry Pi, AWS Graviton).
ENGINES_BY_MACHINE = {
    "x86_64": ("x86", "fbgemm"), "amd64": ("x86", "fbgemm"),
    "arm64": ("qnnpack",), "aarch64": ("qnnpack",),
}


def select_engine():
    """Choose the quantized engine for this CPU from the ones this PyTorch build
    supports, set it, and return its name (None if there is none)."""
    supported = torch.backends.quantized.supported_engines
    preferred = ENGINES_BY_MACHINE.get(platform.machine().lower(), ())
    for engine in (*preferred, "x86", "fbgemm", "qnnpack"):
        if engine in supported:
            torch.backends.quantized.engine = engine
            return engine
    return None


def quantize_linear_layers(module):
    """Dynamic int8 quantization of every nn.Linear inside `module`, in place."""
    # Newer PyTorch (e.g. 2.15) still runs torch.ao.quantization but warns that it
    # is deprecated in favour of the separate `torchao` package. Silence just those
    # warnings so they don't fill the server log on every start; see the open
    # question about migrating to torchao.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*torch.ao.quantization is deprecated.*")
        warnings.filterwarnings("ignore", message=".*quantize_per_tensor.*deprecated.*")
        return torch.ao.quantization.quantize_dynamic(module, {nn.Linear}, dtype=torch.qint8,
                                                      inplace=True)


def check_mode(mode):
    if mode not in MODES:
        raise ValueError(f"quantize mode must be one of {MODES}, not {mode!r}")


def quantize_model(model, mode):
    """Quantize an already-loaded float model IN PLACE and return it. Only
    meaningful on CPU. (minillm.weights.load_exported can instead quantize
    block by block WHILE loading, which needs much less memory.)"""
    check_mode(mode)
    if mode == "none":
        return model
    select_engine()
    if mode == "int8":
        model = quantize_linear_layers(model)
    else:  # int8-keephead: quantize the blocks one by one; lm_head is never touched
        for block in model.blocks:
            quantize_linear_layers(block)
        assert model.lm_head.weight is model.wte.weight, "lm_head must stay tied to wte"
    # The float32 Linear weights that were replaced are unreferenced now: free them.
    gc.collect()
    return model
