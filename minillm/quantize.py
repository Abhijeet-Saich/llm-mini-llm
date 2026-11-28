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
import warnings

import torch
import torch.nn as nn

MODES = ("none", "int8", "int8-keephead")


def quantize_model(model, mode):
    """Quantize `model` IN PLACE (no float32 copy of the whole model is made)
    and return it. Only meaningful on CPU."""
    if mode not in MODES:
        raise ValueError(f"quantize mode must be one of {MODES}, not {mode!r}")
    if mode == "none":
        return model
    # Newer PyTorch (e.g. 2.15) still runs torch.ao.quantization but warns that it
    # is deprecated in favour of the separate `torchao` package. Silence just those
    # warnings so they don't fill the server log on every start; see the open
    # question about migrating to torchao.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*torch.ao.quantization is deprecated.*")
        warnings.filterwarnings("ignore", message=".*quantize_per_tensor.*deprecated.*")
        if mode == "int8":
            model = torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8,
                                                           inplace=True)
        else:  # int8-keephead: quantize the blocks one by one; lm_head is never touched
            for block in model.blocks:
                torch.ao.quantization.quantize_dynamic(block, {nn.Linear}, dtype=torch.qint8,
                                                       inplace=True)
            assert model.lm_head.weight is model.wte.weight, "lm_head must stay tied to wte"
    # The float32 Linear weights that were replaced are unreferenced now: free them.
    gc.collect()
    return model
