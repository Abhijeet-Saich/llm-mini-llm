"""
Checks for Step 3, Part 2 (attention).
Run from the mini-llm/ root:  python -m pytest tests/test_attention.py -q
"""

import pytest
import torch

from minillm.model import CausalSelfAttention, GPTConfig


@pytest.fixture
def attn():
    torch.manual_seed(0)
    return CausalSelfAttention(GPTConfig(n_embd=64, n_head=4))


@pytest.fixture
def x():
    torch.manual_seed(1)
    return torch.randn(2, 8, 64)   # 2 sequences, 8 positions, 64 numbers per position


def test_fast_matches_readable(attn, x):
    """The optimized kernel and the step-by-step version give the same answer."""
    attn.use_flash = True
    fast = attn(x)
    attn.use_flash = False
    slow = attn(x)
    assert (fast - slow).abs().max().item() < 1e-5


@pytest.mark.parametrize("use_flash", [True, False])
def test_no_peeking_at_the_future(attn, x, use_flash):
    """Changing ONLY the last position's input leaves every earlier output exactly
    unchanged, and does change the last one."""
    attn.use_flash = use_flash
    x2 = x.clone()
    x2[:, -1] = torch.randn(2, 64)
    out1, out2 = attn(x), attn(x2)
    assert torch.equal(out1[:, :-1], out2[:, :-1])
    assert not torch.allclose(out1[:, -1], out2[:, -1])


def test_attention_weights_are_causal_and_normalized(attn):
    attn.use_flash = False                    # only the readable version keeps the weights
    attn(torch.randn(3, 5, 64))
    w = attn.att_weights                      # (B, n_head, T, T)
    assert w.shape == (3, 4, 5, 5)
    # Each row (one position looking back) is a probability distribution...
    assert torch.allclose(w.sum(dim=-1), torch.ones(3, 4, 5), atol=1e-6)
    # ...over positions 0..i only: everything above the diagonal is exactly 0.
    above = torch.ones(5, 5, dtype=torch.bool).triu(diagonal=1)
    assert (w[..., above] == 0).all()
    assert (w[..., ~above] > 0).all()
