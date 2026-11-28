"""
Blind comparison: does int8-keephead quantization make the replies worse?

For 20 everyday prompts, generate a reply with the float32 model ("none") and
with "int8-keephead" (greedy, stop token on, max 120 new tokens). For each
prompt the two replies are shuffled into "A" and "B" at random, so you can judge
them without knowing which is which.

Run from the mini-llm/ root:
    python -m scripts.blind_compare --model-dir export/mini-llm-1b-chat

Writes:
    results/blind_compare.md         prompts + replies A/B + a "Better:" line to fill in
    results/blind_compare_key.json   which of A/B was which (don't open it until you're done)
"""

import argparse
import gc
import json
import os
import random
import time

import torch

from minillm.chat_format import render_for_reply
from minillm.quantize import quantize_model
from minillm.weights import load_exported

MODES = ("none", "int8-keephead")

PROMPTS = [
    # facts
    "What is the tallest mountain in the world?",
    "Who wrote Romeo and Juliet?",
    "How many planets are in our solar system?",
    "What is photosynthesis?",
    # how-to
    "How do I boil an egg?",
    "How can I improve my handwriting?",
    "How do I make a cup of tea?",
    "What's a good way to start learning to code?",
    # explanations
    "Why is the sky blue?",
    "Explain how a vaccine works in simple words.",
    "What causes the seasons on Earth?",
    "How does a refrigerator keep food cold?",
    # short creative
    "Write a short poem about the ocean.",
    "Tell me a short story about a brave cat.",
    "Give me three names for a coffee shop.",
    "Write a haiku about autumn.",
    # advice
    "How can I sleep better at night?",
    "Give me some tips for a job interview.",
    "How do I stay motivated when exercising?",
    "What should I do if I feel stressed about exams?",
]


def generate_all(model_dir, mode, max_new_tokens):
    model, tok = load_exported(model_dir)
    model = quantize_model(model, mode)
    stop = tok.special["<|assistant_end|>"]
    replies = []
    t0 = time.time()
    for i, prompt in enumerate(PROMPTS, 1):
        idx = torch.tensor([render_for_reply(tok, [{"role": "user", "content": prompt}])])
        out = model.generate(idx, max_new_tokens, temperature=0, stop_token=stop)
        new = [t for t in out[0, idx.size(1):].tolist() if t != stop]
        replies.append(tok.decode(new).strip())
        print(f"  [{mode}] {i}/{len(PROMPTS)} done", flush=True)
    print(f"{mode}: {len(PROMPTS)} replies in {time.time() - t0:.0f}s", flush=True)
    del model
    gc.collect()
    return replies


def quote(text):
    return "\n".join("> " + line if line else ">" for line in (text or "(empty reply)").split("\n"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", required=True)
    p.add_argument("--max-new-tokens", type=int, default=120)
    p.add_argument("--out-dir", default="results")
    args = p.parse_args()

    replies = {mode: generate_all(args.model_dir, mode, args.max_new_tokens) for mode in MODES}

    rng = random.SystemRandom()            # not seeded: nobody can predict the order
    key, sections = {}, []
    for i, prompt in enumerate(PROMPTS, 1):
        order = list(MODES)
        rng.shuffle(order)
        key[str(i)] = {"A": order[0], "B": order[1]}
        a, b = (replies[m][i - 1] for m in order)
        sections.append(f"## {i}. {prompt}\n\n**A**\n\n{quote(a)}\n\n**B**\n\n{quote(b)}\n\n"
                        f"Better: A / B / tie\n")

    os.makedirs(args.out_dir, exist_ok=True)
    md = os.path.join(args.out_dir, "blind_compare.md")
    with open(md, "w") as f:
        f.write("# Blind comparison: float32 vs int8-keephead\n\n"
                f"{len(PROMPTS)} prompts, greedy decoding, stop token on, at most "
                f"{args.max_new_tokens} new tokens. For each prompt, A and B are the two models in a "
                "random order. Mark the better reply (or tie) on each \"Better:\" line, then check "
                "`blind_compare_key.json`.\n\n" + "\n---\n\n".join(sections))
    with open(os.path.join(args.out_dir, "blind_compare_key.json"), "w") as f:
        json.dump(key, f, indent=1)
    print(f"wrote {md} and the key ({len(PROMPTS)} prompts)")


if __name__ == "__main__":
    main()
