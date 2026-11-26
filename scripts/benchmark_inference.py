"""
How fast does an exported model generate on this machine, with and without
int8 quantization?

Run from the mini-llm/ root:
    python -m scripts.benchmark_inference --model-dir export/mini-llm-1b-chat
    python -m scripts.benchmark_inference --model-dir export/mini-llm-1b-chat --quantize int8

For each of 3 fixed prompts: generate 100 tokens greedily (temperature 0, no
stop token, so every run does the same amount of work), then print tokens/sec,
peak RAM and the first 40 generated tokens. --save-ids writes the generated ids
to a JSON file so two runs can be compared token by token.
"""

import argparse
import json
import resource
import sys
import time

import torch

from minillm.chat_format import render_for_reply
from minillm.weights import load_exported

PROMPTS = [
    "What is the capital of France?",
    "Explain what a black hole is in simple words.",
    "Give me three tips for staying focused while studying.",
]


def peak_ram_gb():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # ru_maxrss is in bytes on macOS, in kilobytes on Linux.
    return peak / 1e9 if sys.platform == "darwin" else peak * 1024 / 1e9


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", required=True)
    p.add_argument("--quantize", choices=["none", "int8"], default="none")
    p.add_argument("--new-tokens", type=int, default=100)
    p.add_argument("--threads", type=int, default=0, help="torch threads; 0 = PyTorch's default")
    p.add_argument("--save-ids", help="write the generated token ids to this JSON file")
    args = p.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    t0 = time.time()
    model, tok = load_exported(args.model_dir)
    if args.quantize == "int8":
        model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    print(f"loaded {args.model_dir} (quantize={args.quantize}) in {time.time() - t0:.1f}s, "
          f"{torch.get_num_threads()} threads")

    # Warm-up: the first call pays one-time costs (memory allocation, kernel setup).
    warm = torch.tensor([render_for_reply(tok, [{"role": "user", "content": "Hi"}])])
    model.generate(warm, 5, temperature=0)

    results, total_tokens, total_time = [], 0, 0.0
    for prompt in PROMPTS:
        idx = torch.tensor([render_for_reply(tok, [{"role": "user", "content": prompt}])])
        t0 = time.time()
        out = model.generate(idx, args.new_tokens, temperature=0)
        dt = time.time() - t0
        new = out[0, idx.size(1):].tolist()
        total_tokens += len(new)
        total_time += dt
        results.append({"prompt": prompt, "ids": new, "tokens_per_sec": len(new) / dt})
        print(f"\n{prompt!r}: {len(new)} tokens in {dt:.1f}s = {len(new) / dt:.2f} tokens/sec")
        print(f"  first 40 tokens: {tok.decode(new[:40])!r}")

    print(f"\naverage: {total_tokens / total_time:.2f} tokens/sec")
    print(f"peak RAM: {peak_ram_gb():.2f} GB")
    if args.save_ids:
        with open(args.save_ids, "w") as f:
            json.dump({"quantize": args.quantize, "results": results,
                       "tokens_per_sec": total_tokens / total_time, "peak_ram_gb": peak_ram_gb()}, f)


if __name__ == "__main__":
    main()
