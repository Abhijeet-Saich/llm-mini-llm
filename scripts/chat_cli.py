"""
Step 7: chat with your model in the terminal.

Run from the mini-llm/ root:
    python -m scripts.chat_cli --ckpt checkpoints/large-sft/ckpt.pt

While chatting:  /reset = start a new conversation,  /quit = exit
Speed test:      python -m scripts.chat_cli --ckpt checkpoints/large-sft/ckpt.pt --benchmark
"""

import argparse
import time

import torch

from minillm.chat_format import render_for_reply
from minillm.model import GPT, GPTConfig
from minillm.tokenizer import Tokenizer


def load_model(path, device):
    ckpt = torch.load(path, map_location=device)
    model = GPT(GPTConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def benchmark(model, tok, device, n_tokens=100):
    """Write the same number of tokens with and without the KV cache, and time both."""
    ids = render_for_reply(tok, [{"role": "user", "content": "Tell me about the history of Rome."}])
    idx = torch.tensor([ids], device=device)
    for use_cache in (False, True):
        t0 = time.time()
        out = model.generate(idx, n_tokens, temperature=0, use_cache=use_cache)
        dt = time.time() - t0
        n = out.size(1) - idx.size(1)
        label = "with KV cache   " if use_cache else "without KV cache"
        print(f"{label}: {n} tokens in {dt:5.1f}s = {n / dt:5.1f} tokens/sec")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/large-sft/ckpt.pt")
    p.add_argument("--tokenizer", default="data/tokenizer.json")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--max-new-tokens", type=int, default=400)
    p.add_argument("--benchmark", action="store_true")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = Tokenizer.load(args.tokenizer)
    model = load_model(args.ckpt, device)
    stop = tok.special["<|assistant_end|>"]
    block_size = model.config.block_size
    print(f"loaded {args.ckpt} ({model.num_params():,} parameters) on {device}")

    if args.benchmark:
        benchmark(model, tok, device)
        return

    print("type a message. /reset = new conversation, /quit = exit")
    history = []
    while True:
        try:
            user = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user == "/quit":
            break
        if user == "/reset":
            history = []
            print("(conversation cleared)")
            continue

        history.append({"role": "user", "content": user})
        ids = render_for_reply(tok, history)

        # The model can only see block_size tokens. If the conversation plus room
        # for a reply doesn't fit, forget the oldest exchange (one question + answer).
        while len(ids) + args.max_new_tokens > block_size and len(history) > 1:
            history = history[2:]
            ids = render_for_reply(tok, history)
            print(f"(forgot the oldest messages to fit the {block_size}-token memory)")
        room = min(args.max_new_tokens, block_size - len(ids))
        if room <= 0:
            history.pop()
            print("(that message is too long for the model's memory, try a shorter one)")
            continue

        print("Model: ", end="", flush=True)
        idx = torch.tensor([ids], device=device)
        reply, shown = [], ""
        t0 = time.time()
        for next_id in model.generate_stream(idx, room, args.temperature, args.top_k, stop_token=stop):
            token = next_id.item()
            if token == stop:
                break
            reply.append(token)
            # Decode everything so far and print only the new part. One character
            # (like an emoji) can be split across tokens; until all its pieces have
            # arrived it decodes as "\ufffd", so wait before printing it.
            text = tok.decode(reply)
            if not text.endswith("\ufffd"):
                print(text[len(shown):], end="", flush=True)
                shown = text
        dt = time.time() - t0
        print(f"\n({len(reply)} tokens, {len(reply) / max(dt, 1e-9):.1f} tokens/sec)")
        history.append({"role": "assistant", "content": tok.decode(reply)})


if __name__ == "__main__":
    main()