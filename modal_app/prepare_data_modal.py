"""
Step 5a: Tokenize FineWeb-Edu on Modal and save the shards to the Volume.

Always launch with --detach. The job is started with .spawn(), so closing
the laptop can't cancel it.

The 1B model's data (20B tokens from the bigger sample, in its own folder,
so the 320M model's data stays untouched):
    modal run --detach modal_app/prepare_data_modal.py --sample sample-100BT --out fineweb20b --max-tokens 20000000000

Quick test first (20M tokens, a few minutes):
    modal run --detach modal_app/prepare_data_modal.py --sample sample-100BT --out fineweb-test --max-tokens 20000000
"""

import modal

app = modal.App("mini-llm-data")
volume = modal.Volume.from_name("mini-llm", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy", "regex", "tqdm", "datasets")
    .add_local_dir("minillm", remote_path="/root/minillm")
    .add_local_dir("scripts", remote_path="/root/scripts")
    .add_local_file("data/tokenizer.json", remote_path="/root/tokenizer.json")
)


@app.function(
    image=image,
    volumes={"/vol": volume},          # the Volume appears as the folder /vol
    cpu=32,                            # 32 cores = 32 tokenizer workers
    memory=32768,                      # 32 GB RAM
    timeout=12 * 60 * 60,              # stop after 12 hours no matter what
    secrets=[modal.Secret.from_name("huggingface")],
)
def prepare(max_tokens: int, val_tokens: int, sample: str, out: str):
    import os
    import shutil
    import subprocess

    os.makedirs("/vol/data", exist_ok=True)
    # The SAME tokenizer as before: every model in this project shares it.
    shutil.copy("/root/tokenizer.json", "/vol/data/tokenizer.json")

    subprocess.run(
        [
            "python", "-m", "scripts.prepare_data",
            "--tokenizer", "/vol/data/tokenizer.json",
            "--out-dir", f"/vol/data/{out}",
            "--sample", sample,
            "--max-tokens", str(max_tokens),
            "--val-tokens", str(val_tokens),
            "--workers", "32",
        ],
        cwd="/root",
        check=True,     # if prepare_data.py fails, fail loudly here too
    )
    volume.commit()     # make sure everything written to /vol is saved

    files = sorted(os.listdir(f"/vol/data/{out}"))
    print(f"\n{len(files)} shard files in /vol/data/{out}: {files[0]} ... {files[-1]}")


@app.local_entrypoint()
def main(max_tokens: int = 20_000_000_000, val_tokens: int = 10_000_000,
         sample: str = "sample-100BT", out: str = "fineweb20b"):
    # spawn = start and DON'T wait, so the laptop can't cancel it.
    call = prepare.spawn(max_tokens, val_tokens, sample, out)
    print(f"started tokenizing into /vol/data/{out} in the background (call id: {call.object_id})")
    print("if you used --detach, it's safe to close the laptop. Logs: modal app logs <app ID>")