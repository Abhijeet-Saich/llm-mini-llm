"""
Steps 5-6: run training scripts on a Modal GPU.

Always launch with --detach. The run is started with .spawn(), so it belongs
to Modal, not to your terminal: closing the laptop can't cancel it.
Pick the GPU with MINI_LLM_GPU (default H100), e.g. MINI_LLM_GPU=A100-80GB.

Pretraining (Step 5):
    modal run --detach modal_app/train_modal.py --args "--preset large --out-dir /vol/checkpoints/large --compile"
The 1B model, on the 20B-token data:
    modal run --detach modal_app/train_modal.py --data fineweb20b --args "--preset xl --out-dir /vol/checkpoints/xl --compile"

Chat tuning (Step 6):
    modal run --detach modal_app/train_modal.py --script scripts.sft --args "--init /vol/checkpoints/rehearsal/ckpt.pt --out-dir /vol/checkpoints/rehearsal-sft"

Pretraining runs longer than Modal's 24h limit continue on their own: just
before the limit the script saves and exits, and this function starts a fresh
24h call with --resume (up to MAX_HOPS times). To resume by hand instead, rerun
the same command with --resume added to --args.

Watch the logs:  modal app logs <app ID>
"""

import os

import modal

app = modal.App("mini-llm-train")

TIMEOUT = 24 * 60 * 60     # Modal's maximum for one call
SAFETY_MARGIN = 30 * 60    # time left for the final save, Volume commit and handoff
EXIT_TIME_LIMIT = 75       # must match scripts/pretrain.py
MAX_HOPS = 5               # at most 6 x 24h calls in a chain, so a bug can't loop forever
volume = modal.Volume.from_name("mini-llm")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "numpy", "regex", "tqdm", "datasets")
    .add_local_dir("minillm", remote_path="/root/minillm")
    .add_local_dir("scripts", remote_path="/root/scripts")
)


@app.function(
    image=image,
    gpu=os.environ.get("MINI_LLM_GPU", "H100"),   # pick the GPU from the command line
    cpu=8,                                         # for data loading and tokenizing (SFT)
    volumes={"/vol": volume},
    memory=65536,                                  # 64 GB RAM
    timeout=TIMEOUT,                               # Modal's maximum: 24 hours
    secrets=[modal.Secret.from_name("huggingface")],   # SFT downloads its dataset
)
def train(args: str, script: str = "scripts.pretrain", data: str = "fineweb", hop: int = 0):
    import shlex
    import shutil
    import subprocess
    import threading
    import time

    call_start = time.time()
    extra = ["--tokenizer", "/vol/data/tokenizer.json"]
    if script == "scripts.pretrain":
        # Pretraining reads thousands of random windows per step: much faster
        # from this machine's own disk than from the network Volume.
        t0 = time.time()
        shutil.copytree(f"/vol/data/{data}", "/tmp/data", dirs_exist_ok=True)
        print(f"copied /vol/data/{data} to local disk in {time.time() - t0:.0f}s", flush=True)
        extra += ["--data-dir", "/tmp/data"]
        # Stop cleanly before Modal kills us, so no work since the last save is lost.
        budget = TIMEOUT - SAFETY_MARGIN - (time.time() - call_start)
        extra += ["--time-limit-hours", f"{budget / 3600:.3f}"]

    # Every 5 minutes, save what's been written to /vol (checkpoints, logs).
    stop = threading.Event()

    def commit_regularly():
        while not stop.wait(300):
            volume.commit()

    threading.Thread(target=commit_regularly, daemon=True).start()

    cmd = ["python", "-u", "-m", script] + extra + shlex.split(args)
    print("running:", " ".join(cmd), flush=True)
    try:
        result = subprocess.run(cmd, cwd="/root")
    finally:
        stop.set()
        volume.commit()

    if result.returncode == EXIT_TIME_LIMIT:
        if hop >= MAX_HOPS:
            raise RuntimeError(f"hit the time limit {hop + 1} times in a row; not continuing. "
                               "Resume by hand with --resume.")
        next_args = args if "--resume" in shlex.split(args) else args + " --resume"
        call = train.spawn(next_args, script, data, hop + 1)
        print(f"out of time for this call; continuing in a new call (hop {hop + 1}, "
              f"call id: {call.object_id}) with: {next_args}", flush=True)
    elif result.returncode != 0:
        raise subprocess.CalledProcessError(result.returncode, cmd)


@app.local_entrypoint()
def main(args: str = "--preset rehearsal --out-dir /vol/checkpoints/rehearsal --compile",
         script: str = "scripts.pretrain", data: str = "fineweb"):
    # spawn = start the run and DON'T wait for it, so nothing on your laptop
    # is connected to it afterwards.
    call = train.spawn(args, script, data)
    print(f"started {script} in the background (call id: {call.object_id})")
    print("if you used --detach, it's safe to close the laptop. Logs: modal app logs <app ID>")