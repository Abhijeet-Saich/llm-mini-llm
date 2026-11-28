"""Server settings, read from environment variables (see load_settings)."""

import os
from dataclasses import dataclass

from minillm.quantize import MODES
from server.guardrails import GUARD_NAMES

# The default safety classifier: see results/guard_eval.md for why.
DEFAULT_GUARD = "horizon"


@dataclass
class Settings:
    model_dir: str | None      # local exported folder; wins over model_repo
    model_repo: str | None     # Hugging Face repo id, e.g. "<user>/mini-llm-1b-chat"
    device: str                # "auto", "cpu" or "cuda"
    quantize: str              # "none", "int8" or "int8-keephead" (see minillm/quantize.py; CPU only)
    torch_threads: int         # CPU threads for PyTorch (TORCH_THREADS; "auto" = see below)
    db_path: str
    max_new_tokens: int
    max_history_messages: int
    cors_origins: list[str]
    guard: str                 # safety classifier: "none", "horizon" or "zlm" (server/guards.json)
    guard_check_every: int     # output check every N generated tokens (and at the end)


def load_settings() -> Settings:
    """Read the environment NOW (called at startup, so tests can set variables first)."""
    db_path = os.environ.get("DB_PATH", "./app_data/chats.db")
    folder = os.path.dirname(os.path.abspath(db_path))
    os.makedirs(folder, exist_ok=True)
    quantize = os.environ.get("QUANTIZE", "none")
    if quantize not in MODES:
        raise ValueError(f"QUANTIZE must be one of {', '.join(MODES)}, not {quantize!r}")
    guard = os.environ.get("GUARD", DEFAULT_GUARD).strip().lower()
    if guard == "qwen3guard":
        raise ValueError("GUARD=qwen3guard is not available: it needs the transformers package, "
                         "which the server doesn't install (see results/guard_eval.md)")
    if guard not in GUARD_NAMES:
        raise ValueError(f"GUARD must be one of {', '.join(GUARD_NAMES)}, not {guard!r}")
    origins = os.environ.get("CORS_ORIGINS", "http://localhost:5173,http://localhost:3000")
    return Settings(
        model_dir=os.environ.get("MODEL_DIR") or None,
        model_repo=os.environ.get("MODEL_REPO") or None,
        device=os.environ.get("DEVICE", "auto"),
        quantize=quantize,
        torch_threads=resolve_threads(os.environ.get("TORCH_THREADS", "auto")),
        db_path=db_path,
        max_new_tokens=int(os.environ.get("MAX_NEW_TOKENS", "300")),
        max_history_messages=int(os.environ.get("MAX_HISTORY_MESSAGES", "8")),
        cors_origins=[o.strip() for o in origins.split(",") if o.strip()],
        guard=guard,
        guard_check_every=int(os.environ.get("GUARD_CHECK_EVERY", "40")),
    )


def resolve_threads(setting: str) -> int:
    """TORCH_THREADS: a number, or "auto" = half the visible CPUs.

    Generating is limited by memory bandwidth, and hyperthreads (2 logical CPUs
    per core) just compete for it: on an 8-core/16-thread CPU, 16 threads gave
    9.7 tokens/s and 8 gave 17. Inside Docker Desktop's VM every logical CPU looks
    like a separate core, so the real core count can't be detected; "auto"
    assumes 2 threads per core."""
    if setting.strip().lower() in ("", "auto"):
        return max(1, (os.cpu_count() or 2) // 2)
    n = int(setting)
    if n < 1:
        raise ValueError(f"TORCH_THREADS must be a positive number or auto, not {setting!r}")
    return n


def resolve_device(setting: str) -> str:
    import torch

    if setting == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if setting not in ("cpu", "cuda"):
        raise ValueError(f"DEVICE must be auto, cpu or cuda, not {setting!r}")
    if setting == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("DEVICE=cuda but no CUDA GPU is available")
    return setting
