"""Server settings, read from environment variables (see load_settings)."""

import os
from dataclasses import dataclass


@dataclass
class Settings:
    model_dir: str | None      # local exported folder; wins over model_repo
    model_repo: str | None     # Hugging Face repo id, e.g. "<user>/mini-llm-1b-chat"
    device: str                # "auto", "cpu" or "cuda"
    quantize: str              # "none" or "int8" (dynamic int8 Linear layers, CPU only)
    db_path: str
    max_new_tokens: int
    max_history_messages: int
    cors_origins: list[str]


def load_settings() -> Settings:
    """Read the environment NOW (called at startup, so tests can set variables first)."""
    db_path = os.environ.get("DB_PATH", "./app_data/chats.db")
    folder = os.path.dirname(os.path.abspath(db_path))
    os.makedirs(folder, exist_ok=True)
    quantize = os.environ.get("QUANTIZE", "none")
    if quantize not in ("none", "int8"):
        raise ValueError(f"QUANTIZE must be none or int8, not {quantize!r}")
    origins = os.environ.get("CORS_ORIGINS", "http://localhost:5173,http://localhost:3000")
    return Settings(
        model_dir=os.environ.get("MODEL_DIR") or None,
        model_repo=os.environ.get("MODEL_REPO") or None,
        device=os.environ.get("DEVICE", "auto"),
        quantize=quantize,
        db_path=db_path,
        max_new_tokens=int(os.environ.get("MAX_NEW_TOKENS", "300")),
        max_history_messages=int(os.environ.get("MAX_HISTORY_MESSAGES", "8")),
        cors_origins=[o.strip() for o in origins.split(",") if o.strip()],
    )


def resolve_device(setting: str) -> str:
    import torch

    if setting == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if setting not in ("cpu", "cuda"):
        raise ValueError(f"DEVICE must be auto, cpu or cuda, not {setting!r}")
    if setting == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("DEVICE=cuda but no CUDA GPU is available")
    return setting
