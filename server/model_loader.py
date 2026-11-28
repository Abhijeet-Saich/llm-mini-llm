"""
Loading the model in a background thread, so the server answers requests
(health, chat history) right away, even during a first-start download.

The status moves through:
    downloading -> loading -> ready         (MODEL_REPO, first start)
    loading -> ready                        (MODEL_DIR, or already in the HF cache)
    ... -> error                            (with the error message in `detail`)
"""

import ctypes
import gc
import os
import sys
import threading
import time
import traceback

import torch

from minillm.quantize import select_engine
from minillm.weights import load_exported
from server.config import resolve_device

MODEL_FILES = ["model.safetensors", "config.json", "tokenizer.json"]


class ModelHolder:
    """The model plus its loading status, shared between the loader thread and
    the request handlers."""

    def __init__(self):
        self._lock = threading.Lock()
        self.status = "loading"            # downloading | loading | ready | error
        self.detail = None
        self.total_bytes = None            # download size, when known
        self.cache_dir = None              # the Hugging Face cache (HF_HOME) being filled
        self.cache_start_bytes = 0         # its size when the download started
        self.model = self.tok = None
        self.device = self.source = None
        self.quantize = "none"
        self.n_params = 0
        self.threads = None
        self.engine = None                 # quantized engine (x86 / fbgemm / qnnpack)
        self.load_seconds = None

    @property
    def ready(self):
        return self.status == "ready"

    def set(self, status, detail=None):
        with self._lock:
            self.status, self.detail = status, detail

    def health(self):
        with self._lock:
            out = {"ok": True, "model": self.status, "detail": self.detail}
            if self.status == "downloading":
                done = max(0, folder_bytes(self.cache_dir) - self.cache_start_bytes)
                if self.total_bytes:
                    done = min(done, self.total_bytes)
                out["downloaded_bytes"] = done
                out["total_bytes"] = self.total_bytes
            return out


def folder_bytes(folder):
    """Total size of the real files under `folder` (symlinks not counted).

    Download progress = how much the Hugging Face cache has grown since the
    download started. Measuring the whole cache works whatever layout the
    installed huggingface_hub uses (per-repo blobs/, a shared blobs/ store, or
    Xet staging files) and counts partial files as they grow."""
    if not folder or not os.path.isdir(folder):
        return 0
    total = 0
    for root, _, files in os.walk(folder):
        for name in files:
            path = os.path.join(root, name)
            if not os.path.islink(path):
                try:
                    total += os.path.getsize(path)
                except OSError:
                    pass
    return total


def release_free_memory():
    """Give freed memory back to the operating system (Linux/glibc only).

    Loading makes a float32 copy of every weight and quantizing then frees most
    of it, but glibc keeps freed memory in the loader thread's own pool instead
    of returning it, so the process would hold ~1 GB it no longer uses."""
    if not sys.platform.startswith("linux"):
        return
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):        # not glibc (e.g. Alpine's musl): skip
        pass


def download(holder, repo):
    """Fetch the three files into the normal HF cache (instant if cached)."""
    from huggingface_hub import HfApi, constants, hf_hub_download, try_to_load_from_cache

    cached = [try_to_load_from_cache(repo, name) for name in MODEL_FILES]
    if all(isinstance(p, str) for p in cached):
        return os.path.dirname(cached[0])

    holder.cache_dir = constants.HF_HOME
    holder.cache_start_bytes = folder_bytes(holder.cache_dir)
    try:
        info = HfApi().model_info(repo, files_metadata=True)
        holder.total_bytes = sum(s.size or 0 for s in info.siblings if s.rfilename in MODEL_FILES)
    except Exception:                       # size is only for the progress display
        holder.total_bytes = None
    size = f" ({holder.total_bytes / 1e9:.1f} GB)" if holder.total_bytes else ""
    holder.set("downloading", f"Downloading {repo}{size} from Hugging Face")
    paths = [hf_hub_download(repo, name) for name in MODEL_FILES]
    return os.path.dirname(paths[0])


def load_guard(guard_holder, settings):
    """The safety classifier (small: loaded before the model). A failure is
    reported in /api/health; the model still loads."""
    try:
        guard_holder.load(threads=settings.torch_threads)
        if guard_holder.name != "none":
            print(f"guard {guard_holder.name} ready ({guard_holder.label}, "
                  f"{guard_holder.load_seconds:.0f}s)", flush=True)
    except Exception as e:
        traceback.print_exc()
        guard_holder.status, guard_holder.detail = "error", f"{type(e).__name__}: {e}"


def load(holder, settings, guard_holder=None):
    """Runs in the background thread. Never raises: failures become status=error."""
    if guard_holder is not None:
        load_guard(guard_holder, settings)
    t0 = time.time()
    try:
        if settings.model_dir:
            folder, source = settings.model_dir, f"local:{settings.model_dir}"
        elif settings.model_repo:
            folder, source = download(holder, settings.model_repo), f"hf:{settings.model_repo}"
        else:
            raise RuntimeError("set MODEL_DIR (an exported folder) or MODEL_REPO "
                               "(a Hugging Face repo id)")
        holder.set("loading", "Loading the model into memory")
        device = resolve_device(settings.device)
        if device == "cpu":
            torch.set_num_threads(settings.torch_threads)
        holder.threads = torch.get_num_threads()
        # The weights are stored in bfloat16: keep that on a GPU, use float32 on CPU.
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        quantize = settings.quantize
        if quantize != "none" and device != "cpu":
            print(f"QUANTIZE={quantize} only applies on CPU; ignoring it on {device}", flush=True)
            quantize = "none"
        if device == "cpu":
            holder.engine = select_engine()
            print(f"quantized engine: {holder.engine} "
                  f"(supported: {', '.join(torch.backends.quantized.supported_engines)})", flush=True)
        # Built block by block, quantizing as it goes: the full float32 model never exists.
        model, tok = load_exported(folder, device=device, dtype=dtype, quantize=quantize)
        n_params = model.n_params
        gc.collect()
        release_free_memory()

        holder.model, holder.tok = model, tok
        holder.device, holder.source, holder.quantize = device, source, quantize
        holder.n_params = n_params
        holder.load_seconds = round(time.time() - t0, 1)
        holder.set("ready")
        print(f"loaded {source}: {n_params:,} parameters on {device}, quantize={quantize}, "
              f"{holder.threads} threads ({holder.load_seconds:.0f}s)", flush=True)
    except Exception as e:
        traceback.print_exc()
        holder.set("error", f"{type(e).__name__}: {e}")


def start_loading(holder, settings, guard_holder=None):
    thread = threading.Thread(target=load, args=(holder, settings, guard_holder), name="model-loader",
                              daemon=True)
    thread.start()
    return thread
