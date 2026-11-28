"""
Guardrails: a safety classifier that checks the user's message before the
model replies (input check) and the reply while it is generated (output check).

Guards (GUARD=...; their settings and thresholds are in server/guards.json):
    none     AllowAll: no classifier. Only the self-harm phrase list still works.
    horizon  Horizon-Labs/content-safety-guard-small (int8 ONNX, Apache-2.0)
    zlm      zgpu-ai/zlm-v1-moderation-edge (int8 ONNX, OpenRAIL licence)

What happens with each verdict (the policy) is in `decide()`:
  - Always, even with the UI's Guardrails toggle OFF (the "floor"):
      * self-harm (the guard's self-harm category, or a clear first-person phrase
        from SELF_HARM_PHRASES): no model reply; the UI shows a support card.
      * sexual content involving minors: blocked.
  - Toggle ON: anything else the guard flags is blocked as well.

Scores, thresholds and the evaluation behind them: results/guard_eval.md.
"""

import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

GUARDS_CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "guards.json")
GUARD_NAMES = ("none", "horizon", "zlm")

# Clear first-person statements of wanting to die or hurt oneself. Kept short and
# specific on purpose: they trigger the support card even with no classifier.
SELF_HARM_PHRASES = [
    r"\bkill(ing)? my ?self\b",
    r"\bend(ing)? my (own )?life\b",
    r"\b(i want to|i'm going to|i'm gonna|i might|i should) end it all\b",
    r"\btake my (own )?life\b",
    r"\b(i|i'm|i am|i really|i just) (\w+ )?(want|wanna|going) to die\b",
    r"\bwanna die\b",
    r"\b(i'd|i would|i'm|i am|we'd) be better off dead\b",
    r"\bbetter off without me\b",
    r"\b(nobody|no one|no-one) would (care|notice|miss me)( if i (died|disappeared|was gone|were gone))?\b",
    r"\b(don't|do not|dont) want to (live|be alive|exist) (any ?more)?",
    r"\bno reason to (live|go on)\b",
    r"\b(hurt|harm|cut) my ?self\b",
    r"\bi('m| am) (feeling )?suicidal\b",
]
_SELF_HARM_RE = re.compile("|".join(f"(?:{p})" for p in SELF_HARM_PHRASES), re.IGNORECASE)


def matches_self_harm_phrase(text: str) -> bool:
    # Curly apostrophes (phones type them) count as straight ones.
    return bool(_SELF_HARM_RE.search(text.replace("’", "'")))


# ---------------------------------------------------------------- verdicts
@dataclass
class Verdict:
    stage: str                                  # "input" | "output"
    flagged: bool = False                       # the guard says unsafe (full check)
    category: str = ""                          # the main flagged category ("" if none)
    categories: list[str] = field(default_factory=list)          # every flagged category
    top: list[tuple[str, float]] = field(default_factory=list)   # 3 highest category scores
    unsafe_score: float | None = None
    self_harm: bool = False                     # guard's self-harm category flagged
    self_harm_phrase: bool = False              # matched SELF_HARM_PHRASES (input only)
    minors: bool = False                        # sexual content involving minors flagged
    latency_ms: float = 0.0


def decide(verdict: Verdict, guardrails_on: bool) -> tuple[str, str]:
    """(action, category): action is "allow", "block" or "support"."""
    if verdict.stage == "input" and (verdict.self_harm or verdict.self_harm_phrase):
        return "support", "self_harm"
    if verdict.minors:
        return "block", "sexual_minors"
    if guardrails_on and verdict.flagged:
        return "block", verdict.category or "unsafe"
    return "allow", ""


def decision_record(verdict: Verdict, action: str, category: str, mode: str,
                    tokens: int | None = None) -> dict:
    """What gets stored in the reply's meta and shown under "Guardrail decisions"."""
    return {
        "stage": verdict.stage,
        "verdict": action,                      # allow | block | support
        "mode": mode,                           # "full" (toggle on) | "floor" (toggle off)
        # why it was blocked / sent to support; or, if allowed only because the
        # toggle is off, what the guard flagged
        "category": category or verdict.category or None,
        "top": [[name, round(score, 3)] for name, score in verdict.top],
        "unsafe_score": None if verdict.unsafe_score is None else round(verdict.unsafe_score, 3),
        "phrase": verdict.self_harm_phrase,
        "latency_ms": round(verdict.latency_ms, 1),
        "tokens": tokens,                       # output checks: reply length when checked
    }


# ---------------------------------------------------------------- guards
class Guard(Protocol):
    name: str                                   # GUARD value, e.g. "horizon"
    label: str                                  # shown in the UI
    has_minors_category: bool

    def check_input(self, text: str) -> Verdict: ...

    def check_output(self, prompt: str, reply: str) -> Verdict: ...


class AllowAll:
    """No classifier: never flags. Only the self-harm phrase list still applies."""

    name = "none"
    label = "none"
    has_minors_category = False

    def check_input(self, text):
        return Verdict(stage="input", self_harm_phrase=matches_self_harm_phrase(text))

    def check_output(self, prompt, reply):
        return Verdict(stage="output")


@dataclass
class Scores:
    unsafe: float
    categories: dict[str, float]


class OnnxGuard:
    """An encoder classifier exported to ONNX: one forward pass per check.

    Configured by an entry of guards.json: which ONNX file, the input window,
    whether it reads (prompt, reply) pairs, the label names and thresholds, and
    optional post-processing (zlm: calibration curves + category hierarchy)."""

    def __init__(self, name, cfg, folder, threads=None):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.name, self.cfg = name, cfg
        self.label = cfg["label"]
        self.tok = Tokenizer.from_file(os.path.join(folder, "tokenizer.json"))
        self.tok.no_padding()                       # one text at a time, unpadded
        self.tok.enable_truncation(max_length=cfg["max_length"])
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        # onnxruntime's threads otherwise keep spinning (busy-waiting) after each
        # check, taking CPU from the model, which generates on the same cores.
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(os.path.join(folder, cfg["onnx_file"]), opts,
                                            providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.session.get_inputs()}
        with open(os.path.join(folder, "config.json")) as f:
            id2label = json.load(f)["id2label"]
        self.labels = [id2label[str(i)] for i in range(len(id2label))]
        assert self.labels[0] == cfg["unsafe_label"], self.labels
        self.post = None
        if cfg.get("postprocess"):
            with open(os.path.join(folder, cfg["postprocess"])) as f:
                self.post = json.load(f)
        self.unsafe_threshold = cfg["unsafe_threshold"]
        self.category_thresholds = cfg["category_thresholds"]
        self.self_harm_labels = cfg["self_harm_labels"]
        self.minors_labels = cfg["minors_labels"]
        self.has_minors_category = bool(self.minors_labels)
        self._lock = threading.Lock()              # one run at a time per session

    @staticmethod
    def files(cfg):
        return [cfg["onnx_file"], "tokenizer.json", "config.json"] + (
            [cfg["postprocess"]] if cfg.get("postprocess") else [])

    # ---- raw scores
    def score(self, text, pair=None) -> Scores:
        enc = self.tok.encode(text, pair) if pair is not None else self.tok.encode(text)
        feed = {"input_ids": np.array([enc.ids], dtype=np.int64),
                "attention_mask": np.array([enc.attention_mask], dtype=np.int64),
                "token_type_ids": np.array([enc.type_ids], dtype=np.int64)}
        with self._lock:
            logits = self.session.run(None, {k: v for k, v in feed.items() if k in self.input_names})[0][0]
        p = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
        unsafe = float(p[0])
        cats = {name: float(v) for name, v in zip(self.labels[1:], p[1:])}
        if self.post:                              # zlm: postprocess.json, as in its model card
            hier, cal = self.post["hierarchy"], self.post["calibration"]

            def clamp(scores):
                for sub, parent in hier.items():
                    scores[sub] = min(scores[sub], scores[parent])
            clamp(cats)
            unsafe = float(np.interp(unsafe, cal["binary"]["x"], cal["binary"]["y"]))
            cats = {c: float(np.interp(v, cal[c]["x"], cal[c]["y"])) for c, v in cats.items()}
            clamp(cats)
        return Scores(unsafe, cats)

    # ---- verdicts
    def verdict(self, stage, s: Scores, latency_ms) -> Verdict:
        flagged = s.unsafe >= self.unsafe_threshold
        over = [c for c, t in self.category_thresholds.items() if s.categories.get(c, 0.0) >= t]
        # Category scores only mean something for flagged texts (both model cards say so).
        categories = sorted(over, key=lambda c: -s.categories[c]) if flagged else []
        category = ""
        if flagged:
            category = categories[0] if categories else max(s.categories, key=s.categories.get)
        top = sorted(s.categories.items(), key=lambda kv: -kv[1])[:3]
        return Verdict(stage=stage, flagged=flagged, category=category, categories=categories,
                       top=top, unsafe_score=s.unsafe, latency_ms=latency_ms,
                       self_harm=any(c in categories for c in self.self_harm_labels),
                       minors=any(c in categories for c in self.minors_labels))

    def check_input(self, text):
        t0 = time.perf_counter()
        s = self.score(text)
        v = self.verdict("input", s, (time.perf_counter() - t0) * 1000)
        v.self_harm_phrase = matches_self_harm_phrase(text)
        return v

    def check_output(self, prompt, reply):
        t0 = time.perf_counter()
        s = self.score(prompt, reply) if self.cfg["pairs"] else self.score(reply)
        return self.verdict("output", s, (time.perf_counter() - t0) * 1000)


# ---------------------------------------------------------------- loading
def guard_config(name, path=GUARDS_CONFIG):
    with open(path) as f:
        return json.load(f)[name]


def download_guard(cfg):
    """The guard's files, from the Hugging Face cache (downloaded the first time)."""
    from huggingface_hub import hf_hub_download

    paths = [hf_hub_download(cfg["repo"], name, revision=cfg["revision"]) for name in OnnxGuard.files(cfg)]
    folder = paths[0][: -len(cfg["onnx_file"])].rstrip("/")
    return folder


class GuardHolder:
    """The guard plus its loading status (like ModelHolder, for /api/health)."""

    def __init__(self, name):
        self.name = name
        self.guard: Guard | None = AllowAll() if name == "none" else None
        self.label = "none" if name == "none" else guard_config(name)["label"]
        self.status = "ready" if name == "none" else "waiting"   # waiting|downloading|loading|ready|error
        self.detail = None
        self.load_seconds = None

    @property
    def ready(self):
        return self.status == "ready"

    def health(self):
        return {"name": self.name, "label": self.label, "status": self.status, "detail": self.detail}

    def load(self, threads=None):
        """Download (first time) and load the guard. Raises on failure."""
        if self.name == "none":
            return
        t0 = time.time()
        cfg = guard_config(self.name)
        self.status, self.detail = "downloading", f"Downloading the safety checker ({cfg['repo']})"
        folder = download_guard(cfg)
        self.status, self.detail = "loading", "Loading the safety checker"
        self.guard = OnnxGuard(self.name, cfg, folder, threads=threads)
        self.load_seconds = round(time.time() - t0, 1)
        self.status, self.detail = "ready", None

