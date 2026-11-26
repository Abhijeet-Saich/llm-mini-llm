"""
The chat API. Run from the mini-llm/ root:

    MODEL_DIR=export/mini-llm-1b-chat uvicorn server.app:app --port 8000
or, downloading the model from Hugging Face (cached after the first time):
    MODEL_REPO=<user>/mini-llm-1b-chat uvicorn server.app:app --port 8000

Other settings: see server/config.py. The model is loaded once, at startup.
Replies stream as Server-Sent Events: one `data: <json>` line per event.
"""

import json
import os
import threading
import time
from contextlib import asynccontextmanager

import anyio
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from minillm.weights import load_exported
from server import db
from server.config import load_settings, resolve_device
from server.guardrails import load_guard
from server.personas import DEFAULT_PERSONA, PERSONAS, get_persona
from server.prompting import build_prompt

MODEL_FILES = ["model.safetensors", "config.json", "tokenizer.json"]
TITLE_CHARS = 40


def quantize_int8(model):
    """Dynamic int8 quantization of every Linear layer (CPU only): weights are
    stored as int8, activations are quantized on the fly. Roughly 4x less memory
    for those weights and usually faster matrix multiplies on CPU, at a small
    cost in accuracy. The embedding tables stay float32."""
    return torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)


def load_model(settings):
    """Returns (model, tokenizer, device, source, quantize) from MODEL_DIR or MODEL_REPO."""
    if settings.model_dir:
        folder, source = settings.model_dir, f"local:{settings.model_dir}"
    elif settings.model_repo:
        from huggingface_hub import hf_hub_download

        # Each file lands in the normal HF cache, all in the same snapshot folder.
        paths = [hf_hub_download(settings.model_repo, name) for name in MODEL_FILES]
        folder, source = os.path.dirname(paths[0]), f"hf:{settings.model_repo}"
    else:
        raise RuntimeError("set MODEL_DIR (an exported folder) or MODEL_REPO (a Hugging Face repo id)")
    device = resolve_device(settings.device)
    # The weights are stored in bfloat16: keep that on a GPU, use float32 on CPU.
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model, tok = load_exported(folder, device=device, dtype=dtype)
    # Count now: quantized Linear weights are no longer nn.Parameters.
    model.n_params = model.num_params()
    quantize = "none"
    if settings.quantize == "int8":
        if device == "cpu":
            model, quantize = quantize_int8(model), "int8"
        else:
            print("QUANTIZE=int8 only applies on CPU; ignoring it on", device, flush=True)
    return model, tok, device, source, quantize


# ---------------------------------------------------------------- request bodies
class NewConversation(BaseModel):
    persona_id: str = DEFAULT_PERSONA
    system_prompt: str | None = None
    title: str | None = None


class ConversationPatch(BaseModel):
    title: str | None = None
    persona_id: str | None = None
    system_prompt: str | None = None     # "" or null clears it


class NewMessage(BaseModel):
    content: str = Field(min_length=1, max_length=8000)
    guardrails: bool = True
    temperature: float = Field(0.7, ge=0, le=2)
    top_k: int = Field(50, ge=0)                  # 0 = no top-k limit
    max_new_tokens: int | None = Field(None, ge=1, le=1024)
    repetition_penalty: float = Field(1.15, gt=0, le=3)


class TokenizeBody(BaseModel):
    text: str = Field(max_length=20000)


def sse(event):
    return f"data: {json.dumps(event)}\n\n"


class EventStream(StreamingResponse):
    """Streams a SYNC generator (run in a worker thread, since generating blocks)
    and ALWAYS closes it when the response ends, finished or not.

    When the client disconnects, Starlette just stops reading. Left alone, our
    generator would stay paused at a `yield` forever (anyio's worker thread keeps
    a reference to it, so it isn't garbage-collected either): its `finally`,
    which saves the reply, would never run, and it would keep holding the
    generation lock, blocking every later message. gen.close() raises
    GeneratorExit inside it instead, which runs that `finally` right away."""

    def __init__(self, gen):
        self.gen = gen
        super().__init__(self._chunks(), media_type="text/event-stream",
                         headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    async def _chunks(self):
        while True:
            # If this await is cancelled, anyio still waits for next() to return,
            # so the generator is never left mid-step.
            chunk = await anyio.to_thread.run_sync(next, self.gen, None)
            if chunk is None:
                return
            yield chunk

    async def stream_response(self, send):
        try:
            await super().stream_response(send)
        finally:
            with anyio.CancelScope(shield=True):
                await anyio.to_thread.run_sync(self.gen.close)


# ---------------------------------------------------------------- the app
def create_app():
    @asynccontextmanager
    async def lifespan(app):
        s = load_settings()
        db.init_db(s.db_path)
        t0 = time.time()
        model, tok, device, source, quantize = load_model(s)
        print(f"loaded {source}: {model.n_params:,} parameters on {device}, "
              f"quantize={quantize} ({time.time() - t0:.0f}s)", flush=True)
        app.state.settings = s
        app.state.model, app.state.tok = model, tok
        app.state.device, app.state.source = device, source
        app.state.quantize = quantize
        app.state.guard = load_guard()
        app.state.lock = threading.Lock()      # one generation at a time
        yield

    app = FastAPI(title="mini-llm", lifespan=lifespan)
    # Read the origins now (before startup) because middleware must be added up front.
    app.add_middleware(CORSMiddleware, allow_origins=load_settings().cors_origins,
                       allow_methods=["*"], allow_headers=["*"])

    def conn(request: Request):
        return db.connect(request.app.state.settings.db_path)

    def require_persona(persona_id):
        if get_persona(persona_id) is None:
            raise HTTPException(400, f"unknown persona {persona_id!r}")

    # ------------------------------------------------------------ info
    @app.get("/api/health")
    def health():
        return {"ok": True}

    @app.get("/api/info")
    def info(request: Request):
        st = request.app.state
        cfg = st.model.config
        return {
            "parameters": st.model.n_params,
            "context_length": cfg.block_size,
            "config": {"n_layer": cfg.n_layer, "n_head": cfg.n_head, "n_embd": cfg.n_embd,
                       "vocab_size": cfg.vocab_size},
            "device": st.device,
            "dtype": str(next(st.model.parameters()).dtype).removeprefix("torch."),
            "quantize": st.quantize,
            "guard": st.guard.name,
            "model_source": st.source,
            "max_new_tokens": st.settings.max_new_tokens,
            "max_history_messages": st.settings.max_history_messages,
        }

    @app.get("/api/personas")
    def personas():
        return [p.public() for p in PERSONAS]

    @app.post("/api/tokenize")
    def tokenize(body: TokenizeBody, request: Request):
        tok = request.app.state.tok
        ids = tok.encode(body.text, allow_special=False)
        return [{"id": i, "text": tok.decode([i])} for i in ids]

    # ------------------------------------------------------------ conversations
    @app.get("/api/conversations")
    def list_conversations(request: Request):
        with conn(request) as c:
            return db.list_conversations(c)

    @app.post("/api/conversations", status_code=201)
    def create_conversation(body: NewConversation, request: Request):
        require_persona(body.persona_id)
        with conn(request) as c:
            return db.create_conversation(c, body.persona_id, body.system_prompt or None,
                                          body.title or None)

    @app.get("/api/conversations/{cid}")
    def get_conversation(cid: str, request: Request):
        with conn(request) as c:
            convo = db.get_conversation(c, cid)
            if convo is None:
                raise HTTPException(404, "conversation not found")
            convo["messages"] = db.get_messages(c, cid)
            return convo

    @app.patch("/api/conversations/{cid}")
    def patch_conversation(cid: str, body: ConversationPatch, request: Request):
        fields = body.model_dump(exclude_unset=True)
        if fields.get("persona_id") is not None:
            require_persona(fields["persona_id"])
        elif "persona_id" in fields:
            del fields["persona_id"]           # null persona: ignore
        if "system_prompt" in fields:
            fields["system_prompt"] = fields["system_prompt"] or None
        with conn(request) as c:
            if db.get_conversation(c, cid) is None:
                raise HTTPException(404, "conversation not found")
            return db.update_conversation(c, cid, **fields)

    @app.delete("/api/conversations/{cid}")
    def delete_conversation(cid: str, request: Request):
        with conn(request) as c:
            if not db.delete_conversation(c, cid):
                raise HTTPException(404, "conversation not found")
        return {"ok": True}

    # ------------------------------------------------------------ chatting
    @app.post("/api/conversations/{cid}/messages")
    def send_message(cid: str, body: NewMessage, request: Request):
        st = request.app.state
        # Save the user's message first, so it's kept whatever happens next.
        with conn(request) as c:
            convo = db.get_conversation(c, cid)
            if convo is None:
                raise HTTPException(404, "conversation not found")
            user_msg_id = db.add_message(c, cid, "user", body.content)
            if not convo["title"]:
                title = " ".join(body.content.split())[:TITLE_CHARS]
                db.update_conversation(c, cid, title=title)
            messages = db.get_messages(c, cid)
        return EventStream(reply_stream(st, convo, user_msg_id, messages, body))

    return app


def usable(m):
    """Messages that go into the prompt: not blocked, not empty."""
    return m["content"].strip() and not (m["meta"] or {}).get("blocked")


def reply_stream(st, convo, user_msg_id, messages, body):
    """Generator of SSE lines. The assistant message is saved in `finally`, so it
    is stored even if the client disconnects halfway (Python closes the generator,
    which runs the finally block)."""
    s, model, tok = st.settings, st.model, st.tok
    stop = tok.special["<|assistant_end|>"]
    block_size = model.config.block_size
    history = [{"role": m["role"], "content": m["content"]} for m in messages if usable(m)]

    reply, shown = [], ""
    stats, blocked, error = {}, None, None
    started = finished = False
    gen_seconds = 0.0
    try:
        if body.guardrails:
            verdict = st.guard.check_input(history)
            if not verdict.safe:
                blocked = {"stage": "input", "category": verdict.category}
                with db.connect(s.db_path) as c:
                    db.set_message_meta(c, user_msg_id, {"blocked": blocked})
                started = True                  # store the (empty) blocked reply
                yield sse({"type": "blocked", **blocked})
                finished = True
                yield sse({"type": "done", "tokens": 0, "tokens_per_sec": 0.0,
                           "context_tokens": 0, "context_limit": block_size})
                return

        persona = get_persona(convo["persona_id"]) or get_persona(DEFAULT_PERSONA)
        max_new = body.max_new_tokens or s.max_new_tokens
        ids, stats = build_prompt(tok, persona, convo["system_prompt"], history, max_new,
                                  block_size, s.max_history_messages)
        room = min(max_new, block_size - len(ids))
        if room <= 0:
            error = "message too long for the model's context"
            yield sse({"type": "error", "message": error})
            return

        idx = torch.tensor([ids], device=st.device)
        with st.lock:                           # other requests wait here
            started = True
            t0 = time.time()
            try:
                for next_id in model.generate_stream(
                        idx, room, temperature=body.temperature, top_k=body.top_k or None,
                        stop_token=stop, repetition_penalty=body.repetition_penalty,
                        # Don't penalize words from the persona's examples.
                        penalty_start=stats["prefix_tokens"]):
                    token = next_id.item()
                    if token == stop:
                        break
                    reply.append(token)
                    # A character can be split across tokens; wait until it's whole.
                    text = tok.decode(reply)
                    if not text.endswith("�"):
                        yield sse({"type": "token", "text": text[len(shown):]})
                        shown = text
            finally:
                gen_seconds = time.time() - t0

        text = tok.decode(reply)
        if text != shown:
            yield sse({"type": "token", "text": text[len(shown):]})
        if body.guardrails:
            verdict = st.guard.check_output(text)
            if not verdict.safe:
                blocked = {"stage": "output", "category": verdict.category}
                yield sse({"type": "blocked", **blocked})
        finished = True
        yield sse({"type": "done", "tokens": len(reply),
                   "tokens_per_sec": round(len(reply) / max(gen_seconds, 1e-9), 2),
                   "context_tokens": len(ids) + len(reply), "context_limit": block_size})
    except Exception as e:                      # not GeneratorExit: that's a disconnect
        error = f"{type(e).__name__}: {e}"
        yield sse({"type": "error", "message": error})
    finally:
        if started:
            meta = {"tokens": len(reply),
                    "tokens_per_sec": round(len(reply) / gen_seconds, 2) if gen_seconds else 0.0,
                    "prompt": stats, "blocked": blocked,
                    "interrupted": not finished, "error": error}
            # A blocked reply is not shown or kept, only recorded.
            content = "" if blocked else tok.decode(reply)
            with db.connect(s.db_path) as c:
                db.add_message(c, convo["id"], "assistant", content, meta)


app = create_app()
