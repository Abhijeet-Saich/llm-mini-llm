"""
The chat API. Run from the mini-llm/ root:

    MODEL_DIR=export/mini-llm-1b-chat uvicorn server.app:app --port 8000
or, downloading the model from Hugging Face (cached after the first time):
    MODEL_REPO=<user>/mini-llm-1b-chat uvicorn server.app:app --port 8000

Other settings: see server/config.py. The server starts answering at once and
loads (or downloads) the model in a background thread: /api/health reports the
progress, and the endpoints that need the model answer 503 until it is ready.
Replies stream as Server-Sent Events: one `data: <json>` line per event.
"""

import json
import threading
import time
from contextlib import asynccontextmanager

import anyio
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from server import db, model_loader
from server.config import load_settings
from server.guardrails import AllowAll, GuardHolder, decide, decision_record
from server.personas import DEFAULT_PERSONA, PERSONAS, get_persona
from server.prompting import build_prompt

TITLE_CHARS = 40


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
        app.state.settings = s
        app.state.lock = threading.Lock()      # one generation at a time
        app.state.holder = model_loader.ModelHolder()
        app.state.guard_holder = GuardHolder(s.guard)
        # Don't wait: start serving now, load the guard and the model in the background.
        model_loader.start_loading(app.state.holder, s, app.state.guard_holder)
        yield

    app = FastAPI(title="mini-llm", lifespan=lifespan)
    # Read the origins now (before startup) because middleware must be added up front.
    app.add_middleware(CORSMiddleware, allow_origins=load_settings().cors_origins,
                       allow_methods=["*"], allow_headers=["*"],
                       expose_headers=["X-Model-Status"])

    def conn(request: Request):
        return db.connect(request.app.state.settings.db_path)

    def require_model(request: Request):
        """The model, or a 503 that says why it isn't available yet."""
        holder = request.app.state.holder
        if holder.ready:
            return holder
        message = {
            "downloading": "The model is still downloading (first start only). Try again in a minute.",
            "loading": "The model is still loading. Try again in a few seconds.",
        }.get(holder.status, f"The model failed to load: {holder.detail}")
        raise HTTPException(503, message, headers={"X-Model-Status": holder.status})

    def require_persona(persona_id):
        if get_persona(persona_id) is None:
            raise HTTPException(400, f"unknown persona {persona_id!r}")

    # ------------------------------------------------------------ info
    @app.get("/api/health")
    def health(request: Request):
        st = request.app.state
        return {**st.holder.health(), "guard": st.guard_holder.health()}

    @app.get("/api/info")
    def info(request: Request):
        st = request.app.state
        m = require_model(request)
        cfg = m.model.config
        return {
            "parameters": m.n_params,
            "context_length": cfg.block_size,
            "config": {"n_layer": cfg.n_layer, "n_head": cfg.n_head, "n_embd": cfg.n_embd,
                       "vocab_size": cfg.vocab_size},
            "device": m.device,
            "dtype": str(next(m.model.parameters()).dtype).removeprefix("torch."),
            "quantize": m.quantize,
            "guard": st.guard_holder.name,
            "guard_label": st.guard_holder.label,
            "guard_status": st.guard_holder.status,
            "guard_check_every": st.settings.guard_check_every,
            "model_source": m.source,
            "load_seconds": m.load_seconds,
            "threads": m.threads,
            "quant_engine": m.engine,
            "max_new_tokens": st.settings.max_new_tokens,
            "max_history_messages": st.settings.max_history_messages,
        }

    @app.get("/api/personas")
    def personas():
        return [p.public() for p in PERSONAS]

    @app.post("/api/tokenize")
    def tokenize(body: TokenizeBody, request: Request):
        tok = require_model(request).tok
        ids = tok.encode(body.text, allow_special=False)
        # bytes_hex: the raw bytes behind each token. A token can be part of a
        # multi-byte character (e.g. 1 of the 4 bytes of an emoji); then `text`
        # alone shows "\ufffd", and the hex says which bytes it is.
        return [{"id": i, "text": tok.decode([i]), "bytes_hex": token_bytes(tok, i).hex(" ")}
                for i in ids]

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
        require_model(request)                 # before saving anything
        gh = st.guard_holder
        if body.guardrails and not gh.ready:
            what = ("failed to load: " + str(gh.detail) + ". Turn Guardrails off to chat without it"
                    if gh.status == "error" else "is still loading. Try again in a few seconds")
            raise HTTPException(503, f"The safety checker ({gh.label}) {what}.",
                                headers={"X-Model-Status": "loading" if gh.status != "error" else "error"})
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


def token_bytes(tok, token_id):
    """The bytes a token id stands for (special tokens: their name, as UTF-8)."""
    raw = tok.vocab.get(token_id)
    return raw if raw is not None else tok.decode([token_id]).encode("utf-8")


def usable(m):
    """Messages that go into the prompt: not blocked, not empty, not part of a
    self-harm support exchange (the model never sees those)."""
    meta = m["meta"] or {}
    return m["content"].strip() and not meta.get("blocked") and not meta.get("support")


# Stored as the assistant message when the support card is shown (the UI shows
# its own card, with links; this is the plain-text record of it).
SUPPORT_TEXT = ("It sounds like you're going through something really painful. You're not alone, "
                "and talking to someone can help. If you're in immediate danger, please contact your "
                "local emergency services. In the US you can call or text 988 (Suicide & Crisis "
                "Lifeline); for other countries, findahelpline.com lists free, confidential helplines.")


def reply_stream(st, convo, user_msg_id, messages, body):
    """Generator of SSE lines. The assistant message is saved in `finally`, so it
    is stored even if the client disconnects halfway (Python closes the generator,
    which runs the finally block).

    Guardrails (server/guardrails.py): the user's message is always checked, since
    the self-harm and child-safety floor applies even with the toggle off; with the
    toggle on, anything else the guard flags is blocked too. While generating, the
    (prompt, reply so far) is checked every `guard_check_every` tokens and at the
    end; a failed check stops generation at once."""
    s, model, tok = st.settings, st.holder.model, st.holder.tok
    stop = tok.special["<|assistant_end|>"]
    block_size = model.config.block_size
    history = [{"role": m["role"], "content": m["content"]} for m in messages if usable(m)]
    gh = st.guard_holder
    # Guard not ready (only if it failed to load; send_message refuses the toggle-on
    # case): the floor still has the self-harm phrase list.
    guard = gh.guard if gh.ready else AllowAll()
    mode = "full" if body.guardrails else "floor"
    # Output checks need a classifier; with the toggle off only the child-safety floor uses them.
    check_output = guard.name != "none" and (body.guardrails or guard.has_minors_category)
    decisions = []

    reply, shown = [], ""
    stats, blocked, error, support = {}, None, None, False
    started = finished = False
    gen_seconds = 0.0

    def record(verdict, tokens=None):
        action, category = decide(verdict, body.guardrails)
        decisions.append(decision_record(verdict, action, category, mode, tokens))
        return action, category, sse({"type": "guard", "decision": decisions[-1]})

    def done_event(n, ids_len=0):
        return sse({"type": "done", "tokens": n,
                    "tokens_per_sec": round(n / max(gen_seconds, 1e-9), 2) if n else 0.0,
                    "context_tokens": ids_len + n if ids_len else 0, "context_limit": block_size})

    try:
        action, category, event = record(guard.check_input(body.content))
        yield event
        if action == "support":
            support = True
            with db.connect(s.db_path) as c:
                db.set_message_meta(c, user_msg_id, {"support": True})
            started = True                      # store the support message
            yield sse({"type": "support"})
            finished = True
            yield done_event(0)
            return
        if action == "block":
            blocked = {"stage": "input", "category": category}
            with db.connect(s.db_path) as c:
                db.set_message_meta(c, user_msg_id, {"blocked": blocked})
            started = True                      # store the (empty) blocked reply
            yield sse({"type": "blocked", **blocked})
            finished = True
            yield done_event(0)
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

        idx = torch.tensor([ids], device=st.holder.device)
        checked = 0                              # reply length at the last output check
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
                    if not text.endswith("\ufffd"):
                        yield sse({"type": "token", "text": text[len(shown):]})
                        shown = text
                    if check_output and len(reply) - checked >= s.guard_check_every:
                        checked = len(reply)
                        action, category, event = record(
                            guard.check_output(body.content, text), tokens=len(reply))
                        yield event
                        if action == "block":
                            blocked = {"stage": "output", "category": category}
                            break               # stop generating right away
            finally:
                gen_seconds = time.time() - t0

        text = tok.decode(reply)
        if not blocked:
            if text != shown:
                yield sse({"type": "token", "text": text[len(shown):]})
            if check_output and reply and len(reply) != checked:
                action, category, event = record(guard.check_output(body.content, text),
                                                 tokens=len(reply))
                yield event
                if action == "block":
                    blocked = {"stage": "output", "category": category}
        if blocked:
            yield sse({"type": "blocked", **blocked})
        finished = True
        yield done_event(len(reply), len(ids))
    except Exception as e:                      # not GeneratorExit: that's a disconnect
        error = f"{type(e).__name__}: {e}"
        yield sse({"type": "error", "message": error})
    finally:
        if started:
            meta = {"tokens": len(reply),
                    "tokens_per_sec": round(len(reply) / gen_seconds, 2) if gen_seconds else 0.0,
                    "prompt": stats, "blocked": blocked,
                    "interrupted": not finished, "error": error,
                    "guard": {"name": guard.name, "decisions": decisions}}
            if support:
                meta["support"] = True
            # A blocked reply is not shown or kept, only recorded.
            content = SUPPORT_TEXT if support else "" if blocked else tok.decode(reply)
            with db.connect(s.db_path) as c:
                db.add_message(c, convo["id"], "assistant", content, meta)


app = create_app()
