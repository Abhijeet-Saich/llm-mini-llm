"""
Tests for the chat server, with a TINY random model (no downloads).
Run from the mini-llm/ root:  python -m pytest tests -q
"""

import json
import threading
import time

import pytest
import torch
from fastapi.testclient import TestClient

from minillm.chat_format import render_for_reply
from minillm.model import GPT, GPTConfig
from minillm.tokenizer import Tokenizer
from minillm.weights import load_exported, save_exported
from server.personas import PERSONAS, get_persona
from server.prompting import build_prompt, prefix_token_count

TOKENIZER = "data/tokenizer.json"


@pytest.fixture(autouse=True)
def no_guard_download(monkeypatch):
    """Tests never download a safety classifier: GUARD=none unless a test says otherwise."""
    monkeypatch.setenv("GUARD", "none")


@pytest.fixture(scope="session")
def tok():
    return Tokenizer.load(TOKENIZER)


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory, tok):
    """A tiny random model, exported in the same format as the real one."""
    torch.manual_seed(0)
    config = GPTConfig(vocab_size=tok.vocab_size, block_size=64, n_layer=2, n_head=4, n_embd=128)
    model = GPT(config)
    folder = tmp_path_factory.mktemp("tiny-model")
    save_exported(model.state_dict(), config.__dict__.copy(), TOKENIZER, str(folder))
    return str(folder)


@pytest.fixture
def client(model_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", model_dir)
    monkeypatch.delenv("MODEL_REPO", raising=False)
    monkeypatch.setenv("DEVICE", "cpu")
    monkeypatch.setenv("DB_PATH", str(tmp_path / "chats.db"))
    monkeypatch.setenv("MAX_NEW_TOKENS", "8")
    from server.app import create_app

    with TestClient(create_app()) as c:
        wait_until_ready(c)
        yield c


def wait_until_ready(c, timeout=30):
    """The model loads in a background thread: wait for it."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        health = c.get("/api/health").json()
        if health["model"] == "ready":
            return health
        assert health["model"] != "error", health
        time.sleep(0.05)
    raise TimeoutError(c.get("/api/health").json())


def read_events(response):
    events = []
    for line in response.iter_lines():
        if line.startswith("data: "):
            events.append(json.loads(line[len("data: "):]))
    return events


# ---------------------------------------------------------------- basics
def test_health_info_personas(client):
    assert client.get("/api/health").json() == {
        "ok": True, "model": "ready", "detail": None,
        "guard": {"name": "none", "label": "none", "status": "ready", "detail": None}}

    info = client.get("/api/info").json()
    assert info["context_length"] == 64
    assert info["device"] == "cpu"
    assert info["guard"] == "none"
    assert info["model_source"].startswith("local:")
    assert info["parameters"] > 0

    personas = client.get("/api/personas").json()
    assert {p["id"] for p in personas} == {"assistant", "trickster", "magician", "scientist", "founder"}
    for p in personas:
        assert set(p) == {"id", "name", "emoji", "system"}     # examples are not sent


def test_tokenize(client, tok):
    pieces = client.post("/api/tokenize", json={"text": "Hello world"}).json()
    assert [p["id"] for p in pieces] == tok.encode("Hello world", allow_special=False)
    assert "".join(p["text"] for p in pieces) == "Hello world"
    assert [p["bytes_hex"] for p in pieces][:1] == [pieces[0]["text"].encode().hex(" ")]

    # An emoji is 4 bytes; if the tokenizer splits it, each piece shows "\ufffd"
    # as text, but bytes_hex still says exactly which bytes it is.
    hat = client.post("/api/tokenize", json={"text": "🎩"}).json()
    assert " ".join(p["bytes_hex"] for p in hat) == "f0 9f 8e a9"
    assert any("\ufffd" in p["text"] for p in hat) or len(hat) == 1


@pytest.mark.parametrize("persona", PERSONAS, ids=lambda p: p.id)
def test_persona_token_budget(tok, persona):
    assert 1 <= len(persona.examples) <= 2 or persona.id == "assistant"
    assert prefix_token_count(tok, persona) <= 200


# ---------------------------------------------------------------- conversations
def test_conversation_crud(client):
    r = client.post("/api/conversations", json={"persona_id": "magician"})
    assert r.status_code == 201
    convo = r.json()
    cid = convo["id"]
    assert convo["persona_id"] == "magician" and convo["title"] is None

    assert client.post("/api/conversations", json={"persona_id": "nobody"}).status_code == 400

    second = client.post("/api/conversations", json={"persona_id": "assistant", "title": "B"}).json()
    listed = client.get("/api/conversations").json()
    assert [c["id"] for c in listed] == [second["id"], cid]          # newest first

    patched = client.patch(f"/api/conversations/{cid}",
                           json={"title": "Moon talk", "system_prompt": "Be brief."}).json()
    assert patched["title"] == "Moon talk" and patched["system_prompt"] == "Be brief."
    assert patched["persona_id"] == "magician"                       # untouched

    got = client.get(f"/api/conversations/{cid}").json()
    assert got["title"] == "Moon talk" and got["messages"] == []

    assert client.delete(f"/api/conversations/{cid}").json() == {"ok": True}
    assert client.get(f"/api/conversations/{cid}").status_code == 404
    assert client.delete(f"/api/conversations/{cid}").status_code == 404


def test_streaming_and_persistence(client):
    cid = client.post("/api/conversations", json={"persona_id": "assistant"}).json()["id"]
    body = {"content": "Hi there, how are you doing today?", "max_new_tokens": 5}
    with client.stream("POST", f"/api/conversations/{cid}/messages", json=body) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        events = read_events(r)

    types = [e["type"] for e in events]
    assert types[-1] == "done", events
    assert types[0] == "guard" and events[0]["decision"]["verdict"] == "allow"   # input check
    assert set(types[1:-1]) <= {"token"}
    done = events[-1]
    assert 0 < done["tokens"] <= 5
    assert done["context_limit"] == 64
    assert done["context_tokens"] <= 64
    streamed = "".join(e["text"] for e in events if e["type"] == "token")

    convo = client.get(f"/api/conversations/{cid}").json()
    assert convo["title"] == "Hi there, how are you doing today?"
    user, assistant = convo["messages"]
    assert user["role"] == "user" and user["content"] == body["content"]
    assert assistant["role"] == "assistant" and assistant["content"] == streamed
    assert assistant["meta"]["tokens"] == done["tokens"]
    assert assistant["meta"]["interrupted"] is False


def test_disconnect_saves_partial_reply_and_frees_lock(client):
    """A client that goes away mid-stream closes the generator (GeneratorExit):
    the partial reply must be saved and the generation lock released."""
    from server import db
    from server.app import NewMessage, reply_stream

    st = client.app.state
    cid = client.post("/api/conversations", json={}).json()["id"]
    with db.connect(st.settings.db_path) as c:
        user_id = db.add_message(c, cid, "user", "Tell me a long story")
        convo, messages = db.get_conversation(c, cid), db.get_messages(c, cid)

    gen = reply_stream(st, convo, user_id, messages, NewMessage(content="x", max_new_tokens=20))
    assert json.loads(next(gen)[len("data: "):])["type"] == "guard"      # the input check
    first = json.loads(next(gen)[len("data: "):])
    assert first["type"] == "token"
    assert st.lock.locked()
    gen.close()                                   # what a disconnect does
    assert not st.lock.locked()

    saved = client.get(f"/api/conversations/{cid}").json()["messages"][-1]
    assert saved["role"] == "assistant"
    assert saved["content"].startswith(first["text"])
    assert saved["meta"]["interrupted"] is True
    assert saved["meta"]["tokens"] >= 1


def test_long_title_is_cut(client):
    cid = client.post("/api/conversations", json={}).json()["id"]
    with client.stream("POST", f"/api/conversations/{cid}/messages",
                       json={"content": "word " * 30, "max_new_tokens": 1}) as r:
        read_events(r)
    assert len(client.get(f"/api/conversations/{cid}").json()["title"]) == 40


def test_message_to_missing_conversation(client):
    r = client.post("/api/conversations/nope/messages", json={"content": "hi"})
    assert r.status_code == 404


# ---------------------------------------------------------------- prompting
def test_pinned_prefix_survives_trimming(tok):
    persona = get_persona("trickster")
    history = []
    for i in range(20):
        history.append({"role": "user", "content": f"Question {i}: " + "tell me more " * 30})
        history.append({"role": "assistant", "content": f"Answer {i}: " + "forsooth " * 40})
    history.append({"role": "user", "content": "The newest question?"})

    ids, stats = build_prompt(tok, persona, None, history, max_new_tokens=300, block_size=1024,
                              max_history_messages=8)
    text = tok.decode(ids)
    assert len(ids) + 300 <= 1024 and stats["fits"]
    assert stats["total_tokens"] == len(ids)
    assert stats["dropped_messages"] > 0
    assert text.startswith("<|bos|><|user_start|>" + persona.system)    # system pinned first
    for user, assistant in persona.examples:                            # examples pinned
        assert user in text and assistant in text
    assert text.endswith("The newest question?<|user_end|><|assistant_start|>")
    assert "Question 0:" not in text                                     # oldest dropped

    # A custom system prompt replaces the persona's, examples stay.
    ids, _ = build_prompt(tok, persona, "Speak only in haiku.", history[-1:], 300, 1024)
    text = tok.decode(ids)
    assert "Speak only in haiku." in text and persona.system not in text
    assert persona.examples[0][0] in text


def test_history_starts_with_user(tok):
    persona = get_persona("assistant")
    history = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
               {"role": "user", "content": "c"}]
    ids, stats = build_prompt(tok, persona, None, history, 10, 1024, max_history_messages=2)
    assert stats["history_messages"] == 1          # the lone assistant message was dropped
    assert tok.decode(ids).endswith("<|user_start|>" + persona.system + "\n\nc<|user_end|><|assistant_start|>")


# ---------------------------------------------------------------- repetition penalty
def test_repetition_penalty_off_matches_old_generate(model_dir, tok):
    model, _ = load_exported(model_dir)
    idx = torch.tensor([render_for_reply(tok, [{"role": "user", "content": "Hello!"}])])

    # Greedy: the same tokens as a plain argmax loop (no cache, no penalty).
    ref = idx
    for _ in range(12):
        logits, _ = model(ref)
        ref = torch.cat([ref, logits[:, -1].argmax(-1, keepdim=True)], dim=1)
    assert torch.equal(model.generate(idx, 12, temperature=0, repetition_penalty=1.0), ref)

    # Sampling: same seed, default vs explicit 1.0, identical.
    torch.manual_seed(1)
    a = model.generate(idx, 12, temperature=0.8, top_k=20)
    torch.manual_seed(1)
    b = model.generate(idx, 12, temperature=0.8, top_k=20, repetition_penalty=1.0)
    assert torch.equal(a, b)


def test_repetition_penalty_exempts_stop_token(model_dir, tok):
    model, _ = load_exported(model_dir)
    stop = tok.special["<|assistant_end|>"]
    convo = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"},
             {"role": "user", "content": "Again"}]
    idx = torch.tensor([render_for_reply(tok, convo)])      # contains the stop token
    assert stop in idx[0].tolist()

    # Make the stop token the clear favourite (logit 10; random logits are ~1).
    def boost_stop(module, inputs, output):
        output[..., stop] = 10.0
        return output

    model.lm_head.register_forward_hook(boost_stop)
    out = model.generate(idx, 1, temperature=0, stop_token=stop, repetition_penalty=50.0)
    assert out[0, -1].item() == stop          # exempt: still 10, still wins
    # Without the exemption, 10 / 50 = 0.2 would lose: check that it really is penalised.
    out = model.generate(idx, 1, temperature=0, stop_token=None, repetition_penalty=50.0)
    assert out[0, -1].item() != stop


# ---------------------------------------------------------------- penalty_start (Phase 2, A1)
def force_logits(model, scores):
    """Make the model always output the given {token_id: logit} (0 for the rest)."""
    def hook(module, inputs, output):
        output.zero_()
        for token, value in scores.items():
            output[..., token] = value
        return output
    return model.lm_head.register_forward_hook(hook)


def test_penalty_start_zero_is_the_old_behavior(model_dir, tok):
    model, _ = load_exported(model_dir)
    idx = torch.tensor([render_for_reply(tok, [{"role": "user", "content": "Hello hello hello!"}])])
    torch.manual_seed(3)
    a = model.generate(idx, 12, temperature=0.8, top_k=20, repetition_penalty=1.4)
    torch.manual_seed(3)
    b = model.generate(idx, 12, temperature=0.8, top_k=20, repetition_penalty=1.4, penalty_start=0)
    assert torch.equal(a, b)
    # And 0 really penalizes the prompt: a prompt token at logit 10 vs a new token at 9.
    prompt_token = idx[0, 3].item()
    new_token = next(t for t in range(300, tok.vocab_size) if t not in idx[0].tolist())
    force_logits(model, {prompt_token: 10.0, new_token: 9.0})
    out = model.generate(idx, 1, temperature=0, repetition_penalty=2.0)       # 10 / 2 = 5 < 9
    assert out[0, -1].item() == new_token


def test_penalty_start_skips_the_prefix(model_dir, tok):
    model, _ = load_exported(model_dir)
    idx = torch.tensor([render_for_reply(tok, [{"role": "user", "content": "Behold the moon!"}])])
    prompt_token = idx[0, 3].item()           # sits at position 3 (and maybe later)
    last_seen = max(i for i, t in enumerate(idx[0].tolist()) if t == prompt_token)
    new_token = next(t for t in range(300, tok.vocab_size) if t not in idx[0].tolist())
    force_logits(model, {prompt_token: 10.0, new_token: 9.0})

    # Every occurrence is before penalty_start: not penalized, 10 wins.
    out = model.generate(idx, 1, temperature=0, repetition_penalty=2.0, penalty_start=last_seen + 1)
    assert out[0, -1].item() == prompt_token
    # Once the model writes it itself (position >= penalty_start), it IS penalized.
    out = model.generate(idx, 2, temperature=0, repetition_penalty=2.0, penalty_start=last_seen + 1)
    assert out[0, -2].item() == prompt_token and out[0, -1].item() == new_token


def test_server_does_not_penalize_the_persona_prefix(client, monkeypatch):
    model = client.app.state.holder.model
    seen = {}
    original = model.generate_stream

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(model, "generate_stream", spy)
    cid = client.post("/api/conversations", json={"persona_id": "assistant"}).json()["id"]
    with client.stream("POST", f"/api/conversations/{cid}/messages",
                       json={"content": "Hi", "max_new_tokens": 2}) as r:
        read_events(r)
    meta = client.get(f"/api/conversations/{cid}").json()["messages"][-1]["meta"]
    assert seen["penalty_start"] == meta["prompt"]["prefix_tokens"] > 0
    assert seen["repetition_penalty"] == 1.15


# ---------------------------------------------------------------- int8 + export files (A2, A3)
@pytest.mark.parametrize("mode", ["int8", "int8-keephead"])
def test_int8_quantization(model_dir, tmp_path, monkeypatch, mode):
    monkeypatch.setenv("MODEL_DIR", model_dir)
    monkeypatch.delenv("MODEL_REPO", raising=False)
    monkeypatch.setenv("DEVICE", "cpu")
    monkeypatch.setenv("QUANTIZE", mode)
    monkeypatch.setenv("DB_PATH", str(tmp_path / "chats.db"))
    from server.app import create_app

    with TestClient(create_app()) as c:
        wait_until_ready(c)
        info = c.get("/api/info").json()
        assert info["quantize"] == mode
        float_model, _ = load_exported(model_dir)
        assert info["parameters"] == float_model.num_params()     # counted before quantizing
        model = c.app.state.holder.model
        fc = model.blocks[0].mlp.fc
        assert isinstance(fc, torch.ao.nn.quantized.dynamic.Linear)
        assert fc.weight().dtype == torch.qint8
        if mode == "int8-keephead":
            # The output head stays a float32 nn.Linear, still tied to the embedding.
            assert type(model.lm_head) is torch.nn.Linear
            assert model.lm_head.weight is model.wte.weight
            assert model.lm_head.weight.dtype == torch.float32
        else:
            assert isinstance(model.lm_head, torch.ao.nn.quantized.dynamic.Linear)
        cid = c.post("/api/conversations", json={}).json()["id"]
        with c.stream("POST", f"/api/conversations/{cid}/messages",
                      json={"content": "Hi", "max_new_tokens": 3}) as r:
            assert read_events(r)[-1]["type"] == "done"


def test_info_reports_no_quantization_by_default(client):
    assert client.get("/api/info").json()["quantize"] == "none"


def test_exported_files_are_world_readable(model_dir):
    import os
    import stat

    for name in ("model.safetensors", "config.json", "tokenizer.json"):
        mode = stat.S_IMODE(os.stat(os.path.join(model_dir, name)).st_mode)
        assert mode == 0o644, (name, oct(mode))


def test_unknown_quantize_mode_is_rejected(monkeypatch):
    from server.config import load_settings

    monkeypatch.setenv("QUANTIZE", "int4")
    with pytest.raises(ValueError, match="int8-keephead"):
        load_settings()


# ---------------------------------------------------------------- background loading (B3)
@pytest.fixture
def slow_client(model_dir, tmp_path, monkeypatch):
    """A server whose model load waits until the test sets `release`."""
    import server.model_loader as loader

    release = threading.Event()
    real_load_exported = loader.load_exported

    def held_load_exported(*args, **kwargs):
        assert release.wait(30), "test never released the model load"
        return real_load_exported(*args, **kwargs)

    monkeypatch.setattr(loader, "load_exported", held_load_exported)
    monkeypatch.setenv("MODEL_DIR", model_dir)
    monkeypatch.delenv("MODEL_REPO", raising=False)
    monkeypatch.setenv("DEVICE", "cpu")
    monkeypatch.setenv("DB_PATH", str(tmp_path / "chats.db"))
    from server.app import create_app

    with TestClient(create_app()) as c:
        yield c, release
        release.set()


def test_server_answers_while_the_model_loads(slow_client):
    c, release = slow_client
    health = c.get("/api/health").json()
    assert health["ok"] is True and health["model"] == "loading"

    # Things that don't need the model work right away.
    assert c.get("/api/personas").status_code == 200
    cid = c.post("/api/conversations", json={"persona_id": "magician"}).json()["id"]
    assert c.get("/api/conversations").status_code == 200

    # Things that do need it: 503, a clear message, and the status in a header.
    for r in (c.post("/api/tokenize", json={"text": "hi"}), c.get("/api/info"),
              c.post(f"/api/conversations/{cid}/messages", json={"content": "hi"})):
        assert r.status_code == 503
        assert r.headers["x-model-status"] == "loading"
        assert "still loading" in r.json()["detail"]
    # The refused message was not saved.
    assert c.get(f"/api/conversations/{cid}").json()["messages"] == []

    release.set()
    wait_until_ready(c)
    assert c.post("/api/tokenize", json={"text": "hi"}).status_code == 200


def test_downloading_status(model_dir, tmp_path, monkeypatch):
    import server.model_loader as loader

    release = threading.Event()

    cache = tmp_path / "hf-cache"
    (cache / "already-there").mkdir(parents=True)
    (cache / "already-there" / "old.bin").write_bytes(b"x" * 500)     # not part of this download

    def fake_download(holder, repo):
        holder.total_bytes = 1_865_841_360
        holder.cache_dir = str(cache)
        holder.cache_start_bytes = loader.folder_bytes(str(cache))
        holder.set("downloading", f"Downloading {repo} (1.9 GB) from Hugging Face")
        (cache / "blobs").mkdir()
        (cache / "blobs" / "abc.incomplete").write_bytes(b"y" * 1234)  # a partial download
        assert release.wait(30)
        return model_dir

    monkeypatch.setattr(loader, "download", fake_download)
    monkeypatch.delenv("MODEL_DIR", raising=False)
    monkeypatch.setenv("MODEL_REPO", "someone/mini-llm-1b-chat")
    monkeypatch.setenv("DEVICE", "cpu")
    monkeypatch.setenv("DB_PATH", str(tmp_path / "chats.db"))
    from server.app import create_app

    with TestClient(create_app()) as c:
        deadline = time.time() + 10
        while c.get("/api/health").json()["model"] != "downloading" and time.time() < deadline:
            time.sleep(0.02)
        health = c.get("/api/health").json()
        assert health["model"] == "downloading"
        assert health["total_bytes"] == 1_865_841_360
        assert health["downloaded_bytes"] == 1234        # only what this download added
        r = c.post("/api/tokenize", json={"text": "hi"})
        assert r.status_code == 503 and "downloading" in r.json()["detail"]
        release.set()
        wait_until_ready(c)
        assert c.get("/api/info").json()["model_source"] == "hf:someone/mini-llm-1b-chat"


def test_load_error_is_reported(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "no-such-model"))
    monkeypatch.delenv("MODEL_REPO", raising=False)
    monkeypatch.setenv("DEVICE", "cpu")
    monkeypatch.setenv("DB_PATH", str(tmp_path / "chats.db"))
    from server.app import create_app

    with TestClient(create_app()) as c:
        deadline = time.time() + 10
        while c.get("/api/health").json()["model"] == "loading" and time.time() < deadline:
            time.sleep(0.02)
        health = c.get("/api/health").json()
        assert health["model"] == "error"
        assert "FileNotFoundError" in health["detail"]
        r = c.post("/api/tokenize", json={"text": "hi"})
        assert r.status_code == 503 and r.headers["x-model-status"] == "error"
        assert "failed to load" in r.json()["detail"]


def test_torch_threads_setting(monkeypatch):
    import os

    from server.config import load_settings

    monkeypatch.setenv("TORCH_THREADS", "3")
    assert load_settings().torch_threads == 3
    monkeypatch.setenv("TORCH_THREADS", "auto")
    assert load_settings().torch_threads == max(1, (os.cpu_count() or 2) // 2)
    monkeypatch.setenv("TORCH_THREADS", "0")
    with pytest.raises(ValueError):
        load_settings()


# ---------------------------------------------------------------- streaming loader (Phase 4a, A)
@pytest.mark.parametrize("mode", ["none", "int8", "int8-keephead"])
def test_streaming_loader_matches_the_old_loader(model_dir, tok, mode):
    """Block-by-block loading (+ quantizing) must give exactly the same model as
    loading everything and quantizing afterwards."""
    from minillm.weights import load_exported_full

    old, _ = load_exported_full(model_dir, quantize=mode)
    new, _ = load_exported(model_dir, quantize=mode)
    assert new.n_params == old.n_params
    for prompt in ["Hello!", "What is the capital of France?", "Tell me a short story."]:
        idx = torch.tensor([render_for_reply(tok, [{"role": "user", "content": prompt}])])
        assert torch.equal(new.generate(idx, 20, temperature=0), old.generate(idx, 20, temperature=0))
    if mode == "int8":
        assert isinstance(new.lm_head, torch.ao.nn.quantized.dynamic.Linear)
    else:
        assert new.lm_head.weight is new.wte.weight            # still tied
    assert not any(t.is_meta for t in new.parameters())


def test_streaming_loader_rejects_mismatched_weights(model_dir, tmp_path):
    import json
    import shutil

    from minillm.weights import load_exported as load

    bad = tmp_path / "bad"
    shutil.copytree(model_dir, bad)
    config = json.loads((bad / "config.json").read_text())
    config["n_layer"] += 1                                    # file has one block fewer
    (bad / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="blocks.2"):
        load(str(bad))


def test_quantized_engine_is_selected_and_reported(client):
    from minillm.quantize import select_engine

    engine = select_engine()
    assert engine in torch.backends.quantized.supported_engines
    assert torch.backends.quantized.engine == engine
    import platform
    if platform.machine().lower() in ("x86_64", "amd64"):
        assert engine in ("x86", "fbgemm")
    assert client.get("/api/info").json()["quant_engine"] == engine
