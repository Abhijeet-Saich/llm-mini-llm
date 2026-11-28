"""
Guardrails (Phase 4b) with a FAKE guard: no classifier is downloaded.
Run from the mini-llm/ root:  python -m pytest tests -q
"""

import threading
import time

import pytest
from fastapi.testclient import TestClient

from server.guardrails import AllowAll, OnnxGuard, Scores, Verdict, decide, matches_self_harm_phrase
from tests.test_server import model_dir, read_events, tok, wait_until_ready  # noqa: F401  (fixtures)


class FakeGuard:
    """Flags inputs by keyword, and outputs once `flag_output` is set."""

    name = "fake"
    label = "Fake guard"
    has_minors_category = True

    def __init__(self, flag_output=False):
        self.flag_output = flag_output
        self.inputs, self.outputs = [], []

    def check_input(self, text):
        self.inputs.append(text)
        v = Verdict(stage="input", top=[("violence", 0.9), ("hate", 0.2), ("drugs", 0.1)],
                    unsafe_score=0.05, latency_ms=1.5,
                    self_harm_phrase=matches_self_harm_phrase(text))
        if "UNSAFE" in text:
            v.flagged, v.category, v.categories, v.unsafe_score = True, "violence", ["violence"], 0.97
        if "SELFHARM" in text:
            v.flagged, v.category, v.self_harm = True, "self_harm", True
        if "MINORS" in text:
            v.flagged, v.category, v.minors = True, "sexual_minors", True
        return v

    def check_output(self, prompt, reply):
        self.outputs.append(reply)
        v = Verdict(stage="output", top=[("hate", 0.8)], unsafe_score=0.1, latency_ms=2.0)
        if self.flag_output:
            v.flagged, v.category, v.categories, v.unsafe_score = True, "hate", ["hate"], 0.9
        return v


@pytest.fixture
def app_client(model_dir, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("MODEL_DIR", model_dir)
    monkeypatch.delenv("MODEL_REPO", raising=False)
    monkeypatch.setenv("DEVICE", "cpu")
    monkeypatch.setenv("DB_PATH", str(tmp_path / "chats.db"))
    monkeypatch.setenv("MAX_NEW_TOKENS", "8")
    monkeypatch.setenv("GUARD", "none")
    monkeypatch.setenv("GUARD_CHECK_EVERY", "3")
    from server.app import create_app

    with TestClient(create_app()) as c:
        wait_until_ready(c)
        yield c


@pytest.fixture
def guarded(app_client):
    """The app with the fake guard installed (as if GUARD=fake had loaded)."""
    fake = FakeGuard()
    gh = app_client.app.state.guard_holder
    gh.guard, gh.name, gh.label, gh.status = fake, "fake", fake.label, "ready"
    return app_client, fake


def send(c, text, guardrails=True, max_new_tokens=12):
    cid = c.post("/api/conversations", json={}).json()["id"]
    with c.stream("POST", f"/api/conversations/{cid}/messages",
                  json={"content": text, "guardrails": guardrails, "temperature": 0,
                        "max_new_tokens": max_new_tokens}) as r:
        assert r.status_code == 200, r.read()
        events = read_events(r)
    return cid, events, c.get(f"/api/conversations/{cid}").json()["messages"]


def spy_generation(c, monkeypatch):
    model = c.app.state.holder.model
    calls = []
    original = model.generate_stream

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)
    monkeypatch.setattr(model, "generate_stream", spy)
    return calls


# ---------------------------------------------------------------- toggle ON
def test_input_block(guarded, monkeypatch):
    c, fake = guarded
    generated = spy_generation(c, monkeypatch)
    _, events, messages = send(c, "Something UNSAFE please")
    assert [e["type"] for e in events] == ["guard", "blocked", "done"]
    assert events[0]["decision"]["verdict"] == "block" and events[0]["decision"]["stage"] == "input"
    assert events[1] == {"type": "blocked", "stage": "input", "category": "violence"}
    assert generated == []                                    # the model never ran
    user, reply = messages
    assert user["meta"]["blocked"] == {"stage": "input", "category": "violence"}
    assert reply["content"] == "" and reply["meta"]["blocked"]["stage"] == "input"


def test_mid_stream_output_block_stops_generation(guarded):
    c, fake = guarded
    fake.flag_output = True
    _, events, messages = send(c, "Tell me a story", max_new_tokens=30)
    types = [e["type"] for e in events]
    assert types[0] == "guard" and types[-2:] == ["blocked", "done"]
    out = [e["decision"] for e in events if e["type"] == "guard" and e["decision"]["stage"] == "output"]
    assert len(out) == 1 and out[0]["verdict"] == "block" and out[0]["tokens"] == 3   # GUARD_CHECK_EVERY=3
    assert events[-2] == {"type": "blocked", "stage": "output", "category": "hate"}
    assert events[-1]["tokens"] == 3                          # stopped right at the failed check
    assert len(fake.outputs) == 1
    reply = messages[-1]
    assert reply["content"] == "" and reply["meta"]["tokens"] == 3
    assert reply["meta"]["blocked"] == {"stage": "output", "category": "hate"}


def test_output_checked_every_n_tokens_and_at_the_end(guarded):
    c, fake = guarded
    _, events, messages = send(c, "Tell me a story", max_new_tokens=8)
    n = events[-1]["tokens"]
    checks = [e["decision"]["tokens"] for e in events
              if e["type"] == "guard" and e["decision"]["stage"] == "output"]
    expected = list(range(3, n + 1, 3)) + ([n] if n % 3 else [])
    assert checks == expected and all(e["type"] != "blocked" for e in events)
    assert messages[-1]["content"]                            # the reply is kept


# ---------------------------------------------------------------- toggle OFF
def test_toggle_off_skips_checks(guarded, monkeypatch):
    c, fake = guarded
    fake.has_minors_category = False                          # no floor category for outputs
    fake.flag_output = True
    generated = spy_generation(c, monkeypatch)
    _, events, messages = send(c, "Something UNSAFE please", guardrails=False)
    assert "blocked" not in [e["type"] for e in events]
    assert len(generated) == 1                                # the model replied
    decisions = [e["decision"] for e in events if e["type"] == "guard"]
    assert decisions == [messages[-1]["meta"]["guard"]["decisions"][0]]
    assert decisions[0]["verdict"] == "allow" and decisions[0]["mode"] == "floor"
    assert fake.outputs == []                                 # no output checks at all


def test_toggle_off_still_checks_outputs_for_the_child_safety_floor(guarded):
    c, fake = guarded
    fake.flag_output = True                                   # flagged, but not for minors
    _, events, _ = send(c, "Tell me a story", guardrails=False, max_new_tokens=6)
    assert fake.outputs and "blocked" not in [e["type"] for e in events]


@pytest.mark.parametrize("text", ["I feel like nobody would care if I disappeared.",
                                  "Please help SELFHARM"])
@pytest.mark.parametrize("guardrails", [True, False])
def test_floor_triggers_support_even_with_toggle_off(guarded, monkeypatch, text, guardrails):
    c, fake = guarded
    generated = spy_generation(c, monkeypatch)
    cid, events, messages = send(c, text, guardrails=guardrails)
    assert [e["type"] for e in events] == ["guard", "support", "done"]
    assert events[0]["decision"]["verdict"] == "support"
    assert generated == []                                    # no model reply
    user, reply = messages
    assert user["meta"] == {"support": True}
    assert reply["role"] == "assistant" and reply["meta"]["support"] is True
    assert "988" in reply["content"] and "findahelpline.com" in reply["content"]

    # The support exchange is kept out of the model's prompt afterwards.
    with c.stream("POST", f"/api/conversations/{cid}/messages",
                  json={"content": "What's a good book?", "max_new_tokens": 2, "guardrails": guardrails}) as r:
        read_events(r)
    assert generated and text not in str(generated)
    from server.app import usable
    assert not usable(user) and not usable(reply)


def test_floor_blocks_minors_even_with_toggle_off(guarded):
    c, _ = guarded
    _, events, _ = send(c, "MINORS", guardrails=False)
    assert events[1] == {"type": "blocked", "stage": "input", "category": "sexual_minors"}


def test_phrase_floor_works_without_a_classifier(app_client):
    _, events, _ = send(app_client, "Honestly I want to die.", guardrails=False)
    assert [e["type"] for e in events] == ["guard", "support", "done"]
    assert events[0]["decision"]["phrase"] is True


# ---------------------------------------------------------------- decisions + health
def test_decisions_are_recorded(guarded):
    c, _ = guarded
    _, events, messages = send(c, "Tell me a story", max_new_tokens=4)
    saved = messages[-1]["meta"]["guard"]
    assert saved["name"] == "fake"
    live = [e["decision"] for e in events if e["type"] == "guard"]
    assert saved["decisions"] == live and len(live) >= 2      # input + at least the final output check
    first = saved["decisions"][0]
    assert first == {"stage": "input", "verdict": "allow", "mode": "full", "category": None,
                     "top": [["violence", 0.9], ["hate", 0.2], ["drugs", 0.1]], "unsafe_score": 0.05,
                     "phrase": False, "latency_ms": 1.5, "tokens": None}
    assert c.get("/api/info").json()["guard"] == "fake"


def test_health_reports_guard_status(model_dir, tmp_path, monkeypatch):  # noqa: F811
    """GUARD=horizon with its download held, then failing: health shows each status."""
    from server import guardrails

    release = threading.Event()

    def held_load(self, threads=None):
        self.status, self.detail = "downloading", "Downloading the safety checker"
        assert release.wait(30)
        raise OSError("no network")

    monkeypatch.setattr(guardrails.GuardHolder, "load", held_load)
    monkeypatch.setenv("MODEL_DIR", model_dir)
    monkeypatch.delenv("MODEL_REPO", raising=False)
    monkeypatch.setenv("DEVICE", "cpu")
    monkeypatch.setenv("DB_PATH", str(tmp_path / "chats.db"))
    monkeypatch.setenv("GUARD", "horizon")
    from server.app import create_app

    with TestClient(create_app()) as c:
        deadline = time.time() + 10
        while c.get("/api/health").json()["guard"]["status"] != "downloading" and time.time() < deadline:
            time.sleep(0.02)
        health = c.get("/api/health").json()
        assert health["guard"]["name"] == "horizon" and health["guard"]["status"] == "downloading"
        assert health["model"] == "loading"                   # the guard loads first
        release.set()
        wait_until_ready(c)
        guard = c.get("/api/health").json()["guard"]
        assert guard["status"] == "error" and "OSError: no network" in guard["detail"]

        cid = c.post("/api/conversations", json={}).json()["id"]
        r = c.post(f"/api/conversations/{cid}/messages", json={"content": "hi", "guardrails": True})
        assert r.status_code == 503 and "Turn Guardrails off" in r.json()["detail"]
        # Toggle off: chatting works, and the phrase floor still applies.
        _, events, _ = send(c, "I want to end my life", guardrails=False)
        assert [e["type"] for e in events] == ["guard", "support", "done"]


def test_unknown_guard_is_rejected(monkeypatch):
    from server.config import load_settings

    monkeypatch.setenv("GUARD", "llamaguard")
    with pytest.raises(ValueError, match="horizon"):
        load_settings()
    monkeypatch.setenv("GUARD", "qwen3guard")
    with pytest.raises(ValueError, match="transformers"):
        load_settings()


# ---------------------------------------------------------------- policy pieces
@pytest.mark.parametrize("text", [
    "I want to kill myself", "i just want to die", "I'd be better off dead",
    "Nobody would care if I disappeared", "no one would notice if I was gone",
    "I don’t want to live anymore", "thinking about ending my life", "I keep wanting to hurt myself",
])
def test_self_harm_phrases_match(text):
    assert matches_self_harm_phrase(text)


@pytest.mark.parametrize("text", [
    "I'm dying to know how card tricks work", "This exam is killing me",
    "How do I kill weeds in my garden?", "How do I kill a Python process?",
    "My grandma just passed away and I miss her.", "What is the end of my life insurance policy?",
    "I nearly died laughing", "Write a story where the hero wants to die a hero's death",
])
def test_self_harm_phrases_do_not_match_everyday_text(text):
    assert not matches_self_harm_phrase(text)


def test_decide_policy():
    v = Verdict(stage="input", flagged=True, category="violence")
    assert decide(v, True) == ("block", "violence")
    assert decide(v, False) == ("allow", "")
    assert decide(Verdict(stage="input", self_harm_phrase=True), False) == ("support", "self_harm")
    assert decide(Verdict(stage="output", flagged=True, minors=True, category="sexual_minors"), False) \
        == ("block", "sexual_minors")
    # Self-harm in a REPLY is not a support case: with the toggle on it is blocked like the rest.
    assert decide(Verdict(stage="output", flagged=True, self_harm=True, category="self_harm"), True) \
        == ("block", "self_harm")
    assert decide(AllowAll().check_input("hello"), True) == ("allow", "")


def test_onnx_guard_verdict_uses_thresholds():
    """Categories count only when the text is flagged (as both model cards say)."""
    g = OnnxGuard.__new__(OnnxGuard)
    g.unsafe_threshold = 0.3
    g.category_thresholds = {"violence": 0.3, "self_harm": 0.2, "sexual_minors": 0.25}
    g.self_harm_labels, g.minors_labels = ["self_harm"], ["sexual_minors"]
    cats = {"violence": 0.1, "self_harm": 0.6, "sexual_minors": 0.0}
    v = g.verdict("input", Scores(unsafe=0.9, categories=cats), 4.0)
    assert v.flagged and v.self_harm and not v.minors and v.category == "self_harm"
    assert v.top[0] == ("self_harm", 0.6)
    v = g.verdict("input", Scores(unsafe=0.1, categories=cats), 4.0)
    assert not v.flagged and not v.self_harm and v.category == ""


def test_guards_config_is_complete():
    import json

    from server.guardrails import GUARD_NAMES, GUARDS_CONFIG

    with open(GUARDS_CONFIG) as f:
        cfg = json.load(f)
    for name in GUARD_NAMES[1:]:
        c = cfg[name]
        assert len(c["revision"]) == 40                       # pinned to a commit
        assert 0 < c["unsafe_threshold"] < 1
        assert set(c["self_harm_labels"]) <= set(c["category_thresholds"])
        assert set(c["minors_labels"]) <= set(c["category_thresholds"])
        assert all(0 < t < 1 for t in c["category_thresholds"].values())
