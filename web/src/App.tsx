import { useCallback, useEffect, useState } from "react";

import { api, NetworkError } from "./api";
import { Composer } from "./components/Composer";
import { MessageList } from "./components/MessageList";
import { SettingsDrawer } from "./components/SettingsDrawer";
import { Sidebar } from "./components/Sidebar";
import { usePrefs } from "./prefs";
import { suggestionsFor } from "./suggestions";
import type { Conversation, Health, ModelInfo, Persona } from "./types";
import { useChat } from "./useChat";

const HEALTH_POLL_MS = 3000;

// The open chat is kept in the address (#/c/<id>), so reload and back/forward work.
const idFromHash = (): string | null => {
  const m = /^#\/c\/([\w-]+)$/.exec(window.location.hash);
  return m?.[1] ?? null;
};

export function App() {
  const [personas, setPersonas] = useState<Persona[]>([]);
  const [info, setInfo] = useState<ModelInfo | null>(null);
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(idFromHash);
  const [backendDown, setBackendDown] = useState(false);
  const [health, setHealth] = useState<Health | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [draft, setDraft] = useState("");
  const [prefs, setPrefs] = usePrefs();

  const fail = useCallback((e: unknown) => {
    if (e instanceof NetworkError) setBackendDown(true);
    else setNotice(e instanceof Error ? e.message : String(e));
  }, []);

  const refreshList = useCallback(() => {
    api.listConversations().then(setConversations).catch(fail);
  }, [fail]);

  // Model info needs the model; everything else works while it is still loading.
  const checkHealth = useCallback(async () => {
    const h = await api.health();
    setHealth(h);
    if (h.model === "ready") setInfo(await api.info());
    return h;
  }, []);

  /** Load everything that doesn't need the model. Returns whether it worked. */
  const init = useCallback(async () => {
    try {
      const [p, c] = await Promise.all([api.personas(), api.listConversations()]);
      setPersonas(p);
      setConversations(c);
      setBackendDown(false);
      setNotice(null);
      await checkHealth();
      return true;
    } catch (e) {
      fail(e);
      return false;
    }
  }, [fail, checkHealth]);

  useEffect(() => {
    void init();
  }, [init]);

  // Until the model is ready (first start: downloading it), ask again every 3 s.
  const modelStatus = health?.model;
  useEffect(() => {
    if (backendDown || !modelStatus || modelStatus === "ready" || modelStatus === "error") return;
    const timer = setInterval(() => {
      checkHealth().catch(fail);
    }, HEALTH_POLL_MS);
    return () => clearInterval(timer);
  }, [backendDown, modelStatus, checkHealth, fail]);
  const modelReady = modelStatus === "ready";
  const guard = health?.guard;
  const guardName = guard && guard.name !== "none"
    ? guard.label + (guard.status === "error" ? " (failed to load)" : "") : guard ? "none" : null;

  useEffect(() => {
    const onHash = () => setSelectedId(idFromHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  const select = useCallback((id: string | null) => {
    window.location.hash = id ? `/c/${id}` : "";
    setSelectedId(id);
  }, []);

  const chat = useChat(selectedId, info?.context_length ?? 1024, refreshList);
  const { conversation, setConversation, reload: reloadChat } = chat;

  // Server unreachable (e.g. the page opened before the api container answers,
  // on a first start): keep trying every 3 s, then pick up where we were.
  useEffect(() => {
    if (!backendDown) return;
    const timer = setInterval(() => {
      void init().then((ok) => {
        if (ok) void reloadChat();
      });
    }, HEALTH_POLL_MS);
    return () => clearInterval(timer);
  }, [backendDown, init, reloadChat]);
  const persona = personas.find((p) => p.id === conversation?.persona_id);

  // A deleted or unknown conversation in the address: go back to the start page.
  // (If the server is just unreachable, keep the address and show the banner.)
  useEffect(() => {
    const err = chat.loadError;
    if (!err || !selectedId) return;
    if (err.network) {
      setBackendDown(true);
    } else if (err.notFound) {
      setNotice("That chat doesn't exist any more.");
      select(null);
    } else {
      setNotice(`Couldn't open that chat: ${err.message}`);
    }
  }, [chat.loadError, selectedId, select]);

  const patchConversation = async (id: string, patch: Parameters<typeof api.updateConversation>[1]) => {
    try {
      const updated = await api.updateConversation(id, patch);
      setConversations((cs) => cs.map((c) => (c.id === id ? updated : c)));
      if (conversation?.id === id) setConversation({ ...conversation, ...updated });
    } catch (e) {
      fail(e);
    }
  };

  const create = async (personaId: string) => {
    try {
      const c = await api.createConversation({ persona_id: personaId });
      setConversations((cs) => [c, ...cs]);
      select(c.id);
    } catch (e) {
      fail(e);
    }
  };

  const remove = async (id: string) => {
    try {
      await api.deleteConversation(id);
      setConversations((cs) => cs.filter((c) => c.id !== id));
      if (id === selectedId) select(null);
    } catch (e) {
      fail(e);
    }
  };

  const send = (text: string) => {
    if (!text.trim()) return;
    setDraft("");
    void chat.send(text.trim(), prefs);
  };

  const drawerOpen = prefs.drawerOpen;

  return (
    <div className={`app${drawerOpen ? " with-drawer" : ""}`}>
      <Sidebar
        conversations={conversations}
        personas={personas}
        selectedId={selectedId}
        onSelect={select}
        onCreate={(id) => void create(id)}
        onRename={(id, title) => void patchConversation(id, { title })}
        onDelete={(id) => void remove(id)}
      />

      <main className="main">
        {backendDown && (
          <div className="banner error" role="alert">
            <span>Can't reach the chat server. Retrying every few seconds…</span>
            <button type="button" className="button small"
                    onClick={() => void init().then((ok) => { if (ok) void reloadChat(); })}>
              Retry now
            </button>
          </div>
        )}
        {!backendDown && health && !modelReady && (
          <ModelBanner health={health} onRetry={() => void checkHealth().catch(fail)} />
        )}
        {notice && !backendDown && (
          <div className="banner warn" role="status">
            <span>{notice}</span>
            <button type="button" className="icon-button" aria-label="Dismiss" onClick={() => setNotice(null)}>✕</button>
          </div>
        )}

        <header className="chat-header">
          {conversation ? (
            <div className="persona-select">
              <label htmlFor="persona">Persona</label>
              <select
                id="persona"
                value={conversation.persona_id}
                disabled={chat.streaming}
                onChange={(e) => void patchConversation(conversation.id, { persona_id: e.target.value })}
              >
                {personas.map((p) => (
                  <option key={p.id} value={p.id}>{p.emoji} {p.name}</option>
                ))}
              </select>
            </div>
          ) : (
            <h1 className="app-title">mini-llm</h1>
          )}
          <div className="header-actions">
            <label className="toggle">
              <input type="checkbox" checked={prefs.guardrails}
                     onChange={(e) => setPrefs({ guardrails: e.target.checked })} />
              <span>Guardrails</span>
              {guardName && <span className="toggle-guard">· {guardName}</span>}
            </label>
            <button type="button" className="button" aria-expanded={drawerOpen} aria-controls="settings"
                    onClick={() => setPrefs({ drawerOpen: !drawerOpen })}>
              ⚙ Settings
            </button>
          </div>
        </header>

        <section className="chat" aria-label="Chat">
          {conversation ? (
            <MessageList
              messages={chat.messages}
              persona={persona}
              suggestions={suggestionsFor(conversation.persona_id)}
              onSuggestion={send}
              disabled={chat.streaming || backendDown || !modelReady}
            />
          ) : selectedId && chat.loading ? (
            <p className="muted center">Loading…</p>
          ) : (
            <Welcome personas={personas} onCreate={(id) => void create(id)} disabled={backendDown} />
          )}
        </section>

        <Composer
          value={draft}
          onChange={setDraft}
          onSend={() => send(draft)}
          onStop={chat.stop}
          streaming={chat.streaming}
          disabled={!conversation || backendDown || !modelReady}
          disabledReason={backendDown ? "Waiting for the chat server…"
            : !modelReady && conversation ? "Waiting for the model to load…" : undefined}
        />
      </main>

      {drawerOpen && (
        <div id="settings" className="drawer-wrap">
          <SettingsDrawer
            conversation={conversation}
            persona={persona}
            info={info}
            prefs={prefs}
            onPrefs={setPrefs}
            onSystemPrompt={(value) =>
              conversation ? patchConversation(conversation.id, { system_prompt: value }) : Promise.resolve()}
            context={chat.context}
            composerText={draft}
            decisions={chat.decisions}
            onClose={() => setPrefs({ drawerOpen: false })}
          />
        </div>
      )}
    </div>
  );
}

function Welcome({ personas, onCreate, disabled }: {
  personas: Persona[]; onCreate: (id: string) => void; disabled: boolean;
}) {
  return (
    <div className="empty-state">
      <div className="empty-emoji" aria-hidden="true">🧠</div>
      <h2>A 1B-parameter model, built from scratch</h2>
      <p className="muted">Pick a persona to start a chat. Replies run on this machine, so they take a moment.</p>
      <div className="suggestions" role="group" aria-label="Start a chat with">
        {personas.map((p) => (
          <button key={p.id} type="button" className="suggestion" disabled={disabled} onClick={() => onCreate(p.id)}>
            <span aria-hidden="true">{p.emoji}</span> {p.name}
          </button>
        ))}
      </div>
    </div>
  );
}

/** First start: the model downloads (≈1.9 GB) and loads in the background. */
function ModelBanner({ health, onRetry }: { health: Health; onRetry: () => void }) {
  if (health.model === "error") {
    return (
      <div className="banner error" role="alert">
        <span>The model failed to load: {health.detail ?? "unknown error"}. Check the server logs.</span>
        <button type="button" className="button small" onClick={onRetry}>Check again</button>
      </div>
    );
  }
  let text = "Loading the model… (usually under a minute)";
  let pct: number | null = null;
  const guard = health.guard;
  if (guard && (guard.status === "downloading" || guard.status === "loading")) {
    text = guard.status === "downloading"
      ? `Downloading the safety checker (${guard.label}, first start only)…`
      : "Loading the safety checker…";
  } else if (health.model === "downloading") {
    const total = health.total_bytes ?? null;
    const size = total ? `${(total / 1e9).toFixed(1)} GB` : "1.9 GB";
    text = `Downloading the model (≈${size}, first start only)…`;
    if (total && health.downloaded_bytes !== undefined) {
      pct = Math.min(100, Math.round((health.downloaded_bytes / total) * 100));
    }
  }
  return (
    <div className="banner info" role="status" aria-live="polite">
      <span className="spinner" aria-hidden="true" />
      <span className="banner-text">
        {text}
        {pct !== null && <strong> {pct}%</strong>}
        <span className="muted"> You can browse your chats meanwhile.</span>
      </span>
      {pct !== null && (
        <div className="download-bar" role="progressbar" aria-label="Model download" aria-valuemin={0}
             aria-valuemax={100} aria-valuenow={pct}>
          <div style={{ width: `${pct}%` }} />
        </div>
      )}
    </div>
  );
}
