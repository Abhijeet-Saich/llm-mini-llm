import { useEffect, useState } from "react";

import { api } from "../api";
import { categoryLabel, type DecisionEntry } from "../guard";
import { LIMITS, type Prefs } from "../prefs";
import type { Conversation, ModelInfo, Persona, TokenPiece } from "../types";
import type { ContextUse } from "../useChat";

interface Props {
  conversation: Conversation | null;
  persona: Persona | undefined;
  info: ModelInfo | null;
  prefs: Prefs;
  onPrefs: (change: Partial<Prefs>) => void;
  onSystemPrompt: (value: string | null) => Promise<void>;
  context: ContextUse | null;
  composerText: string;
  decisions: DecisionEntry[];
  onClose: () => void;
}

export function SettingsDrawer(props: Props) {
  const { conversation, persona, info, prefs, onPrefs, context, composerText, decisions, onClose } = props;
  return (
    <aside
      className="drawer"
      aria-label="Settings"
      onKeyDown={(e) => {
        if (e.key === "Escape") onClose();
      }}
    >
      <div className="drawer-head">
        <h2>Settings</h2>
        <button type="button" className="icon-button" aria-label="Close settings" onClick={onClose}>✕</button>
      </div>

      <section>
        <h3>System prompt</h3>
        {conversation ? (
          <SystemPrompt key={conversation.id + (conversation.system_prompt ?? "")}
                        conversation={conversation} persona={persona} onSave={props.onSystemPrompt} />
        ) : (
          <p className="muted">Open a chat to edit its system prompt.</p>
        )}
      </section>

      <section>
        <h3>Generation</h3>
        <Slider id="temperature" label="Temperature" value={prefs.temperature} {...LIMITS.temperature}
                format={(v) => v.toFixed(2)} onChange={(v) => onPrefs({ temperature: v })}
                hint="0 = always the most likely word; higher = more varied." />
        <Slider id="max-new-tokens" label="Max new tokens" value={prefs.maxNewTokens} {...LIMITS.maxNewTokens}
                format={(v) => String(v)} onChange={(v) => onPrefs({ maxNewTokens: v })}
                hint="Longest reply, in tokens. On a CPU each token takes a moment." />
        <Slider id="repetition-penalty" label="Repetition penalty" value={prefs.repetitionPenalty}
                {...LIMITS.repetitionPenalty} format={(v) => v.toFixed(2)}
                onChange={(v) => onPrefs({ repetitionPenalty: v })}
                hint="Above 1 discourages repeating words already in the chat." />
      </section>

      <section>
        <h3>Under the hood</h3>
        <ModelFacts info={info} />
        <ContextBar context={context} limit={info?.context_length ?? 1024} />
        <TokenView text={composerText} />
        <Decisions decisions={decisions} hasChat={conversation !== null} />
      </section>
    </aside>
  );
}

function SystemPrompt({ conversation, persona, onSave }: {
  conversation: Conversation; persona: Persona | undefined; onSave: (v: string | null) => Promise<void>;
}) {
  const initial = conversation.system_prompt ?? persona?.system ?? "";
  const [draft, setDraft] = useState(initial);
  const [saving, setSaving] = useState(false);
  const custom = conversation.system_prompt !== null;

  const save = async (value: string | null) => {
    setSaving(true);
    try {
      await onSave(value);
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="system-prompt">
      <label htmlFor="system-prompt">
        For this chat {custom ? <span className="tag">custom</span> : <span className="tag muted">persona default</span>}
      </label>
      <textarea id="system-prompt" rows={4} value={draft} onChange={(e) => setDraft(e.target.value)} />
      <div className="row-buttons">
        <button type="button" className="button primary small" disabled={saving || draft.trim() === initial.trim()}
                onClick={() => void save(draft.trim() || null)}>
          Save
        </button>
        <button type="button" className="button small" disabled={saving || !custom}
                onClick={() => void save(null)}>
          Reset to persona default
        </button>
      </div>
    </div>
  );
}

function Slider({ id, label, value, min, max, step, format, onChange, hint }: {
  id: string; label: string; value: number; min: number; max: number; step: number;
  format: (v: number) => string; onChange: (v: number) => void; hint: string;
}) {
  return (
    <div className="slider">
      <div className="slider-label">
        <label htmlFor={id}>{label}</label>
        <output htmlFor={id}>{format(value)}</output>
      </div>
      <input id={id} type="range" min={min} max={max} step={step} value={value}
             aria-describedby={`${id}-hint`} onChange={(e) => onChange(Number(e.target.value))} />
      <p id={`${id}-hint`} className="hint">{hint}</p>
    </div>
  );
}

function ModelFacts({ info }: { info: ModelInfo | null }) {
  if (!info) return <p className="muted">Model info unavailable.</p>;
  const rows: [string, string][] = [
    ["Parameters", `${(info.parameters / 1e6).toFixed(0)}M (${info.parameters.toLocaleString()})`],
    ["Layers × heads × width", `${info.config.n_layer} × ${info.config.n_head} × ${info.config.n_embd}`],
    ["Vocabulary", info.config.vocab_size.toLocaleString()],
    ["Context", `${info.context_length} tokens`],
    ["Device", `${info.device} · ${info.dtype}${info.quantize !== "none" ? ` · ${info.quantize}` : ""}`
      + (info.threads ? ` · ${info.threads} threads` : "")],
    ...(info.quantize !== "none" && info.quant_engine
      ? [["int8 engine", info.quant_engine] as [string, string]] : []),
    ["Guardrails", info.guard === "none" ? "none (self-harm phrase list only)"
      : `${info.guard_label}${info.guard_status !== "ready" ? ` (${info.guard_status})` : ""}`],
    ["Source", info.model_source],
  ];
  return (
    <dl className="facts">
      {rows.map(([k, v]) => (
        <div key={k}>
          <dt>{k}</dt>
          <dd>{v}</dd>
        </div>
      ))}
    </dl>
  );
}

function Decisions({ decisions, hasChat }: { decisions: DecisionEntry[]; hasChat: boolean }) {
  return (
    <div className="guard-decisions">
      <div className="slider-label">
        <span id="decisions-label">Guardrail decisions</span>
        <span>{decisions.length ? `${decisions.length} checks` : ""}</span>
      </div>
      {!hasChat || decisions.length === 0 ? (
        <p className="hint">{hasChat ? "Send a message to see the safety checks for this chat."
          : "Open a chat to see its safety checks."}</p>
      ) : (
        <ol className="decisions" aria-labelledby="decisions-label">
          {[...decisions].reverse().map((d) => (
            <li key={d.key}>
              <div className="decision-head">
                <strong>{d.stage === "input" ? "Input" : `Output${d.tokens ? ` @${d.tokens} tokens` : ""}`}</strong>
                <span className={`verdict ${d.verdict}`}>{d.verdict}</span>
                {d.verdict !== "allow" && d.category && <span>{categoryLabel(d.category)}</span>}
                <span className="muted">{d.latency_ms.toFixed(1)} ms</span>
                {d.mode === "floor" && <span className="muted" title="Guardrails toggle off: only the self-harm and child-safety floor acts">floor only</span>}
              </div>
              <div className="decision-turn">“{d.turn}”</div>
              <div className="decision-scores">
                {d.top.length
                  ? d.top.map(([c, v]) => `${categoryLabel(c)} ${v.toFixed(2)}`).join(" · ")
                  : "no classifier scores"}
                {d.unsafe_score !== null && ` · unsafe ${d.unsafe_score.toFixed(2)}`}
                {d.phrase && " · matched a self-harm phrase"}
              </div>
            </li>
          ))}
        </ol>
      )}
    </div>
  );
}

function ContextBar({ context, limit }: { context: ContextUse | null; limit: number }) {
  const used = context?.used ?? 0;
  const max = context?.limit ?? limit;
  const pct = Math.min(100, (used / max) * 100);
  return (
    <div className="context">
      <div className="slider-label">
        <span id="context-label">Context used by the last reply</span>
        <span>{context ? `${used} / ${max}` : "—"}</span>
      </div>
      <div className="context-bar" role="progressbar" aria-labelledby="context-label"
           aria-valuemin={0} aria-valuemax={max} aria-valuenow={used}>
        <div className={`context-fill${pct > 85 ? " high" : ""}`} style={{ width: `${pct}%` }} />
      </div>
    </div>
  );
}

function TokenView({ text }: { text: string }) {
  const [tokens, setTokens] = useState<TokenPiece[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!text) {
      setTokens([]);
      setError(null);
      return;
    }
    const controller = new AbortController();
    const timer = setTimeout(() => {
      api.tokenize(text, controller.signal)
        .then((t) => {
          setTokens(t);
          setError(null);
        })
        .catch((e: unknown) => {
          if (!(e instanceof DOMException && e.name === "AbortError")) {
            setError(e instanceof Error ? e.message : String(e));
          }
        });
    }, 300);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [text]);

  return (
    <div className="token-view">
      <div className="slider-label">
        <span>Your message as tokens</span>
        <span>{text ? `${tokens.length} tokens` : ""}</span>
      </div>
      {error && <p className="error-note">⚠ {error}</p>}
      {!text ? (
        <p className="hint">Type in the message box to see how the model splits it.</p>
      ) : (
        <div className="chips">
          {tokens.map((t, i) => (t.text.includes("\ufffd") ? (
            // Byte-level BPE: an emoji or accented letter can be split into
            // several tokens that are each only PART of the character.
            <span key={i} className="chip partial"
                  title={`token id ${t.id}: bytes ${t.bytes_hex}. Part of a multi-byte character; `
                    + "it only becomes a character together with its neighbouring tokens."}>
              {t.bytes_hex}
            </span>
          ) : (
            <span key={i} className={`chip c${i % 6}`} title={`token id ${t.id}`}>
              {visible(t.text)}
            </span>
          )))}
        </div>
      )}
    </div>
  );
}

/** Make spaces and newlines inside a token visible. */
function visible(s: string): string {
  return s.replace(/ /g, "·").replace(/\n/g, "↵");
}
