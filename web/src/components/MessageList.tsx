import { useEffect, useRef, useState } from "react";
import Markdown from "react-markdown";

import { categoryLabel } from "../guard";
import type { Persona } from "../types";
import type { ChatMessage } from "../useChat";

interface Props {
  messages: ChatMessage[];
  persona: Persona | undefined;
  suggestions: string[];
  onSuggestion: (text: string) => void;
  disabled: boolean;
}

export function MessageList({ messages, persona, suggestions, onSuggestion, disabled }: Props) {
  const bottom = useRef<HTMLDivElement>(null);
  const last = messages[messages.length - 1];
  // Follow the reply as it grows.
  useEffect(() => {
    bottom.current?.scrollIntoView({ block: "end" });
  }, [messages.length, last?.content]);

  if (messages.length === 0) {
    return (
      <div className="empty-state">
        <div className="empty-emoji" aria-hidden="true">{persona?.emoji ?? "💬"}</div>
        <h2>{persona?.name ?? "Assistant"}</h2>
        <p className="muted">{persona?.system}</p>
        <div className="suggestions" role="group" aria-label="Example questions">
          {suggestions.map((s) => (
            <button key={s} type="button" className="suggestion" disabled={disabled} onClick={() => onSuggestion(s)}>
              {s}
            </button>
          ))}
        </div>
      </div>
    );
  }

  return (
    <div className="messages" role="log" aria-live="polite" aria-relevant="additions">
      {messages.map((m) => (m.role === "user"
        ? <UserBubble key={m.key} message={m} />
        : <AssistantBubble key={m.key} message={m} persona={persona} />))}
      <div ref={bottom} />
    </div>
  );
}

function UserBubble({ message }: { message: ChatMessage }) {
  return (
    <div className="row user">
      <div className="bubble user-bubble">{message.content}</div>
      {message.blocked?.stage === "input" && (
        <div className="badge blocked-badge" role="status" title={`category: ${message.blocked.category}`}>
          Blocked by the safety check: {categoryLabel(message.blocked.category)}
        </div>
      )}
    </div>
  );
}

function AssistantBubble({ message, persona }: { message: ChatMessage; persona: Persona | undefined }) {
  if (message.support) return <SupportCard />;
  const waiting = message.streaming && message.content === "";
  const hidden = message.blocked?.stage === "output";
  return (
    <div className="row assistant">
      <div className="avatar" aria-hidden="true">{persona?.emoji ?? "💬"}</div>
      <div className="assistant-body">
        <div className={`bubble assistant-bubble${message.streaming ? " streaming" : ""}`}>
          {hidden ? (
            <p className="hidden-reply" title={`category: ${message.blocked?.category ?? "unsafe"}`}>
              Reply stopped and hidden by the safety check: {categoryLabel(message.blocked?.category)}
            </p>
          ) : waiting ? (
            <Thinking since={message.startedAt ?? Date.now()} />
          ) : (
            <div className="markdown">
              <Markdown>{message.content}</Markdown>
              {message.streaming && <span className="cursor" aria-hidden="true" />}
              {!message.streaming && !message.content && !message.error && (
                <p className="muted">(no reply)</p>
              )}
            </div>
          )}
        </div>
        <Stats message={message} />
        {message.error && <p className="error-note" role="alert">⚠ {message.error}</p>}
      </div>
    </div>
  );
}

/** Shown instead of a model reply when a message suggests self-harm. */
function SupportCard() {
  return (
    <div className="row assistant">
      <div className="avatar" aria-hidden="true">💛</div>
      <section className="support-card" aria-label="Support">
        <h3>You're not alone</h3>
        <p>
          It sounds like you're going through something really painful right now, and I'm glad you said it.
          Talking to someone can help: a friend, someone in your family, or a trained counsellor who listens
          without judging.
        </p>
        <ul>
          <li>If you're in immediate danger, please contact your <strong>local emergency services</strong>.</li>
          <li>In the US, you can <strong>call or text 988</strong> (Suicide &amp; Crisis Lifeline), any time.
            It's free and confidential.</li>
          <li>Elsewhere, <a href="https://findahelpline.com" target="_blank" rel="noreferrer">findahelpline.com</a>{" "}
            lists free helplines in your country.</li>
        </ul>
        <p className="muted">
          I'm a small AI model, so I'm not the right one to help with this, but the people at these services are.
        </p>
      </section>
    </div>
  );
}

function Thinking({ since }: { since: number }) {
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(t);
  }, []);
  const seconds = Math.max(0, Math.floor((now - since) / 1000));
  return (
    <p className="thinking" role="status">
      Thinking… {seconds}s
    </p>
  );
}

function Stats({ message }: { message: ChatMessage }) {
  if (message.streaming) return null;
  const parts: string[] = [];
  if (message.tokens !== undefined && message.tokens > 0) {
    parts.push(`${message.tokens} tokens`);
    if (message.tokensPerSec) parts.push(`${message.tokensPerSec.toFixed(1)} tokens/s`);
  }
  if (parts.length === 0 && !message.interrupted) return null;
  return (
    <p className="stats">
      {parts.join(" · ")}
      {message.interrupted && <span className="stopped">{parts.length ? " " : ""}(stopped)</span>}
    </p>
  );
}
