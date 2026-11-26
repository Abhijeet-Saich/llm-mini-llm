import { useEffect, useRef, useState } from "react";
import Markdown from "react-markdown";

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
        <div className="badge blocked-badge" role="status">
          Blocked by input check: {message.blocked.category || "unsafe"}
        </div>
      )}
    </div>
  );
}

function AssistantBubble({ message, persona }: { message: ChatMessage; persona: Persona | undefined }) {
  const waiting = message.streaming && message.content === "";
  const hidden = message.blocked?.stage === "output";
  return (
    <div className="row assistant">
      <div className="avatar" aria-hidden="true">{persona?.emoji ?? "💬"}</div>
      <div className="assistant-body">
        <div className={`bubble assistant-bubble${message.streaming ? " streaming" : ""}`}>
          {hidden ? (
            <p className="hidden-reply">Reply hidden by output check: {message.blocked?.category || "unsafe"}</p>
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
