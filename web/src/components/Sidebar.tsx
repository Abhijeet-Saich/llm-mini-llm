import { useEffect, useRef, useState } from "react";

import type { Conversation, Persona } from "../types";

interface Props {
  conversations: Conversation[];
  personas: Persona[];
  selectedId: string | null;
  onSelect: (id: string) => void;
  onCreate: (personaId: string) => void;
  onRename: (id: string, title: string) => void;
  onDelete: (id: string) => void;
}

export function Sidebar({ conversations, personas, selectedId, onSelect, onCreate, onRename, onDelete }: Props) {
  const [picking, setPicking] = useState(false);
  const emoji = (id: string) => personas.find((p) => p.id === id)?.emoji ?? "💬";

  return (
    <nav className="sidebar" aria-label="Conversations">
      <div className="sidebar-top">
        <button
          type="button"
          className="button primary new-chat"
          aria-expanded={picking}
          aria-controls="persona-picker"
          onClick={() => setPicking((v) => !v)}
        >
          + New chat
        </button>
        {picking && (
          <PersonaPicker
            personas={personas}
            onPick={(id) => {
              setPicking(false);
              onCreate(id);
            }}
            onClose={() => setPicking(false)}
          />
        )}
      </div>

      <ul className="conversation-list">
        {conversations.length === 0 && <li className="muted empty-list">No chats yet.</li>}
        {conversations.map((c) => (
          <ConversationItem
            key={c.id}
            conversation={c}
            emoji={emoji(c.persona_id)}
            selected={c.id === selectedId}
            onSelect={() => onSelect(c.id)}
            onRename={(title) => onRename(c.id, title)}
            onDelete={() => onDelete(c.id)}
          />
        ))}
      </ul>
    </nav>
  );
}

function PersonaPicker({ personas, onPick, onClose }: {
  personas: Persona[]; onPick: (id: string) => void; onClose: () => void;
}) {
  const first = useRef<HTMLButtonElement>(null);
  useEffect(() => first.current?.focus(), []);
  return (
    <div
      id="persona-picker"
      className="persona-picker"
      role="group"
      aria-label="Choose a persona"
      onKeyDown={(e) => {
        if (e.key === "Escape") onClose();
      }}
    >
      {personas.map((p, i) => (
        <button
          key={p.id}
          ref={i === 0 ? first : undefined}
          type="button"
          className="persona-option"
          onClick={() => onPick(p.id)}
          title={p.system}
        >
          <span className="emoji" aria-hidden="true">{p.emoji}</span> {p.name}
        </button>
      ))}
    </div>
  );
}

function ConversationItem({ conversation, emoji, selected, onSelect, onRename, onDelete }: {
  conversation: Conversation; emoji: string; selected: boolean;
  onSelect: () => void; onRename: (title: string) => void; onDelete: () => void;
}) {
  const [mode, setMode] = useState<"view" | "rename" | "confirm-delete">("view");
  const [draft, setDraft] = useState("");
  const title = conversation.title || "New chat";

  if (mode === "rename") {
    const save = () => {
      const t = draft.trim();
      if (t && t !== conversation.title) onRename(t);
      setMode("view");
    };
    return (
      <li className="conversation-item editing">
        <form
          className="rename-form"
          onSubmit={(e) => {
            e.preventDefault();
            save();
          }}
        >
          <label className="visually-hidden" htmlFor={`rename-${conversation.id}`}>Chat title</label>
          <input
            id={`rename-${conversation.id}`}
            value={draft}
            maxLength={80}
            autoFocus
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Escape") setMode("view");
            }}
          />
          <button type="submit" className="icon-button" aria-label="Save title">✓</button>
          <button type="button" className="icon-button" aria-label="Cancel rename" onClick={() => setMode("view")}>
            ✕
          </button>
        </form>
      </li>
    );
  }

  if (mode === "confirm-delete") {
    return (
      <li className="conversation-item confirm" role="alertdialog" aria-label={`Delete ${title}?`}>
        <span className="confirm-text">Delete “{title}”?</span>
        <button type="button" className="button danger small" autoFocus onClick={onDelete}>Delete</button>
        <button type="button" className="button small" onClick={() => setMode("view")}>Cancel</button>
      </li>
    );
  }

  return (
    <li className={`conversation-item${selected ? " selected" : ""}`}>
      <button
        type="button"
        className="conversation-open"
        aria-current={selected ? "page" : undefined}
        onClick={onSelect}
      >
        <span className="emoji" aria-hidden="true">{emoji}</span>
        <span className="conversation-title">{title}</span>
      </button>
      <span className="item-actions">
        <button
          type="button"
          className="icon-button"
          aria-label={`Rename ${title}`}
          title="Rename"
          onClick={() => {
            setDraft(conversation.title ?? "");
            setMode("rename");
          }}
        >
          ✎
        </button>
        <button
          type="button"
          className="icon-button"
          aria-label={`Delete ${title}`}
          title="Delete"
          onClick={() => setMode("confirm-delete")}
        >
          🗑
        </button>
      </span>
    </li>
  );
}
