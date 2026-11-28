// State for the open conversation: its messages, and sending/streaming/stopping.

import { useCallback, useEffect, useRef, useState } from "react";

import { api, ApiError, NetworkError } from "./api";
import { type DecisionEntry, decisionsFrom, liveDecision } from "./guard";
import type { Prefs } from "./prefs";
import { streamMessage } from "./sse";
import type { Blocked, ConversationWithMessages, Message } from "./types";

export interface ChatMessage {
  key: string;
  role: "user" | "assistant";
  content: string;
  streaming?: boolean;
  startedAt?: number;              // ms, while waiting for the first token
  tokens?: number;
  tokensPerSec?: number;
  interrupted?: boolean;
  blocked?: Blocked | null;
  error?: string | null;
  /** The self-harm support card instead of a model reply. */
  support?: boolean;
}

export interface LoadError {
  message: string;
  notFound: boolean;     // the conversation doesn't exist (deleted, bad link)
  network: boolean;      // the server couldn't be reached
}

export interface ContextUse {
  used: number;
  limit: number;
}

/** Server messages -> what the UI shows. A reply blocked at the INPUT stage is
 * shown as a badge on the user's message instead of as an empty reply. */
export function toChatMessages(messages: Message[]): ChatMessage[] {
  const out: ChatMessage[] = [];
  for (const m of messages) {
    const meta = m.meta ?? {};
    if (m.role === "assistant" && meta.blocked?.stage === "input") continue;
    out.push({
      key: `m${m.id}`,
      role: m.role,
      content: m.content,
      tokens: meta.tokens,
      tokensPerSec: meta.tokens_per_sec,
      interrupted: meta.interrupted ?? false,
      blocked: meta.blocked ?? null,
      error: meta.error ?? null,
      support: m.role === "assistant" && (meta.support ?? false),
    });
  }
  return out;
}

/** Context used by the last reply, from its saved meta (prompt + reply tokens). */
function contextFromMessages(messages: Message[], limit: number): ContextUse | null {
  for (let i = messages.length - 1; i >= 0; i--) {
    const meta = messages[i]?.meta;
    const prompt = meta?.prompt;
    if (messages[i]?.role === "assistant" && prompt && "total_tokens" in prompt) {
      return { used: prompt.total_tokens + (meta?.tokens ?? 0), limit };
    }
  }
  return null;
}

let localId = 0;
const newKey = (prefix: string) => `${prefix}${++localId}`;

export function useChat(
  conversationId: string | null,
  contextLimit: number,
  onActivity: () => void,
) {
  const [conversation, setConversation] = useState<ConversationWithMessages | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [loading, setLoading] = useState(false);
  const [loadError, setLoadError] = useState<LoadError | null>(null);
  const [streaming, setStreaming] = useState(false);
  const [context, setContext] = useState<ContextUse | null>(null);
  const [decisions, setDecisions] = useState<DecisionEntry[]>([]);
  const abortRef = useRef<AbortController | null>(null);
  const onActivityRef = useRef(onActivity);
  onActivityRef.current = onActivity;

  const load = useCallback(async () => {
    if (!conversationId) {
      setConversation(null);
      setMessages([]);
      setContext(null);
      setDecisions([]);
      return;
    }
    setLoading(true);
    setLoadError(null);
    try {
      const c = await api.getConversation(conversationId);
      setConversation(c);
      setMessages(toChatMessages(c.messages));
      setContext(contextFromMessages(c.messages, contextLimit));
      setDecisions(decisionsFrom(c.messages));
    } catch (e) {
      setLoadError({
        message: e instanceof Error ? e.message : String(e),
        notFound: e instanceof ApiError && e.status === 404,
        network: e instanceof NetworkError,
      });
    } finally {
      setLoading(false);
    }
  }, [conversationId, contextLimit]);

  // Switching conversations stops any reply that is still streaming.
  useEffect(() => {
    abortRef.current?.abort();
    void load();
  }, [load]);

  useEffect(() => () => abortRef.current?.abort(), []);

  const update = (key: string, change: (m: ChatMessage) => Partial<ChatMessage>) =>
    setMessages((ms) => ms.map((m) => (m.key === key ? { ...m, ...change(m) } : m)));

  const send = useCallback(
    async (content: string, prefs: Prefs) => {
      if (!conversationId || streaming || !content.trim()) return;
      const userKey = newKey("u");
      const replyKey = newKey("a");
      setMessages((ms) => [
        ...ms,
        { key: userKey, role: "user", content },
        { key: replyKey, role: "assistant", content: "", streaming: true, startedAt: Date.now() },
      ]);
      setStreaming(true);
      const controller = new AbortController();
      abortRef.current = controller;
      try {
        await streamMessage(
          conversationId,
          {
            content,
            guardrails: prefs.guardrails,
            temperature: prefs.temperature,
            max_new_tokens: prefs.maxNewTokens,
            repetition_penalty: prefs.repetitionPenalty,
          },
          {
            onToken: (text) => update(replyKey, (m) => ({ content: m.content + text })),
            onBlocked: (b) => {
              const blocked = { stage: b.stage, category: b.category };
              if (b.stage === "input") {
                update(userKey, () => ({ blocked }));
                setMessages((ms) => ms.filter((m) => m.key !== replyKey));
              } else {
                update(replyKey, () => ({ blocked, content: "" }));
              }
            },
            onGuard: (d) => setDecisions((ds) => [...ds, liveDecision(d, content, newKey("d"))]),
            onSupport: () => update(replyKey, () => ({ support: true, content: "" })),
            onDone: (d) => {
              update(replyKey, () => ({
                streaming: false, tokens: d.tokens, tokensPerSec: d.tokens_per_sec,
              }));
              if (d.context_tokens > 0) setContext({ used: d.context_tokens, limit: d.context_limit });
            },
            onError: (message) => update(replyKey, () => ({ error: message })),
          },
          controller.signal,
        );
      } catch (e) {
        if (e instanceof DOMException && e.name === "AbortError") {
          update(replyKey, () => ({ interrupted: true }));
        } else {
          update(replyKey, () => ({ error: e instanceof Error ? e.message : String(e) }));
        }
      } finally {
        update(replyKey, () => ({ streaming: false }));
        if (abortRef.current === controller) abortRef.current = null;
        setStreaming(false);
        onActivityRef.current();   // the title and "updated" order may have changed
      }
    },
    [conversationId, streaming],
  );

  const stop = useCallback(() => abortRef.current?.abort(), []);

  return { conversation, setConversation, messages, loading, loadError, reload: load,
           streaming, send, stop, context, decisions };
}
