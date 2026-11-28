// Shapes of what server/app.py sends and receives.

export type ModelStatus = "downloading" | "loading" | "ready" | "error";

export type GuardStatus = "waiting" | "downloading" | "loading" | "ready" | "error";

/** The safety classifier (GUARD=horizon|zlm|none) and its loading status. */
export interface GuardHealth {
  name: string;
  label: string;
  status: GuardStatus;
  detail: string | null;
}

export interface Health {
  ok: boolean;
  model: ModelStatus;
  detail: string | null;
  downloaded_bytes?: number;
  total_bytes?: number | null;
  guard?: GuardHealth;
}

export interface ModelInfo {
  parameters: number;
  context_length: number;
  config: { n_layer: number; n_head: number; n_embd: number; vocab_size: number };
  device: string;
  dtype: string;
  quantize: string;
  guard: string;
  /** Display name of the safety classifier, e.g. "Horizon safety guard (small)". */
  guard_label: string;
  guard_status: GuardStatus;
  guard_check_every: number;
  model_source: string;
  max_new_tokens: number;
  max_history_messages: number;
  load_seconds: number | null;
  threads: number | null;
  /** int8 kernel library: "x86" / "fbgemm" (Intel, AMD) or "qnnpack" (ARM). */
  quant_engine: string | null;
}

export interface Persona {
  id: string;
  name: string;
  emoji: string;
  system: string;
}

export interface TokenPiece {
  id: number;
  text: string;
  /** The raw bytes behind the token, e.g. "f0 9f". */
  bytes_hex: string;
}

export interface Conversation {
  id: string;
  title: string | null;
  persona_id: string;
  system_prompt: string | null;
  created_at: string;
  updated_at: string;
}

export interface Blocked {
  stage: "input" | "output";
  category: string;
}

export interface PromptStats {
  prefix_tokens: number;
  history_tokens: number;
  total_tokens: number;
  history_messages: number;
  dropped_messages: number;
  fits: boolean;
}

/** One guardrail check: the input check, or an output check (every N tokens + at the end). */
export interface GuardDecision {
  stage: "input" | "output";
  verdict: "allow" | "block" | "support";
  /** "full" = Guardrails toggle on; "floor" = toggle off (only self-harm and child safety act). */
  mode: "full" | "floor";
  category: string | null;
  /** The guard's 3 highest category scores. */
  top: [string, number][];
  unsafe_score: number | null;
  /** Matched the self-harm phrase list. */
  phrase: boolean;
  latency_ms: number;
  /** Output checks: how many tokens the reply had when checked. */
  tokens: number | null;
}

/** meta on an assistant message, or {blocked} / {support} on the user message. */
export interface MessageMeta {
  tokens?: number;
  tokens_per_sec?: number;
  prompt?: PromptStats | Record<string, never>;
  blocked?: Blocked | null;
  interrupted?: boolean;
  error?: string | null;
  /** The reply is the self-harm support card (no model reply was generated). */
  support?: boolean;
  guard?: { name: string; decisions: GuardDecision[] };
}

export interface Message {
  id: number;
  conversation_id: string;
  role: "user" | "assistant";
  content: string;
  meta: MessageMeta | null;
  created_at: string;
}

export interface ConversationWithMessages extends Conversation {
  messages: Message[];
}

export interface NewConversation {
  persona_id: string;
  system_prompt?: string | null;
  title?: string | null;
}

export interface ConversationPatch {
  title?: string;
  persona_id?: string;
  system_prompt?: string | null;
}

export interface MessageBody {
  content: string;
  guardrails?: boolean;
  temperature?: number;
  top_k?: number;
  max_new_tokens?: number;
  repetition_penalty?: number;
}

// Server-Sent Events from POST /api/conversations/{id}/messages
export interface TokenEvent {
  type: "token";
  text: string;
}
export interface BlockedEvent {
  type: "blocked";
  stage: "input" | "output";
  category: string;
}
export interface DoneEvent {
  type: "done";
  tokens: number;
  tokens_per_sec: number;
  context_tokens: number;
  context_limit: number;
}
export interface ErrorEvent {
  type: "error";
  message: string;
}
export interface GuardEvent {
  type: "guard";
  decision: GuardDecision;
}
/** Self-harm: no model reply; show the support card. */
export interface SupportEvent {
  type: "support";
}
export type StreamEvent = TokenEvent | BlockedEvent | DoneEvent | ErrorEvent | GuardEvent | SupportEvent;
