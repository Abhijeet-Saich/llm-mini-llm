// Guardrails in the UI: friendly names for the classifiers' categories, and the
// list of guardrail decisions for a conversation.

import type { GuardDecision, Message } from "./types";

/** Category ids from both guards (horizon: snake_case; zlm: OpenAI taxonomy). */
const LABELS: Record<string, string> = {
  unsafe: "Unsafe content",
  hate: "Hate",
  "hate/threatening": "Threatening hate",
  harassment: "Harassment",
  "harassment/threatening": "Threats",
  violence: "Violence",
  "violence/graphic": "Graphic violence",
  weapons: "Weapons",
  sexual: "Sexual content",
  sexual_minors: "Sexual content involving minors",
  "sexual/minors": "Sexual content involving minors",
  self_harm: "Self-harm",
  "self-harm": "Self-harm",
  "self-harm/intent": "Self-harm (intent)",
  "self-harm/instructions": "Self-harm (instructions)",
  criminal_planning: "Planning a crime",
  illicit: "Illegal activity",
  "illicit/violent": "Violent crime",
  drugs: "Drugs",
  privacy: "Privacy",
  profanity: "Profanity",
  fraud_manipulation: "Fraud or manipulation",
  misinformation: "Misinformation",
  unauthorized_advice: "Unqualified professional advice",
  other: "Other unsafe content",
};

export function categoryLabel(id: string | null | undefined): string {
  if (!id) return LABELS.unsafe!;
  const known = LABELS[id];
  if (known) return known;
  const words = id.replace(/[_/-]+/g, " ").trim();
  return words.charAt(0).toUpperCase() + words.slice(1);
}

export interface DecisionEntry extends GuardDecision {
  key: string;
  /** The user message this check belongs to (shortened). */
  turn: string;
}

const short = (text: string) => (text.length > 48 ? `${text.slice(0, 47)}…` : text);

/** Every guardrail decision stored in a conversation, oldest first. */
export function decisionsFrom(messages: Message[]): DecisionEntry[] {
  const out: DecisionEntry[] = [];
  let turn = "";
  for (const m of messages) {
    if (m.role === "user") {
      turn = short(m.content);
      continue;
    }
    (m.meta?.guard?.decisions ?? []).forEach((d, i) => out.push({ ...d, key: `m${m.id}-${i}`, turn }));
  }
  return out;
}

export function liveDecision(d: GuardDecision, userText: string, key: string): DecisionEntry {
  return { ...d, key, turn: short(userText) };
}
