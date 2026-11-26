// UI preferences, remembered in this browser (localStorage). Conversations
// themselves live only on the server.

import { useEffect, useState } from "react";

export interface Prefs {
  temperature: number;
  maxNewTokens: number;
  repetitionPenalty: number;
  guardrails: boolean;
  drawerOpen: boolean;
}

export const DEFAULT_PREFS: Prefs = {
  temperature: 0.7,
  maxNewTokens: 150,
  repetitionPenalty: 1.15,
  guardrails: true,
  drawerOpen: false,
};

export const LIMITS = {
  temperature: { min: 0, max: 1.5, step: 0.05 },
  maxNewTokens: { min: 50, max: 300, step: 10 },
  repetitionPenalty: { min: 1, max: 1.5, step: 0.01 },
} as const;

const KEY = "mini-llm:prefs";

const clamp = (v: unknown, min: number, max: number, fallback: number): number =>
  typeof v === "number" && Number.isFinite(v) ? Math.min(max, Math.max(min, v)) : fallback;

/** Read saved prefs, ignoring anything missing, invalid or out of range. */
export function loadPrefs(): Prefs {
  let saved: Partial<Record<keyof Prefs, unknown>> = {};
  try {
    const raw = localStorage.getItem(KEY);
    if (raw) saved = JSON.parse(raw) as typeof saved;
  } catch {
    // private mode, blocked storage, or bad JSON: use defaults
  }
  const d = DEFAULT_PREFS;
  return {
    temperature: clamp(saved.temperature, LIMITS.temperature.min, LIMITS.temperature.max, d.temperature),
    maxNewTokens: clamp(saved.maxNewTokens, LIMITS.maxNewTokens.min, LIMITS.maxNewTokens.max, d.maxNewTokens),
    repetitionPenalty: clamp(
      saved.repetitionPenalty, LIMITS.repetitionPenalty.min, LIMITS.repetitionPenalty.max, d.repetitionPenalty),
    guardrails: typeof saved.guardrails === "boolean" ? saved.guardrails : d.guardrails,
    drawerOpen: typeof saved.drawerOpen === "boolean" ? saved.drawerOpen : d.drawerOpen,
  };
}

export function usePrefs(): [Prefs, (change: Partial<Prefs>) => void] {
  const [prefs, setPrefs] = useState<Prefs>(loadPrefs);
  useEffect(() => {
    try {
      localStorage.setItem(KEY, JSON.stringify(prefs));
    } catch {
      // can't save: the prefs still work for this visit
    }
  }, [prefs]);
  return [prefs, (change) => setPrefs((p) => ({ ...p, ...change }))];
}
