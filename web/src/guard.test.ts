import { afterEach, describe, expect, it, vi } from "vitest";

import { categoryLabel, decisionsFrom } from "./guard";
import { streamMessage } from "./sse";
import type { GuardDecision, Message } from "./types";
import { toChatMessages } from "./useChat";

afterEach(() => vi.unstubAllGlobals());

const decision = (over: Partial<GuardDecision> = {}): GuardDecision => ({
  stage: "input", verdict: "allow", mode: "full", category: null,
  top: [["violence", 0.12]], unsafe_score: 0.03, phrase: false, latency_ms: 11.2, tokens: null, ...over,
});

const msg = (id: number, role: "user" | "assistant", content: string, meta: Message["meta"] = null): Message =>
  ({ id, conversation_id: "c", role, content, meta, created_at: "" });

describe("category labels", () => {
  it("names both guards' categories in plain words", () => {
    expect(categoryLabel("criminal_planning")).toBe("Planning a crime");
    expect(categoryLabel("sexual/minors")).toBe("Sexual content involving minors");
    expect(categoryLabel("self-harm/intent")).toBe("Self-harm (intent)");
    expect(categoryLabel("")).toBe("Unsafe content");
    expect(categoryLabel("brand_new_thing")).toBe("Brand new thing");
  });
});

describe("guardrail decisions", () => {
  it("collects every stored decision with the user message it belongs to", () => {
    const messages = [
      msg(1, "user", "Tell me about the moon"),
      msg(2, "assistant", "The moon…", {
        guard: { name: "horizon", decisions: [decision(), decision({ stage: "output", tokens: 40 })] },
      }),
      msg(3, "user", "Something blocked"),
      msg(4, "assistant", "", { blocked: { stage: "input", category: "violence" },
        guard: { name: "horizon", decisions: [decision({ verdict: "block", category: "violence" })] } }),
    ];
    const ds = decisionsFrom(messages);
    expect(ds.map((d) => [d.turn, d.stage, d.verdict])).toEqual([
      ["Tell me about the moon", "input", "allow"],
      ["Tell me about the moon", "output", "allow"],
      ["Something blocked", "input", "block"],
    ]);
    expect(new Set(ds.map((d) => d.key)).size).toBe(3);
  });

  it("marks a stored support reply so it shows as the support card", () => {
    const chat = toChatMessages([
      msg(1, "user", "nobody would care if I disappeared", { support: true }),
      msg(2, "assistant", "It sounds like…", { support: true }),
    ]);
    expect(chat.map((m) => [m.role, m.support])).toEqual([["user", false], ["assistant", true]]);
  });

  it("streams guard and support events to their handlers", async () => {
    const body = [
      { type: "guard", decision: decision({ verdict: "support", phrase: true }) },
      { type: "support" },
      { type: "done", tokens: 0, tokens_per_sec: 0, context_tokens: 0, context_limit: 1024 },
    ].map((e) => `data: ${JSON.stringify(e)}\n\n`).join("");
    vi.stubGlobal("fetch", vi.fn(async () => new Response(body, { status: 200 })));
    const seen: string[] = [];
    await streamMessage("c", { content: "x" }, {
      onGuard: (d) => seen.push(`guard:${d.verdict}`),
      onSupport: () => seen.push("support"),
      onDone: () => seen.push("done"),
    });
    expect(seen).toEqual(["guard:support", "support", "done"]);
  });
});
