import { afterEach, describe, expect, it, vi } from "vitest";

import { api, ApiError, NetworkError } from "./api";
import { streamMessage } from "./sse";
import type { StreamEvent } from "./types";

afterEach(() => vi.unstubAllGlobals());

function fakeFetch(response: Response | Error) {
  const fn = vi.fn(async () => {
    if (response instanceof Error) throw response;
    return response;
  });
  vi.stubGlobal("fetch", fn);
  return fn;
}

/** A Response whose body arrives in the given chunks. */
function streamed(chunks: string[], status = 200): Response {
  const enc = new TextEncoder();
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const c of chunks) controller.enqueue(enc.encode(c));
      controller.close();
    },
  });
  return new Response(body, { status, headers: { "Content-Type": "text/event-stream" } });
}

describe("api errors", () => {
  it("unreachable server -> NetworkError", async () => {
    fakeFetch(new TypeError("Failed to fetch"));
    await expect(api.personas()).rejects.toBeInstanceOf(NetworkError);
  });

  it.each([502, 503, 504])("proxy says %i (API behind it is down) -> NetworkError", async (status) => {
    fakeFetch(new Response("proxy error", { status }));
    await expect(api.health()).rejects.toBeInstanceOf(NetworkError);
  });

  it("the API's own 503 (model not ready) is an ApiError, not 'unreachable'", async () => {
    fakeFetch(new Response(JSON.stringify({ detail: "The model is still loading." }), {
      status: 503, headers: { "X-Model-Status": "loading" },
    }));
    const err = await api.tokenize("hi").catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect((err as ApiError).modelStatus).toBe("loading");
    expect((err as ApiError).message).toBe("The model is still loading.");
  });

  it("a FastAPI error -> ApiError with its detail and status", async () => {
    fakeFetch(new Response(JSON.stringify({ detail: "conversation not found" }), { status: 404 }));
    const err = await api.getConversation("x").catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect((err as ApiError).status).toBe(404);
    expect((err as ApiError).message).toBe("conversation not found");
  });

  it("sends JSON bodies to the right URL", async () => {
    const fn = fakeFetch(new Response(JSON.stringify({ id: "c1" }), { status: 201 }));
    await api.createConversation({ persona_id: "magician" });
    expect(fn).toHaveBeenCalledWith("/api/conversations", expect.objectContaining({
      method: "POST", body: JSON.stringify({ persona_id: "magician" }),
    }));
  });
});

describe("streamMessage", () => {
  it("reads events split and merged across chunks, in order", async () => {
    fakeFetch(streamed([
      'data: {"type": "token", "text": "Be',
      'hold"}\n\ndata: {"type": "token", "text": "!"}\n',
      '\ndata: {"type": "done", "tokens": 2, "tokens_per_sec": 4.0, "context_tokens": 150, "context_limit": 1024}\n\n',
    ]));
    const seen: StreamEvent[] = [];
    await streamMessage("c1", { content: "hi" }, {
      onToken: (text) => seen.push({ type: "token", text }),
      onDone: (d) => seen.push(d),
    });
    expect(seen.map((e) => (e.type === "token" ? e.text : e.type))).toEqual(["Behold", "!", "done"]);
  });

  it("passes blocked and error events to their handlers", async () => {
    fakeFetch(streamed([
      'data: {"type": "blocked", "stage": "input", "category": "violence"}\n\n',
      'data: {"type": "error", "message": "too long"}\n\n',
    ]));
    const blocked: string[] = [];
    const errors: string[] = [];
    await streamMessage("c1", { content: "hi" }, {
      onBlocked: (b) => blocked.push(`${b.stage}:${b.category}`),
      onError: (m) => errors.push(m),
    });
    expect(blocked).toEqual(["input:violence"]);
    expect(errors).toEqual(["too long"]);
  });

  it("proxy 502 -> NetworkError; 404 -> ApiError", async () => {
    fakeFetch(new Response("", { status: 502 }));
    await expect(streamMessage("c1", { content: "hi" }, {})).rejects.toBeInstanceOf(NetworkError);
    fakeFetch(new Response(JSON.stringify({ detail: "conversation not found" }), { status: 404 }));
    await expect(streamMessage("c1", { content: "hi" }, {})).rejects.toBeInstanceOf(ApiError);
  });
});
