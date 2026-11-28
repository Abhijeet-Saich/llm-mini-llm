// Streaming a reply: POST the message, then read Server-Sent Events from the
// response body as they arrive. (EventSource can't POST, so this uses fetch.)

import { NetworkError, apiError, isUnreachable, url } from "./api";
import type { BlockedEvent, DoneEvent, GuardDecision, MessageBody, StreamEvent } from "./types";

/**
 * Incremental parser for `data: <json>` events separated by blank lines.
 * Network chunks don't line up with events: one chunk can hold several events,
 * or end halfway through one (even halfway through a UTF-8 character), so
 * bytes are buffered until a full event has arrived.
 */
export class SSEParser {
  private buffer = "";
  private pendingCR = false;       // chunk ended in "\r": it may be the first half of "\r\n"
  private readonly decoder = new TextDecoder();

  constructor(private readonly onEvent: (event: StreamEvent) => void) {}

  /** Feed one chunk of bytes (or text). */
  push(chunk: Uint8Array | string): void {
    let text = typeof chunk === "string" ? chunk : this.decoder.decode(chunk, { stream: true });
    if (this.pendingCR) text = "\r" + text;
    this.pendingCR = text.endsWith("\r");
    if (this.pendingCR) text = text.slice(0, -1);
    this.buffer += text.replace(/\r\n?/g, "\n");
    let end: number;
    while ((end = this.buffer.indexOf("\n\n")) !== -1) {
      const block = this.buffer.slice(0, end);
      this.buffer = this.buffer.slice(end + 2);
      this.dispatch(block);
    }
  }

  /** The stream ended: handle a last event that had no blank line after it. */
  flush(): void {
    this.buffer += this.decoder.decode() + (this.pendingCR ? "\n" : "");
    this.pendingCR = false;
    const rest = this.buffer.trim();
    this.buffer = "";
    if (rest) this.dispatch(rest);
  }

  private dispatch(block: string): void {
    // An event may have several data: lines (joined with \n); other fields
    // (event:, id:, comments starting with ":") are ignored.
    const data = block
      .split("\n")
      .filter((line) => line.startsWith("data:"))
      .map((line) => line.slice(5).replace(/^ /, ""))
      .join("\n");
    if (!data) return;
    let parsed: unknown;
    try {
      parsed = JSON.parse(data);
    } catch {
      this.onEvent({ type: "error", message: `bad event from server: ${data.slice(0, 80)}` });
      return;
    }
    if (parsed && typeof parsed === "object" && "type" in parsed) {
      this.onEvent(parsed as StreamEvent);
    }
  }
}

export interface StreamHandlers {
  onToken?: (text: string) => void;
  onBlocked?: (event: BlockedEvent) => void;
  onDone?: (event: DoneEvent) => void;
  onError?: (message: string) => void;
  onGuard?: (decision: GuardDecision) => void;
  onSupport?: () => void;
}

/**
 * Send a message and stream the reply. Resolves when the stream ends.
 * Aborting `signal` stops reading and closes the connection (the server then
 * saves whatever it had generated); the promise rejects with an AbortError.
 * Network/HTTP failures reject with NetworkError/ApiError (a 503 with
 * modelStatus set = the model isn't ready yet).
 */
export async function streamMessage(
  conversationId: string,
  body: MessageBody,
  handlers: StreamHandlers,
  signal?: AbortSignal,
): Promise<void> {
  let res: Response;
  try {
    res = await fetch(url(`/api/conversations/${encodeURIComponent(conversationId)}/messages`), {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify(body),
      signal,
    });
  } catch (e) {
    if (e instanceof DOMException && e.name === "AbortError") throw e;
    throw new NetworkError();
  }
  if (isUnreachable(res)) throw new NetworkError();
  if (!res.ok) throw await apiError(res);
  if (!res.body) throw new NetworkError("The server sent no reply stream");

  const parser = new SSEParser((event) => {
    switch (event.type) {
      case "token":
        handlers.onToken?.(event.text);
        break;
      case "blocked":
        handlers.onBlocked?.(event);
        break;
      case "done":
        handlers.onDone?.(event);
        break;
      case "error":
        handlers.onError?.(event.message);
        break;
      case "guard":
        handlers.onGuard?.(event.decision);
        break;
      case "support":
        handlers.onSupport?.();
        break;
    }
  });

  const reader = res.body.getReader();
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      parser.push(value);
    }
    parser.flush();
  } catch (e) {
    if (e instanceof DOMException && e.name === "AbortError") throw e;
    if (signal?.aborted) throw new DOMException("Aborted", "AbortError");
    throw new NetworkError("The connection broke while the reply was streaming");
  } finally {
    reader.releaseLock();
  }
}
