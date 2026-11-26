import { describe, expect, it } from "vitest";

import { SSEParser } from "./sse";
import type { StreamEvent } from "./types";

const enc = new TextEncoder();

function collect(): { events: StreamEvent[]; parser: SSEParser } {
  const events: StreamEvent[] = [];
  return { events, parser: new SSEParser((e) => events.push(e)) };
}

const ev = (obj: object) => `data: ${JSON.stringify(obj)}\n\n`;

describe("SSEParser", () => {
  it("parses one event per chunk", () => {
    const { events, parser } = collect();
    parser.push(enc.encode(ev({ type: "token", text: "Hi" })));
    parser.push(enc.encode(ev({ type: "token", text: " there" })));
    expect(events).toEqual([
      { type: "token", text: "Hi" },
      { type: "token", text: " there" },
    ]);
  });

  it("parses several events merged into one chunk", () => {
    const { events, parser } = collect();
    const done = { type: "done", tokens: 2, tokens_per_sec: 3.5, context_tokens: 40, context_limit: 1024 };
    parser.push(enc.encode(ev({ type: "token", text: "a" }) + ev({ type: "token", text: "b" }) + ev(done)));
    expect(events.map((e) => e.type)).toEqual(["token", "token", "done"]);
    expect(events[2]).toEqual(done);
  });

  it("waits for the rest of an event split across chunks", () => {
    const { events, parser } = collect();
    const whole = ev({ type: "token", text: "split here" }) + ev({ type: "token", text: "next" });
    const cuts = [3, 10, whole.indexOf("\n\n") + 1, whole.length - 4];
    let last = 0;
    for (const cut of cuts) {
      parser.push(enc.encode(whole.slice(last, cut)));
      last = cut;
    }
    expect(events).toEqual([{ type: "token", text: "split here" }]);   // second not complete yet
    parser.push(enc.encode(whole.slice(last)));
    expect(events).toEqual([
      { type: "token", text: "split here" },
      { type: "token", text: "next" },
    ]);
  });

  it("handles every possible split point, byte by byte", () => {
    const whole = enc.encode(ev({ type: "token", text: "héllo 🎩" }) + ev({ type: "token", text: "!" }));
    for (let cut = 1; cut < whole.length; cut++) {
      const { events, parser } = collect();
      parser.push(whole.slice(0, cut));
      parser.push(whole.slice(cut));
      expect(events).toEqual([
        { type: "token", text: "héllo 🎩" },
        { type: "token", text: "!" },
      ]);
    }
  });

  it("keeps a multi-byte character that is cut in half", () => {
    const { events, parser } = collect();
    const bytes = enc.encode(ev({ type: "token", text: "🎩" }));
    const mid = bytes.indexOf(0xf0) + 2;              // inside the 4-byte emoji
    parser.push(bytes.slice(0, mid));
    parser.push(bytes.slice(mid));
    expect(events).toEqual([{ type: "token", text: "🎩" }]);
  });

  it("accepts CRLF line endings and a final event without a blank line", () => {
    const { events, parser } = collect();
    parser.push('data: {"type":"token","text":"x"}\r\n\r\ndata: {"type":"error","message":"boom"}');
    expect(events).toEqual([{ type: "token", text: "x" }]);
    parser.flush();
    expect(events).toEqual([
      { type: "token", text: "x" },
      { type: "error", message: "boom" },
    ]);
  });

  it("treats a CRLF split between two chunks as one line break", () => {
    const { events, parser } = collect();
    parser.push('data: {"type":"token","text":"a"}\r');
    parser.push('\n\r');
    parser.push('\ndata: {"type":"token","text":"b"}\r\n\r\n');
    expect(events).toEqual([
      { type: "token", text: "a" },
      { type: "token", text: "b" },
    ]);
  });

  it("ignores comments and other fields, reports bad JSON as an error event", () => {
    const { events, parser } = collect();
    parser.push(': keep-alive\n\nevent: message\ndata: {"type":"token","text":"ok"}\n\ndata: {nope\n\n');
    expect(events[0]).toEqual({ type: "token", text: "ok" });
    expect(events[1]?.type).toEqual("error");
    expect(events).toHaveLength(2);
  });
});
