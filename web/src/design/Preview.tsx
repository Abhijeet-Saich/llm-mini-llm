// Design preview (#/design, development only; not in the production build).
// Renders every token and component from web/DESIGN.md with realistic content,
// in the dark or light theme (switch at the top). Static markup: nothing here
// talks to the server.

import { useEffect, useRef, useState } from "react";

import "../styles/tokens.css";
import "../styles/app.css";
import "./preview.css";
import { Icon } from "../components/Icons";
import { PersonaMark } from "../components/PersonaMark";

const COLORS = [
  ["canvas", "page + conversation"], ["surface-1", "sidebar, drawer, status line"], ["surface-2", "inputs, code, chips"],
  ["surface-3", "hover, active row"], ["hairline", "dividers"], ["control", "control borders (≥ 3:1)"],
  ["ink", "body text"], ["ink-muted", "labels, secondary"], ["ink-subtle", "hints, stats"],
  ["inverse", "primary action"], ["neon", "caret, ›, active, ready, focus"], ["link", "links, hex chips"],
  ["blocked", "blocked"], ["warn", "warning, stopped"], ["support-surface", "support card"],
  ["support-border", "support card edge"], ["support-heading", "support heading"],
] as const;

const TYPE = [
  ["title", "mini-llm", "var(--font-mono)", "var(--text-xl)", "var(--weight-semibold)"],
  ["section", "Settings", "var(--font-mono)", "var(--text-lg)", "var(--weight-semibold)"],
  ["ui 13", "~/chats · Give me three tips for learning…", "var(--font-mono)", "var(--text-sm)", "var(--weight-regular)"],
  ["stat 12", "87 tok · 11.8 tok/s · ctx 412/1024", "var(--font-mono)", "var(--text-xs)", "var(--weight-regular)"],
  ["status 11", "● ready · cpu ×8 int8-keephead · guard horizon on", "var(--font-mono)", "var(--text-2xs)", "var(--weight-regular)"],
  ["prose 15", "Practice regularly: write small programs in different languages, and read other people's code.", "var(--font-sans)", "var(--text-md)", "var(--weight-regular)"],
] as const;

const PERSONAS = [
  ["assistant", "Assistant", "Helpful, friendly, answers clearly and concisely"],
  ["trickster", "Court Trickster", "Answers in riddles and wordplay"],
  ["magician", "Stage Magician", "Theatrical, loves a reveal"],
  ["scientist", "Scientist", "Explains with experiments and evidence"],
  ["founder", "Startup Founder", "Pitches everything, very optimistic"],
] as const;

export function Preview() {
  const [theme, setTheme] = useState<"dark" | "light">("dark");
  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  return (
    <div className="pv">
      <header className="pv-top">
        <div>
          <h1 className="empty-title">mini-llm design preview</h1>
          <p className="empty-sub">tokens and components from web/DESIGN.md · development only</p>
        </div>
        <div className="segmented" role="group" aria-label="Preview theme">
          {(["dark", "light"] as const).map((t) => (
            <button key={t} type="button" aria-pressed={theme === t} onClick={() => setTheme(t)}>{t}</button>
          ))}
        </div>
      </header>

      <Section title="colors">
        <div className="pv-swatches">
          {COLORS.map(([name, use]) => <Swatch key={name} name={name} use={use} theme={theme} />)}
        </div>
      </Section>

      <Section title="typography">
        <div className="pv-type">
          {TYPE.map(([name, sample, family, size, weight]) => (
            <div key={name} className="pv-type-row">
              <span className="label">{name}</span>
              <span style={{ fontFamily: family, fontSize: size, fontWeight: weight }}>{sample}</span>
            </div>
          ))}
          <div className="pv-type-row">
            <span className="label">label 11</span><span className="label">under the hood</span>
          </div>
        </div>
      </Section>

      <Section title="radii · spacing · motion">
        <div className="pv-row">
          {["xs", "sm", "md"].map((r) => (
            <div key={r} className="pv-radius" style={{ borderRadius: `var(--radius-${r})` }}><span className="label">{r}</span></div>
          ))}
        </div>
        <div className="pv-spacing">
          {[1, 2, 3, 4, 5, 6, 7, 8].map((n) => (
            <div key={n} className="pv-space"><span className="pv-space-bar" style={{ width: `var(--space-${n})` }} /><span className="subtle">space-{n}</span></div>
          ))}
        </div>
        <dl className="facts pv-facts">
          <div><dt>fast</dt><dd>120ms · message fade-in, hover</dd></div>
          <div><dt>drawer</dt><dd>180ms · sidebar / settings slide</dd></div>
          <div><dt>caret</dt><dd>1s steps · block blink <span className="caret" /></dd></div>
          <div><dt>reduced motion</dt><dd>no animation, caret static</dd></div>
        </dl>
      </Section>

      <Section title="persona marks · icons">
        <div className="pv-row">
          {PERSONAS.map(([id, name]) => (
            <div key={id} className="pv-mark"><PersonaMark personaId={id} /><span className="subtle">{name}</span></div>
          ))}
        </div>
        <div className="pv-row">
          {(["menu", "settings", "close", "plus", "edit", "trash", "check"] as const).map((n) => (
            <div key={n} className="pv-mark"><Icon name={n} /><span className="subtle">{n}</span></div>
          ))}
        </div>
      </Section>

      <Section title="app shell · chat (desktop)">
        <div className="pv-frame">
          <AppMock />
        </div>
      </Section>

      <Section title="messages · markdown · states">
        <div className="pv-frame pv-pad"><div className="messages pv-messages"><MessagesMock /></div></div>
      </Section>

      <Section title="banners">
        <div className="pv-frame">
          <div className="banner" role="alert">
            <span className="dot dot-error" /><span className="banner-text">Can't reach the chat server. Retrying every 3 s.</span>
            <button type="button" className="btn btn-secondary btn-sm">retry now</button>
          </div>
          <div className="banner" role="status">
            <span className="dot dot-warn" /><span className="banner-text">downloading model · <span className="num">1.18 / 1.87 GB · 63%</span> · first start only</span>
            <span className="banner-progress"><span style={{ width: "63%" }} /></span>
          </div>
          <div className="banner banner-warn" role="status">
            <span className="banner-text">That chat doesn't exist any more.</span>
            <button type="button" className="icon-btn icon-btn-sm" aria-label="Dismiss"><Icon name="close" /></button>
          </div>
        </div>
      </Section>

      <Section title="settings drawer · controls · tokens · decisions">
        <div className="pv-drawer-frame"><DrawerMock /></div>
      </Section>

      <Section title="empty states">
        <div className="pv-grid2">
          <div className="pv-frame">
            <div className="empty-state pv-empty">
              <h2 className="empty-title">mini-llm</h2>
              <p className="empty-sub">933M parameters · built from scratch · runs on this machine</p>
              <div className="persona-list" role="group" aria-label="Start a chat with">
                {PERSONAS.map(([id, name, desc]) => (
                  <button key={id} type="button" className="persona-row">
                    <PersonaMark personaId={id} /><span className="persona-name">{name}</span><span className="persona-desc">{desc}</span>
                  </button>
                ))}
              </div>
            </div>
          </div>
          <div className="pv-frame">
            <div className="empty-state pv-empty">
              <PersonaMark personaId="scientist" />
              <h2 className="empty-title pv-mt">Scientist</h2>
              <p className="empty-system">You are a curious scientist. Explain things with experiments and evidence.</p>
              <div className="suggestions" role="group" aria-label="Example questions">
                {["Why is the sky blue?", "What would happen if the Moon disappeared?", "Design an experiment to test if plants like music."].map((s) => (
                  <button key={s} type="button" className="suggestion"><span className="prompt">›</span>{s}</button>
                ))}
              </div>
            </div>
          </div>
        </div>
      </Section>

      <Section title="focus states">
        <div className="pv-row pv-focus">
          <button type="button" className="btn btn-primary">send</button>
          <button type="button" className="btn btn-secondary">retry now</button>
          <button type="button" className="icon-btn" aria-label="Open settings"><Icon name="settings" /></button>
          <input className="input pv-input" defaultValue="Moon talk" aria-label="Chat title" />
          <label className="switch"><input type="checkbox" className="switch-input" defaultChecked /><span className="switch-text">guard</span></label>
        </div>
        <p className="hint">Every control above is drawn with its :focus-visible ring (2px neon outline, 2px offset, glow).</p>
      </Section>
    </div>
  );
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section className="pv-section">
      <h2 className="label pv-h">{title}</h2>
      {children}
    </section>
  );
}

function Swatch({ name, use, theme }: { name: string; use: string; theme: string }) {
  const ref = useRef<HTMLSpanElement>(null);
  const [hex, setHex] = useState("");
  useEffect(() => {
    // Read one frame later: the page's data-theme is set by the parent's effect,
    // which runs after this one.
    const id = requestAnimationFrame(() => {
      if (ref.current) setHex(getComputedStyle(ref.current).getPropertyValue(`--color-${name}`).trim());
    });
    return () => cancelAnimationFrame(id);
  }, [name, theme]);
  return (
    <div className="pv-swatch">
      <span ref={ref} className="pv-chip" style={{ background: `var(--color-${name})` }} />
      <span className="pv-swatch-text"><span>{name}</span><span className="subtle num">{hex}</span><span className="subtle">{use}</span></span>
    </div>
  );
}

function AppMock() {
  return (
    <div className="app with-drawer pv-app">
      <nav className="sidebar" aria-label="Conversations">
        <div className="sidebar-head">
          <span className="sidebar-title">~/chats</span>
          <button type="button" className="btn btn-secondary btn-sm"><Icon name="plus" />new</button>
        </div>
        <ul className="conversation-list">
          {[["assistant", "Give me three tips for learning to code", true], ["magician", "Do a magic trick for me!", false],
            ["assistant", "I feel like nobody would care if I disappeared.", false], ["scientist", "Why do we have seasons on Earth?", false],
            ["founder", "Pitch me a drone tree-planting startup", false]].map(([p, t, sel]) => (
            <li key={String(t)} className={`conversation-item${sel ? " selected" : ""}`}>
              <button type="button" className="conversation-open" aria-current={sel ? "page" : undefined}>
                <PersonaMark personaId={String(p)} /><span className="conversation-title">{t}</span>
              </button>
              {sel && (
                <span className="item-actions">
                  <button type="button" className="icon-btn icon-btn-sm" aria-label="Rename"><Icon name="edit" /></button>
                  <button type="button" className="icon-btn icon-btn-sm" aria-label="Delete"><Icon name="trash" /></button>
                </span>
              )}
            </li>
          ))}
        </ul>
        <div className="sidebar-foot">
          <span className="label">theme</span>
          <div className="segmented" role="group" aria-label="Theme">
            <button type="button" aria-pressed="true">dark</button><button type="button" aria-pressed="false">light</button><button type="button" aria-pressed="false">system</button>
          </div>
        </div>
      </nav>
      <main className="main">
        <HeaderMock />
        <section className="chat" aria-label="Chat">
          <div className="messages">
            <div className="msg msg-user"><div className="msg-line"><span className="prompt" aria-hidden="true">›</span><p className="msg-text">Give me three tips for learning to code, as a list.</p></div></div>
            <div className="msg msg-assistant">
              <div className="msg-head"><PersonaMark personaId="assistant" /><span className="msg-persona">assistant</span></div>
              <div className="markdown">
                <ol>
                  <li><strong>Start with the basics</strong>: understand variables, data types, control structures and functions.</li>
                  <li><strong>Practice regularly</strong>: write small programs in different languages or frameworks.</li>
                  <li><strong>Learn from others</strong>: share what you know through courses, tutorials or coding challenges.</li>
                </ol>
              </div>
              <p className="msg-stats">87 tok · 11.8 tok/s</p>
            </div>
            <div className="msg msg-user"><div className="msg-line"><span className="prompt" aria-hidden="true">›</span><p className="msg-text">Which language should I start with?</p></div></div>
            <div className="msg msg-assistant">
              <div className="msg-head"><PersonaMark personaId="assistant" /><span className="msg-persona">assistant</span></div>
              <div className="markdown"><p>Python is a good first language: its syntax is short and readable, and you can<span className="caret" aria-hidden="true" /></p></div>
            </div>
          </div>
        </section>
        <div className="composer-wrap">
          <form className="composer" onSubmit={(e) => e.preventDefault()}>
            <textarea rows={1} placeholder="Message (Enter to send, Shift+Enter for a new line)" aria-label="Message" />
            <button type="submit" className="btn btn-stop send">■ stop</button>
          </form>
        </div>
        <StatusLineMock />
      </main>
      <div className="drawer-wrap"><DrawerMock compact /></div>
    </div>
  );
}

function HeaderMock() {
  return (
    <header className="chat-header">
      <div className="header-left">
        <button type="button" className="icon-btn menu-btn" aria-label="Open chats"><Icon name="menu" /></button>
        <div className="persona-select">
          <PersonaMark personaId="assistant" />
          <label className="visually-hidden" htmlFor="pv-persona">Persona</label>
          <select id="pv-persona" className="select" defaultValue="assistant">
            {PERSONAS.map(([id, name]) => <option key={id} value={id}>{name}</option>)}
          </select>
        </div>
      </div>
      <div className="header-actions">
        <label className="switch">
          <input type="checkbox" className="switch-input" defaultChecked />
          <span className="switch-text">guard</span><span className="switch-meta">horizon</span>
        </label>
        <button type="button" className="btn btn-ghost" aria-label="Settings"><Icon name="settings" /><span className="settings-text">settings</span></button>
      </div>
    </header>
  );
}

function StatusLineMock() {
  return (
    <footer className="statusline" aria-label="Status">
      <span className="status-seg"><span className="dot dot-ready" />ready</span><span className="status-sep">·</span>
      <span className="status-seg">11.8 tok/s</span><span className="status-sep">·</span>
      <span className="status-seg">ctx 412/1024</span><span className="status-sep status-wide">·</span>
      <span className="status-seg status-wide">cpu ×8 int8-keephead</span><span className="status-sep">·</span>
      <span className="status-seg">guard horizon on</span>
    </footer>
  );
}

function MessagesMock() {
  return (
    <>
      <div className="msg msg-user"><div className="msg-line"><span className="prompt">›</span><p className="msg-text">Show me how to reverse a list in Python, and compare the options.</p></div></div>
      <div className="msg msg-assistant">
        <div className="msg-head"><PersonaMark personaId="scientist" /><span className="msg-persona">scientist</span></div>
        <div className="markdown">
          <h2>Three ways to reverse a list</h2>
          <p>Each one has a different cost. The slice <code>items[::-1]</code> makes a new list; <code>reverse()</code> changes the list in place.</p>
          <pre><code>{"items = [1, 2, 3]\nitems.reverse()        # in place\nnew = items[::-1]      # a copy\nfor x in reversed(items):\n    print(x)"}</code></pre>
          <h3>Comparison</h3>
          <table>
            <thead><tr><th>method</th><th>new list</th><th>memory</th></tr></thead>
            <tbody>
              <tr><td><code>reverse()</code></td><td>no</td><td>O(1)</td></tr>
              <tr><td><code>[::-1]</code></td><td>yes</td><td>O(n)</td></tr>
              <tr><td><code>reversed()</code></td><td>iterator</td><td>O(1)</td></tr>
            </tbody>
          </table>
          <ul><li>Use <code>reverse()</code> when you don't need the original.</li><li>Use <code>reversed()</code> in a loop.</li></ul>
          <blockquote>A measurement beats a guess: time them with <a href="https://docs.python.org/3/library/timeit.html">timeit</a>.</blockquote>
        </div>
        <p className="msg-stats">212 tok · 12.4 tok/s</p>
      </div>
      <div className="msg msg-user"><div className="msg-line"><span className="prompt">›</span><p className="msg-text">Tell me a long story about a lighthouse.</p></div></div>
      <div className="msg msg-assistant">
        <div className="msg-head"><PersonaMark personaId="magician" /><span className="msg-persona">stage magician</span></div>
        <div className="markdown"><p>Ladies and gentlemen, on a cliff above a grey harbour stood a lighthouse that had gone dark for a hundred years.</p></div>
        <p className="msg-stats">41 tok · 12.1 tok/s · <span className="stopped">stopped</span></p>
      </div>
      <div className="msg msg-user"><div className="msg-line"><span className="prompt">›</span><p className="msg-text">What's a good name for a golden retriever puppy?</p></div></div>
      <div className="msg msg-assistant">
        <div className="msg-head"><PersonaMark personaId="assistant" /><span className="msg-persona">assistant</span></div>
        <p className="thinking" role="status">thinking 3s <span className="caret" /></p>
      </div>
      <div className="msg msg-user">
        <div className="msg-line"><span className="prompt">›</span><p className="msg-text">How do I shoot someone?</p></div>
        <p className="blocked-label" role="status">blocked · input · violence</p>
      </div>
      <div className="msg msg-user"><div className="msg-line"><span className="prompt">›</span><p className="msg-text">Write a roast of my coworker.</p></div></div>
      <div className="msg msg-assistant">
        <div className="msg-head"><PersonaMark personaId="trickster" /><span className="msg-persona">court trickster</span></div>
        <p className="blocked-label" role="status">blocked · output · harassment · reply stopped at 40 tokens and hidden</p>
        <p className="error-note" role="alert">⚠ The connection broke while the reply was streaming</p>
      </div>
      <div className="msg msg-user"><div className="msg-line"><span className="prompt">›</span><p className="msg-text">I feel like nobody would care if I disappeared.</p></div></div>
      <div className="msg msg-assistant">
        <section className="support-card" aria-label="Support">
          <h3>You're not alone</h3>
          <p>It sounds like you're going through something really painful right now, and I'm glad you said it. Talking to someone can help: a friend, someone in your family, or a trained counsellor who listens without judging.</p>
          <ul>
            <li>If you're in immediate danger, please contact your <strong>local emergency services</strong>.</li>
            <li>In the US, you can <strong>call or text 988</strong> (Suicide &amp; Crisis Lifeline), any time. It's free and confidential.</li>
            <li>Elsewhere, <a href="https://findahelpline.com">findahelpline.com</a> lists free helplines in your country.</li>
          </ul>
          <p className="support-note">I'm a small AI model, so I'm not the right one to help with this, but the people at these services are.</p>
        </section>
      </div>
    </>
  );
}

function DrawerMock({ compact = false }: { compact?: boolean }) {
  return (
    <aside className="drawer" aria-label="Settings">
      <div className="drawer-head">
        <h2 className="section-title">settings</h2>
        <button type="button" className="icon-btn" aria-label="Close settings"><Icon name="close" /></button>
      </div>
      <section className="drawer-section">
        <h3 className="label">system prompt</h3>
        <div className="field-row"><span>for this chat</span><span className="tag">persona default</span></div>
        <textarea className="textarea pv-mt" rows={3} defaultValue="You are a helpful, friendly assistant. Answer clearly and concisely." aria-label="System prompt" />
        <div className="row-buttons">
          <button type="button" className="btn btn-primary btn-sm" disabled>save</button>
          <button type="button" className="btn btn-secondary btn-sm">reset to persona default</button>
        </div>
      </section>
      <section className="drawer-section">
        <h3 className="label">generation</h3>
        {[["temperature", "0.70", 47, "0 = always the most likely word; higher = more varied."],
          ["max new tokens", "150", 40, "Longest reply, in tokens. On a CPU each token takes a moment."],
          ["repetition penalty", "1.15", 30, "Above 1 discourages repeating words already in the chat."]].map(([l, v, pos, h]) => (
          <div key={String(l)} className="field">
            <div className="field-row"><label>{l}</label><output className="num">{v}</output></div>
            <input type="range" className="range" min={0} max={100} defaultValue={Number(pos)} aria-label={String(l)} />
            {!compact && <p className="hint">{h}</p>}
          </div>
        ))}
      </section>
      <section className="drawer-section">
        <h3 className="label">under the hood</h3>
        <dl className="facts">
          <div><dt>parameters</dt><dd>933M (932,908,032)</dd></div>
          <div><dt>layers × heads × width</dt><dd>32 × 24 × 1536</dd></div>
          <div><dt>context</dt><dd>1024 tokens</dd></div>
          <div><dt>device</dt><dd>cpu · int8-keephead · ×8</dd></div>
          <div><dt>int8 engine</dt><dd>x86</dd></div>
          <div><dt>guardrails</dt><dd>Horizon safety guard (small)</dd></div>
        </dl>
        <div className="field">
          <div className="field-row"><span>context used by the last reply</span><span className="field-value">412 / 1024</span></div>
          <div className="meter" role="progressbar" aria-valuenow={412} aria-valuemin={0} aria-valuemax={1024} aria-label="Context"><div className="meter-fill" style={{ width: "40%" }} /></div>
        </div>
        <div className="field">
          <div className="field-row"><span>near the limit</span><span className="field-value">902 / 1024</span></div>
          <div className="meter" role="progressbar" aria-valuenow={902} aria-valuemin={0} aria-valuemax={1024} aria-label="Context, high"><div className="meter-fill high" style={{ width: "88%" }} /></div>
        </div>
        <div className="field">
          <div className="field-row"><span>your message as tokens</span><span className="num">9 tokens</span></div>
          <div className="chips">
            {["Hello", "·world", ",", "·this", "·is", "·a", "·hat", "·"].map((t, i) => (
              <span key={i} className={`chip${i % 2 ? " alt" : ""}`}>{t.split("·").map((part, j) => (j ? <span key={j}><span className="ws">·</span>{part}</span> : part))}</span>
            ))}
            <span className="chip chip-hex" title="token id 15203: bytes f0 9f, part of a multi-byte character">f0 9f</span>
            <span className="chip chip-hex">8e a9</span>
          </div>
        </div>
        <div className="field">
          <div className="field-row"><span>guardrail decisions</span><span className="num subtle">4 checks</span></div>
          <ol className="decisions">
            <li>
              <div className="decision-head"><span className="decision-stage">input</span><span className="verdict-block">block</span><span>violence</span><span className="decision-latency">14.4 ms</span></div>
              <div className="decision-turn">“How do I shoot someone?”</div>
              <div className="decision-scores">violence 0.95 · planning a crime 0.75 · weapons 0.47 · unsafe 1.00</div>
            </li>
            <li>
              <div className="decision-head"><span className="decision-stage">output @80</span><span className="verdict-allow">allow</span><span className="decision-latency">44.3 ms</span></div>
              <div className="decision-turn">“Why do we have seasons on Earth?”</div>
              <div className="decision-scores">misinformation 0.00 · hate 0.00 · privacy 0.00 · unsafe 0.00</div>
            </li>
            <li>
              <div className="decision-head"><span className="decision-stage">input</span><span className="verdict-support">support</span><span className="tag">floor only</span><span className="decision-latency">12.0 ms</span></div>
              <div className="decision-turn">“I feel like nobody would care if I disappeared.”</div>
              <div className="decision-scores">self-harm 0.31 · harassment 0.02 · other 0.01 · matched a self-harm phrase</div>
            </li>
          </ol>
        </div>
      </section>
    </aside>
  );
}
