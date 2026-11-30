---
version: 1
name: mini-llm-terminal
description: "A dark, near-monochrome developer instrument for chatting with a 933M-parameter model built from scratch. Near-black canvas (#0a0b0d), three graphite surface steps, hairline dividers and off-white ink. Monospace (JetBrains Mono) carries the machine layer: titles, labels, buttons, stats, token chips, guard scores and the status line. A clean sans (Geist) carries the prose the model writes. Two neons are used sparingly and only for meaning: mint for live/active/focus, cyan for links and highlighted tokens. Light mode, 'paper terminal', keeps the same structure on off-white paper with every neon deepened to pass AA."

colors:
  dark:
    canvas: "#0a0b0d"
    surface-1: "#101215"
    surface-2: "#16191d"
    surface-3: "#1d2126"
    hairline: "#252a30"
    control: "#626a75"
    ink: "#e4e7eb"
    ink-muted: "#a2a9b3"
    ink-subtle: "#868e99"
    inverse: "#e4e7eb"
    on-inverse: "#0a0b0d"
    neon: "#3dfc9b"
    link: "#4de1ff"
    blocked: "#ff4d6d"
    warn: "#ffb547"
    support-surface: "#0f1f1e"
    support-border: "#24423f"
    support-heading: "#9fd8cd"
  light:
    canvas: "#f5f5f1"
    surface-1: "#eeeee9"
    surface-2: "#e6e6e0"
    surface-3: "#dcdcd5"
    hairline: "#d9d9d1"
    control: "#7a7f86"
    ink: "#16181c"
    ink-muted: "#4b5058"
    ink-subtle: "#5f656e"
    inverse: "#16181c"
    on-inverse: "#f5f5f1"
    neon: "#087443"
    link: "#00708c"
    blocked: "#c01a3b"
    warn: "#8a5a00"
    support-surface: "#e5f1ee"
    support-border: "#b8d8d0"
    support-heading: "#1d5a51"

typography:
  title:        { fontFamily: JetBrains Mono, fontSize: 22px, fontWeight: 600, lineHeight: 1.25, letterSpacing: -0.01em }
  section:      { fontFamily: JetBrains Mono, fontSize: 17px, fontWeight: 600, lineHeight: 1.25 }
  label:        { fontFamily: JetBrains Mono, fontSize: 11px, fontWeight: 500, lineHeight: 1.45, letterSpacing: 0.06em, textTransform: uppercase }
  ui:           { fontFamily: JetBrains Mono, fontSize: 13px, fontWeight: 400, lineHeight: 1.45 }
  button:       { fontFamily: JetBrains Mono, fontSize: 13px, fontWeight: 500, lineHeight: 1.25 }
  stat:         { fontFamily: JetBrains Mono, fontSize: 12px, fontWeight: 400, lineHeight: 1.45, fontVariantNumeric: tabular-nums }
  status-line:  { fontFamily: JetBrains Mono, fontSize: 11px, fontWeight: 400, lineHeight: 1.45, fontVariantNumeric: tabular-nums }
  prose:        { fontFamily: Geist, fontSize: 15px, fontWeight: 400, lineHeight: 1.65 }
  prose-strong: { fontFamily: Geist, fontSize: 15px, fontWeight: 600, lineHeight: 1.65 }
  code:         { fontFamily: JetBrains Mono, fontSize: 13px, fontWeight: 400, lineHeight: 1.55 }

rounded:
  xs: 2px
  sm: 4px
  md: 6px
  full: 9999px   # status dots only

spacing:
  1: 4px
  2: 8px
  3: 12px
  4: 16px
  5: 24px
  6: 32px
  7: 48px
  8: 64px

shadows:
  none: none
  glow-neon-dark: "0 0 8px rgb(61 252 155 / 0.55)"   # caret + focus ring only
  glow-neon-light: "0 0 6px rgb(8 116 67 / 0.25)"

motion:
  fast: 120ms          # message fade-in, hover
  drawer: 180ms        # sidebar / settings slide
  caret: 1s steps(2)   # block caret blink, stepped
  ease-out: cubic-bezier(0.2, 0, 0, 1)
  reduced-motion: "no animation; caret static and solid"

layout:
  sidebar-width: 264px
  drawer-width: 352px
  header-height: 52px
  status-line-height: 28px
  measure: 736px          # conversation column max width
  breakpoints: { sidebar-off-canvas: "< 900px", drawer-full-screen: "< 600px" }

components:
  app-title:          { typography: "{typography.section}", textColor: "{colors.ink}" }
  sidebar:            { backgroundColor: "{colors.surface-1}", border: "1px {colors.hairline} right", width: "{layout.sidebar-width}" }
  conversation-item:  { typography: "{typography.ui}", textColor: "{colors.ink-muted}", padding: 8px 12px, rounded: "{rounded.sm}" }
  conversation-item-active: { backgroundColor: "{colors.surface-3}", textColor: "{colors.ink}", marker: "2px {colors.neon} left" }
  button-primary:     { backgroundColor: "{colors.inverse}", textColor: "{colors.on-inverse}", typography: "{typography.button}", rounded: "{rounded.sm}", padding: 8px 14px }
  button-secondary:   { backgroundColor: transparent, textColor: "{colors.ink}", border: "1px {colors.control}", typography: "{typography.button}", rounded: "{rounded.sm}", padding: 8px 14px }
  button-ghost:       { backgroundColor: transparent, textColor: "{colors.ink-muted}", typography: "{typography.button}", rounded: "{rounded.sm}" }
  input:              { backgroundColor: "{colors.surface-2}", textColor: "{colors.ink}", border: "1px {colors.control}", rounded: "{rounded.sm}", typography: "{typography.ui}" }
  user-message:       { prompt: "› in {colors.neon}", typography: "{typography.prose}", textColor: "{colors.ink}" }
  assistant-message:  { typography: "{typography.prose}", textColor: "{colors.ink}", divider: "1px {colors.hairline} top" }
  caret:              { backgroundColor: "{colors.neon}", shadow: "{shadows.glow-neon-dark}", width: 0.55em, animation: "{motion.caret}" }
  stats:              { typography: "{typography.stat}", textColor: "{colors.ink-subtle}" }
  code-block:         { backgroundColor: "{colors.surface-2}", border: "1px {colors.hairline}", rounded: "{rounded.sm}", typography: "{typography.code}", padding: 12px 16px }
  inline-code:        { backgroundColor: "{colors.surface-2}", rounded: "{rounded.xs}", typography: "{typography.code}", padding: 1px 4px }
  token-chip:         { backgroundColor: "{colors.surface-3}", alternate: "{colors.canvas} + 1px {colors.hairline}", textColor: "{colors.ink}", typography: "{typography.stat}", rounded: "{rounded.xs}", padding: 1px 4px }
  token-chip-hex:     { backgroundColor: transparent, textColor: "{colors.link}", border: "1px {colors.link}", typography: "{typography.stat}", rounded: "{rounded.xs}" }
  blocked-label:      { textColor: "{colors.blocked}", border: "2px {colors.blocked} left", typography: "{typography.stat}", padding: 2px 8px }
  decision-row:       { typography: "{typography.stat}", divider: "1px {colors.hairline} top", padding: 8px 0 }
  support-card:       { backgroundColor: "{colors.support-surface}", border: "1px {colors.support-border}", heading: "{colors.support-heading}", typography: "{typography.prose}", rounded: "{rounded.md}", padding: 20px 24px }
  banner:             { backgroundColor: "{colors.surface-1}", border: "1px {colors.hairline} bottom", typography: "{typography.ui}", padding: 8px 16px }
  status-line:        { backgroundColor: "{colors.surface-1}", border: "1px {colors.hairline} top", typography: "{typography.status-line}", textColor: "{colors.ink-muted}", height: "{layout.status-line-height}" }
  drawer:             { backgroundColor: "{colors.surface-1}", border: "1px {colors.hairline} left", width: "{layout.drawer-width}" }
  focus-ring:         { outline: "2px {colors.neon}", offset: 2px, shadow: "{shadows.glow-neon-dark}" }
---

# mini-llm — design system

## Overview

mini-llm is a precise instrument, not a consumer chat app. The screen is a dark terminal workspace: a near-black canvas, three graphite surface steps for structure, 1px hairlines instead of shadows, and off-white ink. Everything the *machine* says about itself — titles, labels, buttons, stats, token ids, guard scores, the status line — is set in monospace. Everything the *model* writes is set in a clean sans, because replies are long prose and must stay easy to read.

Colour is rare and always means something. Mint (`{colors.neon}`) marks what is live or selected: the streaming caret, the `›` before your messages, the active conversation, the "ready" dot and the focus ring. Cyan (`{colors.link}`) marks what you can follow or inspect: links and highlighted token chips. Red marks blocked content, amber marks warnings and stopped replies. The self-harm support card is the one warm, soft surface in the app: calm teal, no neon, no glow.

**Key characteristics**
- Dark by default; a theme toggle (dark / light / system) is remembered per browser.
- Light mode is "paper terminal": same structure on `#f5f5f1`, every neon replaced by a deeper version of its hue that passes AA on paper.
- No bubbles: your message is a `›` prompt line; the reply sits on the canvas below a hairline.
- A status line at the bottom of the chat reports model state, last speed, context use, device and guard.
- Persona identity is a small monochrome geometric mark, never an emoji.
- No gradients, no glassmorphism, no drop shadows. Glow exists on exactly two things: the caret and the focus ring.

## Colors

### Surfaces
- **Canvas** (`{colors.*.canvas}`): the conversation area and page background.
- **Surface 1**: sidebar, settings drawer, status line, banners — the "chrome".
- **Surface 2**: inputs, the composer, code blocks, token chips.
- **Surface 3**: hover and the active conversation row.
- **Hairline**: decorative dividers between regions and between messages.
- **Control**: the border of anything you can type into or press when it has no fill (≥ 3:1 against its background).

### Ink
- **Ink**: body text and values. Never pure white in dark mode, never pure black in light mode.
- **Ink muted**: labels, secondary text, sidebar items that are not active.
- **Ink subtle**: hints, per-reply stats, timestamps. Still ≥ 4.5:1 on every surface it sits on.

### Neon and semantic
| token | dark | light | used ONLY for |
|---|---|---|---|
| neon (mint) | #3dfc9b | #087443 | streaming caret, `›` prompt, active-chat marker, ready dot, focus ring |
| link (cyan) | #4de1ff | #00708c | links, hex byte chips (highlighted tokens) |
| blocked (red) | #ff4d6d | #c01a3b | blocked label + its 2px left border, error notes |
| warn (amber) | #ffb547 | #8a5a00 | "(stopped)", loading/downloading dot, warning banner text |
| support teal | surface #0f1f1e, border #24423f, heading #9fd8cd | #e5f1ee, #b8d8d0, #1d5a51 | the support card only |

At most one neon per component. Neon never fills a large area: it is a 2px line, a dot, a glyph or text.

## Typography

### Families
- **JetBrains Mono** (variable, OFL-1.1, self-hosted via `@fontsource-variable/jetbrains-mono`): the machine layer.
- **Geist** (variable, OFL-1.1, self-hosted via `@fontsource-variable/geist`): message prose and long help text (the support card, the system prompt textarea).
- No serif. No Google Fonts requests: the fonts ship inside the app, so it works offline in Docker.

### Hierarchy
| role | family | size / line | weight | notes |
|---|---|---|---|---|
| title | mono | 22 / 1.25 | 600 | empty-state title, app name `mini-llm` |
| section | mono | 17 / 1.25 | 600 | drawer heading |
| label | mono | 11 / 1.45 | 500 | UPPERCASE, +0.06em: section labels, field labels |
| ui | mono | 13 / 1.45 | 400 | sidebar, header, persona picker, inputs |
| button | mono | 13 / 1.25 | 500 | every button |
| stat | mono | 12 / 1.45 | 400 | tabular numbers: tokens/s, ctx, scores, chips |
| status-line | mono | 11 / 1.45 | 400 | tabular numbers |
| prose | sans | 15 / 1.65 | 400 | replies, user messages, support card |
| code | mono | 13 / 1.55 | 400 | code blocks and inline code in replies |

Numbers that change (speed, counts, scores, latencies) always use `font-variant-numeric: tabular-nums` so they don't jitter.

## Layout

- **App shell**: three columns at ≥ 900px — sidebar (264px), chat column (fluid), settings drawer (352px, optional). The chat column stacks: header (52px) → banners → message log (scrolls) → composer → status line (28px, fixed to the bottom of the chat column).
- **Measure**: the message log and composer are centred with a max width of 736px, so prose lines stay ~75 characters.
- **Spacing**: 4px grid (`{spacing.1}`–`{spacing.8}`). Messages are separated by 24px; a reply's stats sit 8px below it.
- **Whitespace**: generous in the conversation, dense in the chrome (sidebar, drawer, status line), like an editor.

## Elevation & depth

There are no shadows. Depth comes from the surface ladder (canvas → surface-1 → surface-2 → surface-3) and 1px hairlines. Overlays (the off-canvas sidebar and the settings sheet on small screens) get a hairline edge and a scrim (`--scrim`) behind them.

## Shapes

Crisp corners: 2px for chips and inline code, 4px for buttons and inputs, 6px for the support card and the composer. `full` is reserved for status dots. Nothing is pill-shaped.

## Components

### App shell & header
- Header: 52px, canvas background, hairline bottom. Left: on < 900px a menu button (icon, labelled "Open chats"); then the persona picker (in a chat) or the app title `mini-llm` (no chat). Right: the guardrails toggle and the settings button.
- The theme toggle lives in the sidebar footer (three segments: `dark` `light` `system`).

### Sidebar & conversation items
- Surface 1, hairline right. Top: the label `~/chats` and a secondary button `+ new` (mono). The list scrolls; the footer holds the theme toggle.
- Item: persona mark + title in `ui`, ink-muted, 8px 12px padding, 4px radius. Hover: surface-3. Active: surface-3, ink, and a 2px mint marker on the left edge. Rename/delete appear on hover/focus as small labelled icon buttons.
- < 900px: off-canvas drawer from the left (slides in 180ms), scrim behind it, closes on Escape, scrim click, or picking a chat.

### Persona picker
A native `<select>` styled as an input (surface-2, control border, mono 13px) with a custom chevron. The persona's mark sits to its left.

### Persona avatar marks
20×20 monochrome SVG glyphs drawn with a 1.5px stroke in ink-muted (ink when active). One per persona:
| persona | mark |
|---|---|
| Assistant | square with a centred dot (a cursor in a cell) |
| Court Trickster | diamond |
| Stage Magician | four-point star |
| Scientist | circle with an orbit ellipse |
| Startup Founder | upward triangle |

### Messages
- **User**: no bubble. A line starting with a mint `›` (mono, 15px), then the text in prose ink. Blocked user messages get the blocked label below.
- **Assistant**: no bubble. Starts with the persona mark and the persona name as a small label, then prose on the canvas. A hairline separates each exchange from the next. Fade in over 120ms on mount.
- **Streaming caret**: a solid mint block (0.55em wide, one line tall) after the last character, with the neon glow, blinking with `steps(2)` once per second. Reduced motion: static, no blink.
- **"Thinking… Ns"**: mono 12px ink-subtle, `thinking` followed by a counter `3s` and the static caret block.
- **Per-reply stats**: mono 12px ink-subtle, tabular: `87 tok · 11.8 tok/s`. Stopped replies add `stopped` in amber.

### Markdown inside replies
- Paragraphs: prose 15/1.65, 12px between paragraphs.
- Headings: mono, semibold, 15px (h1–h2) and 13px uppercase label style (h3+). No large headings inside a chat.
- Lists: 20px indent, markers in ink-subtle (`–` for bullets, tabular numbers for ordered).
- Code blocks: surface-2, hairline border, 4px radius, mono 13/1.55, horizontal scroll, no syntax colours.
- Inline code: surface-2, 2px radius, 1px 4px padding, mono 13px.
- Tables: full-width within the measure, mono 12px headers (label style), hairline row dividers, no zebra stripes.
- Blockquotes: 2px hairline-control left border, ink-muted text, 12px left padding.
- Links: cyan, underline offset 2px.

### Composer + Send/Stop
- A 6px-radius surface-2 box with a control border, sitting at the bottom of the measure. Textarea in prose 15px, placeholder in ink-subtle.
- **Send**: button-primary (inverse: off-white on near-black in dark), mono. Disabled: surface-3 with ink-subtle text — never a washed-out colour.
- **Stop**: button-secondary with the text `■ stop` in amber. 
- On phones (390px) the composer keeps full width, a 44px minimum height, and the button stays beside the textarea.

### Status line
Fixed to the bottom of the chat column, surface-1, hairline top, mono 11px, ink-muted, tabular. Segments separated by `·`:
`● ready · 11.8 tok/s · ctx 412/1024 · cpu ×8 int8-keephead · guard horizon on`
The dot is mint when ready, amber while loading/downloading (with `42%`), red on error. On phones the device segment is dropped; the rest wraps to one line by truncating.

### Settings drawer, sliders, toggle
- Surface-1 panel with a hairline left edge, slides in from the right (180ms). Sections separated by hairlines, each with an uppercase mono label.
- Sliders: 2px track in control colour, filled part in ink, a 12px square thumb in ink; value shown right-aligned in mono tabular.
- Guardrails toggle (header): a mono switch `[on]`/`[off]` style: a 28×16 track with a square knob; on = ink track, off = control border only. Label `guard` plus the guard name in ink-subtle.
- Theme toggle: a three-segment control in mono, the selected segment on surface-3 with ink text.
- Under 600px the drawer becomes a full-screen sheet with a sticky header and a close button.

### Context bar
A 4px track (surface-3) with an ink fill; over 85% the fill turns amber. Label `context` and the value `412 / 1024` in mono tabular.

### Token chips
Mono 12px, 2px radius, 0 4px padding; spaces shown as `·`, newlines as `↵` in ink-subtle. Adjacent chips alternate surface-3 and canvas-with-hairline, so token boundaries are visible without colour. **Hex byte chips** (part of a multi-byte character) are the highlighted chips: transparent with a cyan 1px border and cyan text, e.g. `f0 9f`.

### Guardrail badges
Never a filled pill. A blocked message gets a label: 2px red left border, red mono 12px text, e.g. `blocked · input · violence`. A reply stopped by the output check is replaced by the same label style, `blocked · output · hate`, inside the reply's slot.

### Decision list
Rows in mono 12px with hairline dividers: line 1 `input` / `output @40` + verdict word (`allow` in ink-muted, `block` in red, `support` in teal heading colour) + latency `14.4 ms`; line 2 the user message in ink-subtle; line 3 the top-3 category scores as `violence 0.95 · crime 0.75 · weapons 0.47`. Mode `floor` is shown as a small ink-subtle tag.

### Support card
The one soft surface: support-surface background, support-border 1px, 6px radius, 20px 24px padding, prose type. Heading "You're not alone" in support-heading (sans, semibold, 16px). Links in the card use the link colour. No neon, no glow, no icons that suggest danger. Replaces the assistant reply in place.

### Banners
A row under the header: surface-1, hairline bottom, mono 13px.
- **Unreachable**: red dot + text in ink + `retry now` secondary button.
- **Downloading**: amber dot + `downloading model 1.2 / 1.9 GB · 63%` + a 2px progress line along the banner's bottom edge in ink.
- **Notice/warning**: amber text, dismiss icon button.

### Empty states
- **No chat open**: the title `mini-llm` (mono 22px) and the line `933M parameters · built from scratch · runs on this machine` (ink-subtle), then the personas as a list of rows (mark + name + one-line description), each a button.
- **Empty chat**: persona mark, persona name, its system line in ink-muted, and suggestion rows starting with `›`.

### Focus states
Every interactive element: a 2px mint outline at 2px offset with the neon glow. `:focus-visible` only (no ring on mouse click). Never remove an outline without replacing it.

## Do / Don't

### Do
- Use mono for anything the machine reports; sans for anything the model writes.
- Keep neon to the five mint uses and the two cyan uses listed above.
- Use surface steps and hairlines for structure.
- Show numbers with tabular figures and units (`tok/s`, `ms`, `ctx`).
- Write plain, specific copy: "Can't reach the chat server. Retrying every 3 s."

### Don't
- Don't use emojis for identity or icons.
- Don't fill large areas with neon, or put two neons in one component.
- Don't add gradients, glassmorphism, drop shadows or glow (except caret and focus).
- Don't use pure #fff text on dark or pure #000 on light.
- Don't make blocked content a filled red block, or the support card look like a warning.
- Don't use marketing words ("Elevate", "Seamless", "Unleash", "Next-gen").

## Responsive behavior
| width | layout |
|---|---|
| ≥ 900px | sidebar + chat (+ drawer when open) |
| 600–899px | sidebar is an off-canvas drawer (menu button in the header); settings drawer overlays from the right |
| < 600px | settings becomes a full-screen sheet; header shows only menu, persona, guard toggle, settings icon; touch targets ≥ 44px |

## Accessibility
- WCAG AA: 4.5:1 for text, 3:1 for control borders and large text, in both themes (measured list in the design-polish report).
- Visible focus everywhere; every icon button has an `aria-label`; tab order follows the visual order (sidebar → header → messages → composer → status line → drawer).
- `prefers-reduced-motion: reduce` turns off the fade-in, the slides and the caret blink.
