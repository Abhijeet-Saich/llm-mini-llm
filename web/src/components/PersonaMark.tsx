// Persona identity: a small monochrome geometric glyph per persona (no emojis).
// Drawn with currentColor, so the surrounding text colour sets it.

import type { ReactElement } from "react";

const SHAPES: Record<string, ReactElement> = {
  // a cursor in a cell
  assistant: (
    <>
      <rect x="3.5" y="3.5" width="13" height="13" />
      <rect x="8.5" y="8.5" width="3" height="3" fill="currentColor" stroke="none" />
    </>
  ),
  trickster: <path d="M10 2.5 17.5 10 10 17.5 2.5 10Z" />,
  magician: <path d="M10 2.5 11.9 8.1 17.5 10 11.9 11.9 10 17.5 8.1 11.9 2.5 10 8.1 8.1Z" />,
  scientist: (
    <>
      <ellipse cx="10" cy="10" rx="8" ry="4" transform="rotate(-30 10 10)" />
      <circle cx="10" cy="10" r="2" fill="currentColor" stroke="none" />
    </>
  ),
  founder: <path d="M10 3 17 16.5H3Z" />,
};

export function PersonaMark({ personaId, className = "mark" }: { personaId: string | undefined; className?: string }) {
  return (
    <svg className={className} viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.5"
         strokeLinejoin="round" aria-hidden="true" focusable="false">
      {SHAPES[personaId ?? ""] ?? SHAPES.assistant}
    </svg>
  );
}
