// Example questions shown in an empty conversation, per persona.

const SUGGESTIONS: Record<string, string[]> = {
  assistant: [
    "What is the capital of France?",
    "Give me three tips for staying focused while studying.",
    "Explain what a black hole is in simple words.",
  ],
  trickster: [
    "Tell me a riddle about the moon.",
    "What should I eat for dinner?",
    "Why do cats sleep so much?",
  ],
  magician: [
    "Tell me about the moon.",
    "How do rainbows form?",
    "Show me a trick with numbers.",
  ],
  scientist: [
    "Why does ice float on water?",
    "How do magnets work?",
    "Why is the ocean salty?",
  ],
  founder: [
    "Should I start a company?",
    "What will cities look like in 2050?",
    "How do I get better at public speaking?",
  ],
};

export function suggestionsFor(personaId: string): string[] {
  return SUGGESTIONS[personaId] ?? SUGGESTIONS.assistant ?? [];
}
