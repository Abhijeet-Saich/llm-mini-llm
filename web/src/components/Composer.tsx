import { useEffect, useRef } from "react";

interface Props {
  value: string;
  onChange: (value: string) => void;
  onSend: () => void;
  onStop: () => void;
  streaming: boolean;
  disabled: boolean;
  /** Why the box is disabled, shown as its placeholder. */
  disabledReason?: string;
}

export function Composer({ value, onChange, onSend, onStop, streaming, disabled, disabledReason }: Props) {
  const box = useRef<HTMLTextAreaElement>(null);

  // Grow with the text, up to a limit (then scroll).
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 200)}px`;
  }, [value]);

  const canSend = !disabled && !streaming && value.trim().length > 0;

  return (
    <form
      className="composer"
      onSubmit={(e) => {
        e.preventDefault();
        if (streaming) onStop();
        else if (canSend) onSend();
      }}
    >
      <label htmlFor="composer-input" className="visually-hidden">Message</label>
      <textarea
        id="composer-input"
        ref={box}
        rows={1}
        value={value}
        disabled={disabled}
        placeholder={disabled ? (disabledReason ?? "Pick or start a chat first") : "Message (Enter to send, Shift+Enter for a new line)"}
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={(e) => {
          // Enter sends; Shift+Enter is a newline; never send mid-IME composition.
          if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
            e.preventDefault();
            if (canSend) onSend();
          }
        }}
      />
      {streaming ? (
        <button type="submit" className="button danger send">■ Stop</button>
      ) : (
        <button type="submit" className="button primary send" disabled={!canSend}>Send</button>
      )}
    </form>
  );
}
