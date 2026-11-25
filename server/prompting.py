"""
Building the model's input for one reply.

    [pinned prefix]  system message + the persona's example exchanges
    [history]        the most recent real messages, oldest dropped first
    <|assistant_start|>   -> the model writes from here

The model only sees block_size tokens, and the reply needs room too. When it
doesn't fit, whole user+assistant exchanges are dropped from the OLD end of the
history. The pinned prefix and the newest user message are never dropped.
"""

from minillm.chat_format import render_for_reply


def pinned_prefix(persona, custom_system=None):
    """The messages that start every prompt for this persona."""
    messages = [{"role": "system", "content": custom_system or persona.system}]
    for user, assistant in persona.examples:
        messages.append({"role": "user", "content": user})
        messages.append({"role": "assistant", "content": assistant})
    return messages


def recent_history(history, max_messages):
    """The last max_messages messages, starting with a user message, and with
    consecutive same-role messages reduced to the latest one, so turns alternate."""
    msgs = [m for m in history if m["role"] in ("user", "assistant")]
    msgs = msgs[-max_messages:] if max_messages > 0 else msgs[-1:]
    while msgs and msgs[0]["role"] != "user":
        msgs = msgs[1:]
    clean = []
    for m in msgs:
        if clean and clean[-1]["role"] == m["role"]:
            clean[-1] = m
        else:
            clean.append(m)
    return clean


def drop_oldest_exchange(history):
    """Remove the oldest user message and the assistant reply(ies) after it."""
    i = 1
    while i < len(history) and history[i]["role"] != "user":
        i += 1
    return history[i:]


def build_prompt(tok, persona, custom_system, history, max_new_tokens, block_size,
                 max_history_messages=8):
    """history: the conversation's messages, oldest first, ending with the newest
    user message. Returns (ids, stats)."""
    prefix = pinned_prefix(persona, custom_system)
    hist = recent_history(history, max_history_messages)
    if not hist or hist[-1]["role"] != "user":
        raise ValueError("history must end with a user message")

    dropped = len([m for m in history if m["role"] in ("user", "assistant")]) - len(hist)
    ids = render_for_reply(tok, prefix + hist)
    while len(ids) + max_new_tokens > block_size and len(hist) > 1:
        shorter = drop_oldest_exchange(hist)
        dropped += len(hist) - len(shorter)
        hist = shorter
        ids = render_for_reply(tok, prefix + hist)

    # The history on its own, minus its <|bos|>: what it adds to the prefix.
    history_tokens = len(render_for_reply(tok, hist)) - 1
    stats = {
        "prefix_tokens": len(ids) - history_tokens,
        "history_tokens": history_tokens,
        "total_tokens": len(ids),
        "history_messages": len(hist),
        "dropped_messages": dropped,
        "fits": len(ids) + max_new_tokens <= block_size,
    }
    return ids, stats


def prefix_token_count(tok, persona, custom_system=None):
    """Tokens the pinned prefix costs on every turn (measured with an empty user
    message after it, since the system text is attached to a user message)."""
    ids = render_for_reply(tok, pinned_prefix(persona, custom_system) + [{"role": "user", "content": ""}])
    return len(ids)
