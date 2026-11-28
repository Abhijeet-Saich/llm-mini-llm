"""
Score the blind comparison after you've filled it in.

1. In results/blind_compare.md, change each "Better: A / B / tie" line to
   "Better: A", "Better: B" or "Better: tie".
2. Run from the mini-llm/ root:
       python -m scripts.score_blind_compare
   (or --md / --key to point at other files)

Prints, for each prompt, which setting you preferred, then the totals.
Lines still reading "A / B / tie" are counted as unanswered.
"""

import argparse
import json
import re
import sys
from collections import Counter

HEADING = re.compile(r"^##\s+(\d+)\.\s*(.*)$")
BETTER = re.compile(r"^\W*better\W*:\W*(.*?)\W*$", re.IGNORECASE)


def parse_md(text):
    """Return {number: (prompt, answer)}, answer = "A" | "B" | "tie" | None
    (unanswered) | "?<text>" (unreadable)."""
    found, current = {}, None
    for line in text.splitlines():
        heading = HEADING.match(line.strip())
        if heading:
            current = int(heading.group(1))
            found[current] = (heading.group(2).strip(), None)
            continue
        better = BETTER.match(line.strip())
        if better and current is not None:
            raw = better.group(1).strip()
            value = raw.lower().replace("*", "").strip()
            if value in ("a", "b"):
                answer = value.upper()
            elif value in ("tie", "t", "same", "equal"):
                answer = "tie"
            elif value in ("", "a / b / tie", "a/b/tie"):
                answer = None
            else:
                answer = "?" + raw
            found[current] = (found[current][0], answer)
    return found


def score(answers, key):
    """Returns (rows, totals). rows: (number, prompt, verdict) where verdict is a
    setting name, "tie", "unanswered" or "unreadable: ..."."""
    rows, totals = [], Counter()
    for number in sorted(answers):
        prompt, answer = answers[number]
        sides = key.get(str(number))
        if sides is None:
            raise ValueError(f"prompt {number} is not in the key file")
        if answer in ("A", "B"):
            verdict = sides[answer]
        elif answer == "tie":
            verdict = "tie"
        elif answer is None:
            verdict = "unanswered"
        else:
            verdict = f"unreadable: {answer[1:]!r}"
        totals["unreadable" if verdict.startswith("unreadable") else verdict] += 1
        rows.append((number, prompt, verdict))
    missing = set(key) - {str(n) for n in answers}
    if missing:
        raise ValueError(f"prompts {sorted(missing, key=int)} are in the key but not in the file")
    return rows, totals


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--md", default="results/blind_compare.md")
    p.add_argument("--key", default="results/blind_compare_key.json")
    args = p.parse_args(argv)

    with open(args.md) as f:
        answers = parse_md(f.read())
    with open(args.key) as f:
        key = json.load(f)
    rows, totals = score(answers, key)

    width = max(len(prompt) for _, prompt, _ in rows)
    for number, prompt, verdict in rows:
        print(f"{number:2d}. {prompt:<{width}}  ->  {verdict}")
    settings = sorted({side for sides in key.values() for side in sides.values()})
    print("\ntotals:")
    for name in [*settings, "tie", "unanswered", "unreadable"]:
        if totals[name] or name in settings or name == "tie":
            print(f"  {name:14s} {totals[name]}")
    if totals["unanswered"] or totals["unreadable"]:
        print("\n(fill in or fix the remaining 'Better:' lines and run again)", file=sys.stderr)


if __name__ == "__main__":
    main()
