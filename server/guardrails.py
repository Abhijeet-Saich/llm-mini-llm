"""
Guardrails slot: every message goes through a guard before (check_input) and
after (check_output) generation. For now the only guard is AllowAll; a real
safety classifier plugs in here later with the same two methods.
"""

from dataclasses import dataclass
from typing import Protocol


@dataclass
class Verdict:
    safe: bool
    category: str = ""     # e.g. "violence" when unsafe; empty when safe


class Guard(Protocol):
    name: str

    def check_input(self, messages: list[dict]) -> Verdict: ...

    def check_output(self, text: str) -> Verdict: ...


class AllowAll:
    """Lets everything through. Placeholder until the classifier exists."""

    name = "none"

    def check_input(self, messages):
        return Verdict(safe=True)

    def check_output(self, text):
        return Verdict(safe=True)


def load_guard() -> Guard:
    return AllowAll()
