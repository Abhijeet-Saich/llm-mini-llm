"""The blind-comparison scorer, on SYNTHETIC files only (never the real results)."""

import json

import pytest

from scripts.score_blind_compare import main, parse_md, score

MD = """# Blind comparison

## 1. First prompt?

**A**

> reply one

**B**

> reply two

Better: A

---

## 2. Second prompt?

Better: b

---

## 3. Third prompt?

**Better:** tie

---

## 4. Fourth prompt?

Better: A / B / tie

---

## 5. Fifth prompt?

Better: maybe
"""

KEY = {
    "1": {"A": "none", "B": "int8-keephead"},
    "2": {"A": "none", "B": "int8-keephead"},
    "3": {"A": "int8-keephead", "B": "none"},
    "4": {"A": "none", "B": "int8-keephead"},
    "5": {"A": "int8-keephead", "B": "none"},
}


def test_parse_md_reads_every_answer_form():
    answers = parse_md(MD)
    assert answers[1] == ("First prompt?", "A")
    assert answers[2] == ("Second prompt?", "B")
    assert answers[3] == ("Third prompt?", "tie")
    assert answers[4] == ("Fourth prompt?", None)          # left as the template
    assert answers[5][1] == "?maybe"                        # unreadable


def test_score_maps_letters_through_the_key():
    rows, totals = score(parse_md(MD), KEY)
    verdicts = {n: v for n, _, v in rows}
    assert verdicts[1] == "none"
    assert verdicts[2] == "int8-keephead"
    assert verdicts[3] == "tie"
    assert verdicts[4] == "unanswered"
    assert verdicts[5].startswith("unreadable")
    assert totals["none"] == 1 and totals["int8-keephead"] == 1 and totals["tie"] == 1


def test_a_b_swap_is_respected():
    # Same letter "A", different key order -> different setting.
    md = "## 1. Q\n\nBetter: A\n\n## 2. Q\n\nBetter: A\n"
    key = {"1": {"A": "none", "B": "int8-keephead"}, "2": {"A": "int8-keephead", "B": "none"}}
    _, totals = score(parse_md(md), key)
    assert totals["none"] == 1 and totals["int8-keephead"] == 1


def test_mismatched_files_are_an_error():
    with pytest.raises(ValueError, match="not in the key"):
        score(parse_md("## 9. Q\n\nBetter: A\n"), KEY)
    with pytest.raises(ValueError, match="in the key but not in the file"):
        score(parse_md("## 1. Q\n\nBetter: A\n"), KEY)


def test_command_line_on_temp_files(tmp_path, capsys):
    md, key = tmp_path / "blind.md", tmp_path / "key.json"
    md.write_text(MD)
    key.write_text(json.dumps(KEY))
    main(["--md", str(md), "--key", str(key)])
    out = capsys.readouterr().out
    assert " 1. First prompt?" in out and "->  none" in out
    assert "totals:" in out
    assert "int8-keephead  1" in out and "none           1" in out and "tie            1" in out
    assert "unanswered     1" in out
