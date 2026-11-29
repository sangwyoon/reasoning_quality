"""Round 4: currency '$' is not math in split_sentences; 'step 2 above' is not a step header."""
import pytest

import paraphrase as P
import semantic_edits as S


def _stripped(text):
    segments = S.split_sentences(text)
    assert "".join(segments) == text
    return [s.strip() for s in segments]


@pytest.mark.parametrize("text,expected", [
    ("A pen costs $2 here. The bag costs $18 there. Done.",
     ["A pen costs $2 here.", "The bag costs $18 there.", "Done."]),
    ("He paid $5 for it. Then he left.", ["He paid $5 for it.", "Then he left."]),
    ("Prices are $5, $10 and more. Next one.", ["Prices are $5, $10 and more.", "Next one."]),
    ("It costs $2 and $3. Neither is math.", ["It costs $2 and $3.", "Neither is math."]),
    ("It costs $2/$3. Next.", ["It costs $2/$3.", "Next."]),
    ("Pay in $ today. Or in $ later. Done.", ["Pay in $ today.", "Or in $ later.", "Done."]),
    # a '$' span needs its closer on the same line
    ("Cost is $x. Still the first line\nwith y$ here. End.",
     ["Cost is $x.", "Still the first line\nwith y$ here.", "End."]),
])
def test_currency_dollars_do_not_open_math(text, expected):
    assert _stripped(text) == expected


def test_ten_sentence_money_trace_splits_into_ten():
    trace = " ".join(["Item one costs $2 today."] + [f"Fact number {i} holds." for i in range(8)]
                     + ["The total is $18 now."])
    assert len(_stripped(trace)) == 10


@pytest.mark.parametrize("math", [
    "$x = 2. y$", "$x = 2.$", "$a. B$", "$2x. Y$", "$5. A$", "$$x = 2. $$", "$$ a. B $$",
    "\\(x = 2. Y\\)", "\\[x = 2. Y\\]", "$a \\$ b. C$",
])
def test_math_spans_are_not_split(math):
    text = f"We use {math} here. Then stop."
    assert _stripped(text) == [f"We use {math} here.", "Then stop."]


@pytest.mark.parametrize("text,expected", [
    ("Buy $5$ apples. Then go.", ["Buy $5$ apples.", "Then go."]),
    ("Take $2x$ now. Then go.", ["Take $2x$ now.", "Then go."]),
    ("An escaped \\$x. Next y\\$ here.", ["An escaped \\$x.", "Next y\\$ here."]),
    # a closer preceded by a space is not math, and the text stays lossless
    ("Let $x = 2. $ Then $y$ follows. End.", ["Let $x = 2.", "$ Then $y$ follows.", "End."]),
])
def test_dollar_edge_cases(text, expected):
    assert _stripped(text) == expected


@pytest.mark.parametrize("header", [
    "Step {n}: do", "**Step {n}** do", "**Step {n}:** do", "**Step {n}.** do", "### Step {n} do",
    "## **Step {n} - do**", "Step {n}. do", "Step {n}) do", "Step {n}\ndo", "step {n} : do",
    "Step {n}.1: do", "**Step {n}**\r\ndo",
])
def test_legitimate_step_headers_split(header):
    text = header.format(n=1) + "\n" + header.format(n=2)
    name, steps = P.split_reasoning_into_steps(text)
    assert name == "step_header" and len(steps) == 2


@pytest.mark.parametrize("line", [
    "step 2 above shows the claim.", "Step 2 of the proof is used.", "step 2.5 times larger.",
])
def test_prose_mentioning_a_step_is_not_a_header(line):
    text = f"Step 1: a.\nThen recall that\n{line}"
    assert P.split_reasoning_into_steps(text)[0] != "step_header"
