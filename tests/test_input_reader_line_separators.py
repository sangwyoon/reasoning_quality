"""The items manifest reader must split on "\\n" only (U+2028/U+2029/U+0085 can occur in traces)."""
import json

import pytest

import prepare_paper_items as P


@pytest.mark.parametrize("separator", [" ", " ", "\u0085"])
def test_items_reader_keeps_a_record_with_a_unicode_line_separator_intact(tmp_path, separator):
    path = tmp_path / "items.jsonl"
    records = [{"question_id": "q0", "reasoning": f"step one{separator}step two"},
               {"question_id": "q1", "reasoning": "plain"}]
    # ensure_ascii=False writes the separator raw, as the runners' writers did before escaping it.
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    values = P._read_jsonl(str(path))
    assert [v["question_id"] for v in values] == ["q0", "q1"]
    assert values[0]["reasoning"] == f"step one{separator}step two"
