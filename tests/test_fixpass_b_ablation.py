"""Fix-pass B: sentence-ablation record fields and summary, duplicate CoT records, and the
CoT/direct runner's top-k handling (fake clients, no network)."""
import json
from types import SimpleNamespace

import pytest

import measures
from runner_stubs import client, response
from test_sentence_ablation import MC_ROW, _editor, _run

@pytest.fixture(autouse=True)
def vocabulary(monkeypatch):
    import run_sentence_ablation_all as R
    monkeypatch.setattr(R, 'VOCAB_SIZE', 1000)


ONE_SENTENCE = "Only one fact holds."
VARIANTS = ("del", "mask", "para", "neg")


# ---- 2. ablation record fields and summary -------------------------------------------------------

def test_ablation_record_carries_edit_fraction_and_delete_empties_trace(tmp_path):
    _, rec, _, _ = _run(tmp_path, cot={"reasoning": ONE_SENTENCE, "ground_truth": "A"})
    assert rec["error"] is None
    assert rec["n_sentences"] == 1 and rec["edit_fraction"] == 1.0
    assert rec["delete_empties_trace"] is True
    _, rec, _, _ = _run(tmp_path, cot={"reasoning": "A. B. C. D. E. F. G. H. I. J. K.",
                                        "ground_truth": "A"})
    assert rec["delete_empties_trace"] is False and 0 < rec["edit_fraction"] < 1


def _record(js_del, empties):
    rec = {"question_id": "q", "error": None, "delete_empties_trace": empties,
           "kl_oh_orig": 0.1, "is_correct_orig": True}
    for v in VARIANTS:
        rec.update({f"js_{v}": 0.5, f"kl_oh_{v}": 0.1, f"is_correct_{v}": True})
    rec["js_del"] = js_del
    return rec


def test_summary_retains_delete_emptied_draws_and_reports_count(tmp_path, capsys):
    import run_sentence_ablation_all as R
    out = tmp_path / "abl.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in (_record(0.1, False), _record(0.9, True))))
    R.print_summary("gpqa", out)
    text = capsys.readouterr().out
    del_line = next(line for line in text.splitlines() if line.strip().startswith("del"))
    assert "JS=0.5000" in del_line
    assert "delete emptied the trace: 1" in text
    assert "mask" in text and "JS=0.5000" in text


def test_summary_old_records_without_flag_are_all_used(tmp_path, capsys):
    import run_sentence_ablation_all as R
    out = tmp_path / "abl.jsonl"
    old = _record(0.3, False)
    del old["delete_empties_trace"]
    out.write_text(json.dumps(old) + "\n")
    R.print_summary("gpqa", out)
    assert "JS=0.3000" in capsys.readouterr().out


# ---- 7. conflicting duplicate CoT records ------------------------------------------------------

def _lines(*records):
    return "".join(json.dumps(r) + "\n" for r in records)


def test_cot_record_helper_rules():
    import cot_records
    cot_map = {}
    first = {"question_id": "q1", "reasoning": "same", "error": None}
    cot_records.add_cot_record(cot_map, first)
    cot_records.add_cot_record(cot_map, dict(first))  # identical duplicate is fine
    cot_records.add_cot_record(cot_map, {"question_id": "q1", "reasoning": "", "error": "boom"})
    # A later error record must never replace an earlier successful trace.
    assert cot_map["q1"]["error"] is None and cot_map["q1"]["reasoning"] == "same"
    # An error record is replaced by a later success (normal resume order).
    cot_records.add_cot_record(cot_map, {"question_id": "q3", "reasoning": "", "error": "boom"})
    cot_records.add_cot_record(cot_map, {"question_id": "q3", "reasoning": "ok", "error": None})
    assert cot_map["q3"]["error"] is None
    with pytest.raises(ValueError, match="q2"):
        cot_records.add_cot_record(cot_map, {"question_id": "q2", "reasoning": "a", "error": None})
        cot_records.add_cot_record(cot_map, {"question_id": "q2", "reasoning": "b", "error": None})


def test_ablation_cot_map_rejects_conflicting_duplicates(tmp_path):
    import run_sentence_ablation_all as R
    good = tmp_path / "ok.jsonl"
    good.write_text(_lines({"question_id": "q1", "reasoning": "x", "error": None},
                           {"question_id": "q1", "reasoning": "x", "error": None}))
    assert R.load_cot_map(good)["q1"]["reasoning"] == "x"
    bad = tmp_path / "bad.jsonl"
    bad.write_text(_lines({"question_id": "gpqa_7", "reasoning": "x", "error": None},
                          {"question_id": "gpqa_7", "reasoning": "y", "error": None}))
    with pytest.raises(ValueError, match="gpqa_7"):
        R.load_cot_map(bad)


def test_js_cot_direct_cot_map_rejects_conflicting_duplicates(tmp_path, monkeypatch):
    import run_js_cot_direct as J
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "results" / "exp1_cot_math_t_tag" / "math_test.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(_lines({"question_id": "math_t_3", "reasoning": "x", "error": None},
                           {"question_id": "math_t_3", "reasoning": "y", "error": None}))
    with pytest.raises(ValueError, match="math_t_3"):
        J.load_cot_results("tag")


def test_paraphrase_gpqa_cot_map_rejects_conflicting_duplicates(tmp_path):
    import run_paraphrase_gpqa as P
    (tmp_path / "a.jsonl").write_text(_lines({"question_id": "gpqa_9", "reasoning": "x", "error": None}))
    (tmp_path / "b.jsonl").write_text(_lines({"question_id": "gpqa_9", "reasoning": "y", "error": None}))
    with pytest.raises(ValueError, match="gpqa_9"):
        P.load_cot_results(tmp_path)


# ---- 8. js_cot_direct uses measures.topk_distribution -------------------------------------------

def test_js_cot_direct_rejects_duplicate_token_text(monkeypatch):
    import run_js_cot_direct as J
    monkeypatch.setattr(J, "VOCAB_SIZE", 1000)
    top = [SimpleNamespace(token="a", logprob=-1.0), SimpleNamespace(token="a", logprob=-2.0)]
    with pytest.raises(measures.MeasureError) as caught:
        J.extract_distribution([SimpleNamespace(top_logprobs=top)])
    assert measures.error_kind(caught.value) == measures.KIND_DUPLICATE_TOKEN_TEXT
    ok = [SimpleNamespace(token="a", logprob=-1.0), SimpleNamespace(token="b", logprob=-2.0)]
    dist, mass = J.extract_distribution([SimpleNamespace(top_logprobs=ok)])
    assert dist == measures.topk_distribution(ok, 1000)[0] and mass == pytest.approx(
        measures.topk_distribution(ok, 1000)[1])


# ---- 11. protect_latex has no effect, so it must not tag the output directory ----------------------

def test_paraphrase_gpqa_has_no_nolatex_output_tag():
    import inspect
    import run_paraphrase_gpqa as P
    assert "_nolatex" not in inspect.getsource(P.run_paraphrase_experiment)


def test_unused_paraphrase_helpers_are_gone_or_marked_disabled():
    import paraphrase
    assert not hasattr(paraphrase, "strip_final_answer")
    for name in ("RuleBasedParaphraser", "LLMParaphraser", "select_steps_to_paraphrase"):
        assert "isabled" in getattr(paraphrase, name).__doc__
    assert "last 40%" not in open(paraphrase.__file__).read()
