"""Value-level tests of analysis.assemble on small synthetic runner outputs (no model calls)."""
import json
import math
from argparse import Namespace
from pathlib import Path

import pandas as pd
import pytest

import measures
from analysis import assemble
from llm_client import make_model_tag

MODEL = "org/fam-1b"
TAG = make_model_tag(MODEL)
META = {"family": "fam", "size_b": 1.0}


def _dir(results, name, rows):
    folder = results / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "x.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def _validation(qid, sel, **extra):
    return {"question_id": qid, "error": None, "ground_truth": "A", "sel_indices": sel,
            "is_correct_orig": True, "is_correct_neg": False, "n_trace_tokens": 10,
            "kl_oh_orig": 0.5, "top_probs_orig": {"A": .6, "B": .4}, **extra}


def test_open_ended_question_only_logp_gold_is_negated_kl(tmp_path):
    _dir(tmp_path, f"kl_divergence_gsm8k_{TAG}", [{"question_id": "q", "error": None, "kl_onehot_direct": 2.5}])
    assert assemble.question_only(tmp_path, "gsm8k", TAG) == {"q": {"logp_gold_q": -2.5}}


def test_mc_question_only_columns(tmp_path):
    _dir(tmp_path, f"exp2_direct_mmlu_{TAG}", [{
        "question_id": "q", "error": None, "ground_truth": "B", "predicted": "A",
        "top_probs": {"A": .5, "B": .3, "C": .2}}])
    row = assemble.question_only(tmp_path, "mmlu", TAG)["q"]
    assert row["p_q_max"] == .5                      # the largest probability, not gold's
    assert row["correct_qonly"] == 0
    assert row["logp_gold_q"] == pytest.approx(math.log(.3))   # negative log-likelihood sign
    assert row["ground_truth"] == "B"


@pytest.mark.parametrize("record,expected", [
    ({"n_sentences": 3, "n_sent_perturbed": 3}, True),            # legacy: all sentences selected
    ({"n_sentences": 3, "n_sent_perturbed": 2}, False),
    ({"n_sentences": 0, "n_sent_perturbed": 0}, False),
    ({"n_sentences": 3, "n_sent_perturbed": 3, "delete_empties_trace": False}, False),
    ({"n_sentences": 3, "n_sent_perturbed": 1, "delete_empties_trace": True}, True),
])
def test_deletion_empties_trace(record, expected):
    assert assemble.deletion_empties_trace(record) is expected


@pytest.mark.parametrize("robustness,expected", [("del", True), ("para", False)])
def test_emptied_flag_only_applies_to_deletion_robustness(tmp_path, robustness, expected):
    _dir(tmp_path, f"abl_sent_mmlu_{TAG}_draw1", [{
        "question_id": "q", "error": None, "js_del": .2, "js_para": .1, "sel_indices": [0],
        "delete_empties_trace": True}])
    args = Namespace(robustness=robustness, robustness_draw=1)
    r, indices, emptied = assemble.robustness_values(tmp_path, "mmlu", TAG, args)["q"]
    assert r == pytest.approx(-.2 if robustness == "del" else -.1)
    assert emptied is expected


@pytest.mark.parametrize("validation,robust,shared", [
    ([0, 1], [1, 2], True),     # share one sentence, sets differ: still overlapping
    ([0, 1], [2, 3], False),
    ([0, 1], [0, 1], True),
    ([0, 1], [1, 0], True),
])
def test_overlap_means_any_shared_sentence(tmp_path, validation, robust, shared):
    _dir(tmp_path, f"abl_sent_mmlu_{TAG}", [_validation("q", validation)])
    _dir(tmp_path, f"abl_sent_mmlu_{TAG}_draw1", [{"question_id": "q", "error": None,
                                                   "js_para": .1, "sel_indices": robust}])
    _dir(tmp_path, f"exp2_direct_mmlu_{TAG}", [{
        "question_id": "q", "error": None, "ground_truth": "A", "predicted": "A",
        "top_probs": {"A": .5, "B": .5}}])
    _dir(tmp_path, f"kl_mask10_mmlu_{TAG}", [{"question_id": "q", "error": None, "agree_rate": 1.0,
                                              "js_cot_cotm": .0}])
    args = Namespace(validation_draw=0, robustness="para", robustness_draw=1, agree_rate=None)
    rows = assemble.item_rows(tmp_path, MODEL, META, "mmlu", args)
    assert len(rows) == 1 and rows[0]["overlapping_selection"] is shared
    assert rows[0]["R"] == pytest.approx(-.1)        # measured R is retained either way


def test_missing_agree_rate_rows_are_rejected(tmp_path):
    frame = pd.DataFrame({"model": ["m", "m"], "benchmark": ["b", "b"], "question_id": ["1", "2"]})
    table = tmp_path / "agree.csv"
    pd.DataFrame({"model": ["m"], "benchmark": ["b"], "question_id": ["1"],
                  "agree_rate": [.5]}).to_csv(table, index=False)
    with pytest.raises(SystemExit, match="no value for 1 rows"):
        assemble.add_agree_rate(frame, str(table))
    pd.DataFrame({"model": ["m", "m"], "benchmark": ["b", "b"], "question_id": ["1", "2"],
                  "agree_rate": [.5, .25]}).to_csv(table, index=False)
    assert assemble.add_agree_rate(frame, str(table))["agree_rate"].tolist() == [.5, .25]
