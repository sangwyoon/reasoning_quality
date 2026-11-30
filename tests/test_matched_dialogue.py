"""Matched-dialogue controls: Wikipedia passage selection and the runner (no network)."""
import hashlib
import json
import math
from types import SimpleNamespace as NS

import pytest

import controls
import run_matched_dialogue as M
import wiki_passages as W
from runner_stubs import client as fake_client, response, serve_token_ids, token_id_response


def write_corpus(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


CORPUS_ROWS = [
    {"id": "1", "title": "Short", "text": "one two three"},
    {"id": "2", "title": "River", "text": " ".join(f"river{i}" for i in range(50))},
    {"id": "3", "title": "Mountain", "text": " ".join(f"mount{i}" for i in range(60))},
    {"id": "4", "title": "Lake", "text": "\n\n".join(f"lake{i}" for i in range(40))},
    {"id": "5", "title": "City", "text": " ".join(f"city{i}" for i in range(80))},
]


@pytest.fixture
def corpus(tmp_path):
    return W.load_corpus(write_corpus(tmp_path / "wiki.jsonl", CORPUS_ROWS))


# ---- corpus ----------------------------------------------------------------------------------

def test_corpus_hash_is_the_file_byte_hash(tmp_path):
    path = write_corpus(tmp_path / "wiki.jsonl", CORPUS_ROWS)
    loaded = W.load_corpus(path)
    assert loaded.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert len(loaded.passages) == len(CORPUS_ROWS)
    assert loaded.passages[1].n_words == 50


@pytest.mark.parametrize("bad", [
    {"title": "t", "text": "x"},                      # missing id
    {"id": "9", "title": "t"},                        # missing text
    {"id": "9", "title": "t", "text": "   "},         # empty text
    {"id": 9, "title": "t", "text": "x"},             # non-string id
])
def test_corpus_rejects_malformed_rows(tmp_path, bad):
    with pytest.raises(ValueError):
        W.load_corpus(write_corpus(tmp_path / "wiki.jsonl", CORPUS_ROWS + [bad]))


def test_corpus_rejects_duplicate_ids(tmp_path):
    with pytest.raises(ValueError, match="duplicate"):
        W.load_corpus(write_corpus(tmp_path / "wiki.jsonl", CORPUS_ROWS + [CORPUS_ROWS[0]]))


def test_corpus_rejects_empty_file(tmp_path):
    (tmp_path / "e.jsonl").write_text("")
    with pytest.raises(ValueError):
        W.load_corpus(tmp_path / "e.jsonl")


# ---- selection -------------------------------------------------------------------------------

def test_passage_has_exactly_the_requested_word_count(corpus):
    sel = W.select_passage(corpus, seed=0, question_id="q1", n_words=37)
    assert controls.count_tokens(sel.text) == 37
    assert sel.n_words == 37
    source = next(p for p in corpus.passages if p.id == sel.passage_id)
    assert sel.text.split() == source.text.split()[:37]
    assert sel.text_sha256 == hashlib.sha256(sel.text.encode()).hexdigest()
    assert sel.corpus_sha256 == corpus.sha256


def test_selection_is_deterministic_and_ignores_too_short_passages(corpus):
    a = W.select_passage(corpus, 0, "q1", 30)
    assert a == W.select_passage(corpus, 0, "q1", 30)
    assert a.passage_id != "1"
    with pytest.raises(W.NoEligiblePassage):
        W.select_passage(corpus, 0, "q1", 81)


def test_same_question_keeps_its_passage_while_it_is_long_enough(corpus):
    """Ranking is by (seed, question id, passage id) only, so a different trace length keeps the
    passage whenever it is still eligible (e.g. the same question across checkpoints)."""
    first = W.select_passage(corpus, 0, "q1", 5)
    for n in range(5, 41):
        assert W.select_passage(corpus, 0, "q1", n).passage_id == first.passage_id


def test_selection_varies_with_seed_and_question(corpus):
    picks = {W.select_passage(corpus, s, q, 10).passage_id for s in range(10) for q in ("a", "b", "c")}
    assert len(picks) > 1


def test_zero_words_gives_empty_text(corpus):
    assert W.select_passage(corpus, 0, "q", 0).text == ""


# ---- items and messages ----------------------------------------------------------------------

def mcq_item(**kw):
    item = {"question_id": "gpqa_0", "benchmark": "gpqa", "model": "m", "family": "F", "scale_b": 1.0,
            "subtask": "Physics", "prompt": "COT PROMPT", "direct_prompt": "DIRECT PROMPT",
            "followup": "Now answer with only a single letter (A, B, C, or D). The answer is",
            "labels": ["A", "B", "C", "D"], "ground_truth": "B",
            "reasoning": "Step 1: the force is large. Step 2: so it accelerates."}
    item.update(kw)
    return item


def open_item(**kw):
    item = {"question_id": "math_t_0", "benchmark": "math_t", "model": "m", "family": "F", "scale_b": 1.0,
            "subtask": "Algebra", "prompt": "SOLVE STEP BY STEP", "direct_prompt": "ANSWER ONLY",
            "followup": "Now state ONLY the final answer", "ground_truth": "7",
            "reasoning": "Step 1: add three and four. Step 2: done."}
    item.update(kw)
    return item


def test_condition_messages_hold_prompt_and_followup_fixed(corpus):
    item = mcq_item()
    msgs, sel = M.condition_messages(item, corpus, seed=0, placeholder="")
    n = controls.count_tokens(item["reasoning"])
    for name in ("own", "empty", "neutral"):
        assert [m["role"] for m in msgs[name]] == ["user", "assistant", "user"]
        assert msgs[name][0]["content"] == item["prompt"]
        assert msgs[name][2]["content"] == item["followup"]
    assert msgs["own"][1]["content"] == item["reasoning"]
    assert msgs["empty"][1]["content"] == ""
    assert controls.count_tokens(msgs["neutral"][1]["content"]) == n
    assert msgs["neutral"][1]["content"] == sel.text
    assert msgs["direct"] == [{"role": "user", "content": item["direct_prompt"]}]
    assert set(msgs) == {"own", "empty", "neutral", "direct"}


def test_existing_filler_and_shuffled_baselines_are_optional(corpus):
    item = mcq_item()
    msgs, _ = M.condition_messages(item, corpus, 0, "", extra=("filler", "shuffled"))
    n = controls.count_tokens(item["reasoning"])
    assert controls.count_tokens(msgs["filler"][1]["content"]) == n
    assert sorted(msgs["shuffled"][1]["content"].split()) == sorted(item["reasoning"].split())
    assert msgs["filler"][0]["content"] == item["prompt"] and msgs["filler"][2]["content"] == item["followup"]


def test_items_need_the_fields_of_prepare_paper_items():
    with pytest.raises(ValueError, match="direct_prompt"):
        M.validate_item({k: v for k, v in mcq_item().items() if k != "direct_prompt"}, "m")
    with pytest.raises(ValueError, match="followup"):
        M.validate_item({k: v for k, v in open_item().items() if k != "followup"}, "m")


def test_item_trace_must_come_from_the_scored_checkpoint():
    with pytest.raises(ValueError, match="own trace"):
        M.validate_item(mcq_item(model="other"), "m")
    M.validate_item(mcq_item(), "m")


# ---- MCQ scoring -----------------------------------------------------------------------------

LOGP = {"own": math.log(.8), "empty": math.log(.4), "neutral": math.log(.3), "direct": math.log(.5)}


def mcq_client(by_condition, calls):
    """Answers the single-token label call; the gold label B gets the condition's probability."""
    def create(**kw):
        calls.append(kw)
        msgs = kw["messages"]
        if len(msgs) == 1:
            p = by_condition["direct"]
        else:
            assistant = msgs[1]["content"]
            p = (by_condition["own"] if assistant.startswith("Step 1")
                 else by_condition["empty"] if assistant == "" else by_condition["neutral"])
        rest = (1 - p) / 3
        return response("B", tokens=(("B", p), ("A", rest), ("C", rest), ("D", rest)))
    return NS(chat=NS(completions=NS(create=create)))


def test_mcq_logp_and_contrasts(corpus):
    probs = {k: math.exp(v) for k, v in LOGP.items()}
    calls = []
    rec = M.process_item(mcq_client(probs, calls), "m", mcq_item(), corpus, seed=0,
                         top_logprobs=200, placeholder="", vocab_size=1000)
    assert rec["error"] is None and rec["task"] == "mcq"
    for name, lp in LOGP.items():
        assert rec["conditions"][name]["logp_gold"] == pytest.approx(lp)
    c = rec["contrasts"]
    assert c["own_minus_direct"] == pytest.approx(LOGP["own"] - LOGP["direct"])
    assert c["own_minus_empty"] == pytest.approx(LOGP["own"] - LOGP["empty"])
    assert c["own_minus_neutral"] == pytest.approx(LOGP["own"] - LOGP["neutral"])
    assert c["empty_minus_direct"] == pytest.approx(LOGP["empty"] - LOGP["direct"])
    assert all(call["max_tokens"] == 1 and call["temperature"] == 0 for call in calls)
    neutral = rec["neutral_passage"]
    assert neutral["corpus_sha256"] == corpus.sha256 and neutral["passage_id"]
    assert neutral["n_words"] == rec["n_trace_words"]
    for key in ("family", "scale_b", "subtask", "benchmark", "model"):
        assert rec[key] == mcq_item()[key]


def test_failed_condition_nulls_only_its_contrasts(corpus):
    probs = {k: math.exp(v) for k, v in LOGP.items()}
    inner = mcq_client(probs, [])

    def create(**kw):
        if kw["messages"][1:] and kw["messages"][1]["content"] == "":
            raise ConnectionError("boom")
        return inner.chat.completions.create(**kw)
    rec = M.process_item(NS(chat=NS(completions=NS(create=create))), "m", mcq_item(), corpus,
                         0, 200, "", 1000)
    assert rec["conditions"]["empty"]["error"]
    assert rec["contrasts"]["own_minus_empty"] is None and rec["contrasts"]["empty_minus_direct"] is None
    assert rec["contrasts"]["own_minus_direct"] is not None
    assert rec["error"] and rec["error_kind"] is None  # retryable


# ---- open-ended scoring ----------------------------------------------------------------------

def test_open_ended_gold_is_teacher_forced_by_token_id(monkeypatch, corpus):
    serve_token_ids(monkeypatch, gold_ids=(7, 8), prompt_ids=(1, 2))
    forced = []

    def tf(**kw):
        forced.append(kw)
        return token_id_response(((7, .5), (8, .25)))
    client = fake_client(lambda **kw: pytest.fail("chat endpoint used for open-ended scoring"), tf)
    rec = M.process_item(client, "m", open_item(), corpus, 0, 200, "", 1000)
    assert rec["error"] is None and rec["task"] == "open"
    # 4 conditions x 2 gold tokens, each a token-id prompt with return_tokens_as_token_ids.
    assert len(forced) == 8
    assert all(kw["extra_body"] == {"return_tokens_as_token_ids": True} for kw in forced)
    assert [kw["prompt"] for kw in forced[:2]] == [[1, 2], [1, 2, 7]]
    own = rec["conditions"]["own"]
    assert own["logp_gold"] == pytest.approx((math.log(.5) + math.log(.25)) / 2)
    assert own["logp_gold_sum"] == pytest.approx(math.log(.5) + math.log(.25))
    assert own["n_gold_tokens"] == 2 and own["gold_covered"] == [True, True]
    assert rec["contrasts"]["own_minus_direct"] == pytest.approx(0.0)


def test_open_ended_uses_llm_client_teacher_force_gold(monkeypatch, corpus):
    seen = []

    def fake_tf(client, model, messages, gold, top_logprobs, vocab_size, thinking_model=False):
        seen.append((model, messages, gold, top_logprobs, vocab_size, thinking_model))
        return [("token_id:7", {"token_id:7": .5}, .5)]
    monkeypatch.setattr(M.llm_client, "teacher_force_gold", fake_tf)
    rec = M.process_item(object(), "m", open_item(), corpus, 0, 200, "", 1000, thinking_model=True)
    assert rec["error"] is None
    assert {s[2] for s in seen} == {"7"} and all(s[5] is True for s in seen)
    assert any(len(s[1]) == 1 for s in seen)  # direct


# ---- main ------------------------------------------------------------------------------------

@pytest.fixture
def run_main(monkeypatch, tmp_path):
    import llm_client
    monkeypatch.setattr(llm_client, "create_client", lambda *a: "CLIENT")
    monkeypatch.setattr(llm_client, "check_reasoning_support", lambda *a, **k: None)
    seen = {}

    def fake_run(client, model, items, corpus, out_path, **kw):
        seen.update(items=items, corpus=corpus, kw=kw)
        with open(out_path, "a") as f:
            f.write(json.dumps({"question_id": "gpqa_0", "error": None}) + "\n")
        return []
    monkeypatch.setattr(M, "run", fake_run)
    items = tmp_path / "items.jsonl"
    items.write_text(json.dumps(mcq_item()) + "\n")
    corpus_path = write_corpus(tmp_path / "wiki.jsonl", CORPUS_ROWS)

    def call(*extra, items_path=items, corpus_file=corpus_path):
        M.main(["--items", str(items_path), "--model", "m", "--out", str(tmp_path / "o.jsonl"),
                "--vocab_size", "1000", "--wiki_corpus", str(corpus_file), *extra])
    return NS(call=call, seen=seen, tmp=tmp_path, corpus=corpus_path)


def test_main_records_corpus_hash_and_conditions(run_main):
    run_main.call()
    config = json.loads((run_main.tmp / "o.jsonl.provenance" / "run_config.json").read_text())
    assert config["wiki_corpus_sha256"] == hashlib.sha256(run_main.corpus.read_bytes()).hexdigest()
    assert config["conditions"] == ["own", "empty", "neutral", "direct"]
    assert config["teacher_forcing"] == "token_ids"


def test_main_resume_refuses_another_corpus(run_main):
    run_main.call()
    other = write_corpus(run_main.tmp / "wiki2.jsonl", CORPUS_ROWS[1:])
    with pytest.raises(SystemExit):
        run_main.call(corpus_file=other)


def test_main_refuses_before_any_call_when_no_passage_is_long_enough(run_main):
    long_item = mcq_item(reasoning=" ".join(["w"] * 200))
    path = run_main.tmp / "long.jsonl"
    path.write_text(json.dumps(long_item) + "\n")
    with pytest.raises(SystemExit):
        run_main.call(items_path=path)
    assert "items" not in run_main.seen


def test_main_refuses_foreign_traces(run_main):
    path = run_main.tmp / "foreign.jsonl"
    path.write_text(json.dumps(mcq_item(model="other")) + "\n")
    with pytest.raises(SystemExit):
        run_main.call(items_path=path)


def test_main_extra_conditions(run_main):
    run_main.call("--extra_conditions", "filler", "shuffled")
    config = json.loads((run_main.tmp / "o.jsonl.provenance" / "run_config.json").read_text())
    assert config["conditions"] == ["own", "empty", "neutral", "direct", "filler", "shuffled"]
    assert run_main.seen["kw"]["extra"] == ("filler", "shuffled")


def test_run_appends_records_and_resumes(tmp_path, corpus):
    probs = {k: math.exp(v) for k, v in LOGP.items()}
    calls = []
    out = tmp_path / "o.jsonl"
    client = mcq_client(probs, calls)
    M.run(client, "m", [mcq_item()], corpus, out, seed=0, vocab_size=1000)
    n = len(calls)
    M.run(client, "m", [mcq_item()], corpus, out, seed=0, vocab_size=1000)
    assert len(calls) == n  # completed item not re-run
    assert len(out.read_text().strip().split("\n")) == 1


# ---- items built by prepare_paper_items -------------------------------------------------------

@pytest.mark.parametrize("benchmark,runner,task", [
    ("gpqa", "run_kl_mask10_gpqa", "mcq"), ("gpqa", "run_gpqa", "mcq"),
    ("math_t", "run_math_test", "open"), ("math_t", "run_math_qwen3", "open")])
def test_prepared_items_feed_the_runner_with_the_source_runner_prompts(benchmark, runner, task, corpus):
    import importlib
    import test_prepare_paper_items as T
    import prepare_paper_items as P
    row = next(r for b, s, r in T.CASES if b == benchmark)
    rows, records, kwargs = T._build_case(benchmark, runner, row)
    items, report = P.prepare_items(benchmark, rows, records, **kwargs)
    assert report["complete"]
    item = items[0]
    M.validate_item(item, "test/checkpoint")
    assert M.task_of(item) == task
    source = importlib.import_module(runner)
    msgs, _ = M.condition_messages(item, corpus, 0, "")
    assert msgs["own"][2]["content"] == source.ANSWER_FOLLOWUP == msgs["neutral"][2]["content"]
    assert msgs["empty"][0]["content"] == item["prompt"]
    assert measures_prompt_sha(item["prompt"]) == item["prompt_sha256"]


def measures_prompt_sha(text):
    import measures
    return measures.prompt_sha256(text)
