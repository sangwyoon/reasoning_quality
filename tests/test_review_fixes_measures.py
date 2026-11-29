"""Review fixes in measures.py: vocab mapping, resume guard, error text/kind, futures, judge cache."""
import json
from concurrent.futures import ThreadPoolExecutor

import pytest

import measures


@pytest.mark.parametrize("model", ["mistralai/Ministral-3-3B-Instruct-2512",
                                   "mistralai/Mistral-Nemo-Instruct-2407"])
def test_mistral_family_with_known_vocab(model):
    assert measures.resolve_vocab_size(model) == 131072


@pytest.mark.parametrize("model", ["mistralai/Mistral-7B-Instruct-v0.3",
                                   "mistralai/Mixtral-8x7B-Instruct-v0.1"])
def test_other_mistral_models_need_flag(model):
    with pytest.raises(ValueError, match="--vocab_size"):
        measures.resolve_vocab_size(model)
    assert measures.resolve_vocab_size(model, 32768) == 32768


@pytest.mark.parametrize("value", [True, False])
def test_bool_vocab_size_rejected(value):
    with pytest.raises(ValueError):
        measures.resolve_vocab_size("acme/unknown", value)


def _results(directory, config):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "x.jsonl").write_text('{"question_id": "a"}\n')
    (directory / "run_config.json").write_text(json.dumps(config))


@pytest.mark.parametrize("key,old,new", [("top_logprobs", 20, 200), ("vocab_size", 10, 11)])
def test_write_run_config_refuses_changed_value_when_results_exist(tmp_path, key, old, new):
    base = {"mask_ratio": 0.1, "n_probes": 1, "top_logprobs": 20, "vocab_size": 10}
    _results(tmp_path, base)
    with pytest.raises(ValueError, match=key):
        measures.write_run_config(tmp_path, **{**base, key: new})
    assert json.loads((tmp_path / "run_config.json").read_text())[key] == old


def test_write_run_config_allows_other_mask_ratio_for_reused_phases(tmp_path):
    base = {"mask_ratio": 0.1, "n_probes": 1, "top_logprobs": 20, "vocab_size": 10}
    _results(tmp_path, base)
    measures.write_run_config(tmp_path, **{**base, "mask_ratio": 0.2})


def test_check_mask_ratio_still_refuses_other_ratio(tmp_path):
    _results(tmp_path, {"mask_ratio": 0.1, "n_probes": 1})
    with pytest.raises(ValueError, match="mask_ratio"):
        measures.check_mask_ratio(tmp_path, 0.2)
    with pytest.raises(ValueError, match="n_probes"):
        measures.check_mask_ratio(tmp_path, 0.1, 2)


def test_write_run_config_overwrites_when_no_results_or_same_values(tmp_path):
    base = {"mask_ratio": 0.1, "n_probes": 1, "top_logprobs": 20, "vocab_size": 10}
    tmp_path.joinpath("run_config.json").write_text(json.dumps(base))
    measures.write_run_config(tmp_path, **{**base, "top_logprobs": 5})
    _results(tmp_path, base)
    measures.write_run_config(tmp_path, **base)


def test_check_mask_ratio_compares_top_logprobs_and_vocab_size(tmp_path):
    _results(tmp_path, {"mask_ratio": 0.1, "n_probes": 1, "top_logprobs": 20, "vocab_size": 10})
    measures.check_mask_ratio(tmp_path, 0.1, 1, top_logprobs=20, vocab_size=10)
    with pytest.raises(ValueError, match="top_logprobs"):
        measures.check_mask_ratio(tmp_path, 0.1, 1, top_logprobs=200)
    with pytest.raises(ValueError, match="vocab_size"):
        measures.check_mask_ratio(tmp_path, 0.1, 1, vocab_size=11)


def test_describe_exception_keeps_empty_messages():
    assert measures.describe_exception(KeyError()) == "KeyError"
    assert measures.describe_exception(ValueError("boom")) == "ValueError: boom"
    assert measures.describe_exception(RuntimeError("")) == "RuntimeError"


def test_zero_reference_probability_carries_error_kind():
    with pytest.raises(ValueError, match="reference probability must be positive") as info:
        measures.kl_onehot_choice({"A": 0.0, "B": 1.0}, "A")
    assert measures.error_kind(info.value) == "zero_tail_mass"


def test_duplicate_token_text_carries_error_kind():
    items = [("A", -1.0), ("A", -2.0)]
    with pytest.raises(ValueError, match="duplicate returned token text") as info:
        measures.topk_distribution(items, 100)
    assert measures.error_kind(info.value) == "duplicate_token_text"


def test_error_kind_none_for_other_errors():
    assert measures.error_kind(ValueError("x")) is None


def test_drain_futures_logs_and_returns_failures(capsys):
    def work(n):
        if n == 1:
            raise KeyError()
        return n

    seen = []
    with ThreadPoolExecutor(2) as ex:
        futures = {ex.submit(work, n): f"item_{n}" for n in range(3)}
        failures = measures.drain_futures(futures, "t", on_error=lambda i, e: seen.append((i, e)))
    assert failures == [("item_1", "KeyError")]
    assert seen[0][0] == "item_1" and isinstance(seen[0][1], KeyError)
    assert "item_1" in capsys.readouterr().err


def test_exit_on_failures_is_nonzero_only_with_failures(capsys):
    measures.exit_on_failures([])
    with pytest.raises(SystemExit) as info:
        measures.exit_on_failures([("a", "KeyError")])
    assert info.value.code == 1
    assert "1 item" in capsys.readouterr().err


def test_openai_judge_builds_one_client(monkeypatch):
    import sys
    from types import SimpleNamespace
    built = []

    def make_client():
        built.append(1)
        create = lambda **kw: SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content="yes"))])
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=make_client))
    judge = measures.openai_judge("m")
    assert judge("1", "1") and judge("2", "2")
    assert len(built) == 1


def test_error_kind_follows_cause_chain():
    try:
        try:
            measures.kl_onehot_choice({"A": 0.0}, "A")
        except ValueError as inner:
            raise RuntimeError("teacher_force failed") from inner
    except RuntimeError as outer:
        assert measures.error_kind(outer) == "zero_tail_mass"


def test_legacy_config_without_top_logprobs_is_not_a_mismatch(tmp_path):
    _results(tmp_path, {"mask_ratio": 0.1})
    measures.write_run_config(tmp_path, mask_ratio=0.1, top_logprobs=200, vocab_size=10)


def test_answer_failure_message_includes_cause():
    assert measures.answer_failure_message("sm") == "answer distribution failed for condition 'sm'"
    assert measures.answer_failure_message("sm", KeyError()).endswith(": KeyError")


def test_openai_judge_single_flight_under_threads(monkeypatch):
    import sys
    import time
    from types import SimpleNamespace
    built = []

    def make_client():
        built.append(1)
        time.sleep(0.05)  # widen the race window
        create = lambda **kw: SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content="yes"))])
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=make_client))
    judge = measures.openai_judge("m")
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: judge("1", "1"), range(8)))
    assert all(results) and len(built) == 1


@pytest.mark.parametrize("record,expected", [
    ({"error": None}, True),
    ({"error": "x", "error_kind": "zero_tail_mass"}, True),
    ({"error": "x", "error_kind": "duplicate_token_text"}, True),
    ({"error": "x", "error_kind": "invalid_reference_probability"}, False),
    ({"error": "x", "error_kind": None}, False),
    ({"error": "x"}, False),
])
def test_is_completed_record(record, expected):
    assert measures.is_completed_record(record) is expected


def test_is_final_error_requires_an_error():
    assert not measures.is_final_error({"error": None, "error_kind": "zero_tail_mass"})


def test_gold_outside_label_set_is_retryable_not_zero_tail_mass():
    with pytest.raises(measures.MeasureError) as info:
        measures.kl_onehot_choice({"A": 1.0}, "Z")  # gold outside the label set
    assert info.value.kind == "gold_outside_label_set"
    assert info.value.kind not in measures.FINAL_ERROR_KINDS
    record = {"error": "x", "error_kind": info.value.kind}
    assert not measures.is_final_error(record) and not measures.is_completed_record(record)


def test_label_present_with_zero_probability_is_zero_tail_mass():
    with pytest.raises(measures.MeasureError) as info:
        measures.kl_onehot_choice({"A": 0.0, "B": 1.0}, "A")
    assert info.value.kind == "zero_tail_mass"


def _raise_inside_handler(suppress=False, chain=False):
    try:
        raise measures.MeasureError("zero", "zero_tail_mass")
    except measures.MeasureError as inner:
        if suppress:
            raise ConnectionError("network") from None
        if chain:
            raise RuntimeError("wrapped") from inner
        raise ConnectionError("network")


def test_error_kind_follows_cause_then_unsuppressed_context_only():
    for kwargs, expected in (({}, "zero_tail_mass"), ({"suppress": True}, None),
                             ({"chain": True}, "zero_tail_mass")):
        with pytest.raises(Exception) as info:
            _raise_inside_handler(**kwargs)
        got = measures.error_kind(info.value)
        assert got == expected, kwargs


def test_connection_error_raised_from_none_in_measure_error_handler_is_retryable():
    with pytest.raises(ConnectionError) as info:
        _raise_inside_handler(suppress=True)
    assert measures.error_kind(info.value) is None


def test_exit_on_failures_counts_retryable_error_records_of_this_run(tmp_path, capsys):
    path = tmp_path / "out.jsonl"
    path.write_text(json.dumps({"question_id": "old", "error": "boom", "error_kind": None}) + "\n")
    measures.write_run_config(path, model="m", top_logprobs=5, vocab_size=10)
    measures.exit_on_failures([])  # the pre-existing record is not from this run
    measures.write_run_config(path, model="m", top_logprobs=5, vocab_size=10)
    with open(path, "a") as f:
        f.write(json.dumps({"question_id": "a", "error": "boom", "error_kind": None}) + "\n")
        f.write(json.dumps({"question_id": "b", "error": "z", "error_kind": "zero_tail_mass"}) + "\n")
    with pytest.raises(SystemExit) as info:
        measures.exit_on_failures([])
    assert info.value.code == 1
    assert "1 retryable error record" in capsys.readouterr().err


def test_exit_on_failures_ignores_final_errors_only_runs(tmp_path):
    path = tmp_path / "out.jsonl"
    measures.write_run_config(path, model="m", top_logprobs=5, vocab_size=10)
    with open(path, "a") as f:
        f.write(json.dumps({"question_id": "b", "error": "z", "error_kind": "zero_tail_mass"}) + "\n")
        f.writelines(json.dumps({"question_id": f"ok{i}", "error": None}) + "\n" for i in range(99))
    measures.exit_on_failures([])
