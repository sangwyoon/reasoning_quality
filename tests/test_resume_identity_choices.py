"""Resume refusals, per-record judge model, source hashing scope and choice duplicates."""
import json
import math
import subprocess
from types import SimpleNamespace as NS

import pytest

import measures as M


# ---- multiple-choice duplicates -----------------------------------------------------------------

def _items(pairs):
    return [NS(token=t, logprob=math.log(p)) for t, p in pairs]


def test_duplicate_text_that_is_not_a_label_is_accepted_with_full_mass():
    items = _items([("A", .5), ("B", .2), ("\n", .05), ("\n", .05), ("�", .01), ("�", .01)])
    dist, info = M.choice_distribution(items, ["A", "B"], 1000)
    assert dist == pytest.approx({"A": .5 / .7, "B": .2 / .7})
    assert info["topk_mass"] == pytest.approx(.82)
    assert info["tail_mass"] == pytest.approx(.18)
    assert info["topk_count"] == 6


@pytest.mark.parametrize("token", ["A", " A", "A."])
def test_duplicate_text_that_maps_to_a_label_is_rejected(token):
    items = _items([("A", .3), ("B", .2), (token, .1), (token, .1)])
    with pytest.raises(M.MeasureError, match="duplicate returned token text") as info:
        M.choice_distribution(items, ["A", "B"], 1000)
    assert info.value.kind == M.KIND_DUPLICATE_TOKEN_TEXT


def test_duplicate_text_absent_from_the_label_set_does_not_block_missing_label_fill():
    items = _items([("A", .5), ("x", .1), ("x", .1)])
    dist, info = M.choice_distribution(items, ["A", "B"], 10)
    fill = (1 - .7) / (10 - 3)
    assert dist["B"] == pytest.approx(fill / (.5 + fill))
    assert info["n_missing"] == 1


# ---- resume refusals ----------------------------------------------------------------------------

BASE = dict(model="m", dataset="d", seed=42, thinking_model=False, judge_model="judge-a",
            editor_model="editor-a", sentence_rate=0.1, top_logprobs=200, vocab_size=1000)


def _with_results(tmp_path, **fields):
    M.write_run_config(tmp_path / "abl.jsonl", **{**BASE, **fields})
    (tmp_path / "abl.jsonl").write_text('{"question_id": "q"}\n')


@pytest.mark.parametrize("key,value", [("judge_model", "judge-b"), ("thinking_model", True),
                                       ("editor_model", "editor-b"), ("seed", 7),
                                       ("sentence_rate", 0.2)])
def test_resume_refuses_changed_protocol_settings(tmp_path, key, value):
    _with_results(tmp_path)
    with pytest.raises(ValueError, match=key):
        M.write_run_config(tmp_path / "abl.jsonl", **{**BASE, key: value})


def test_resume_allows_unchanged_settings_and_keys_absent_from_old_configs(tmp_path):
    _with_results(tmp_path)
    M.write_run_config(tmp_path / "abl.jsonl", **BASE)
    config = tmp_path / "run_config.json"
    recorded = json.loads(config.read_text())
    del recorded["judge_model"]
    config.write_text(json.dumps(recorded))
    M.write_run_config(tmp_path / "abl.jsonl", **{**BASE, "judge_model": "judge-b"})


def test_resume_refuses_open_ended_results_without_token_id_teacher_forcing(tmp_path):
    _with_results(tmp_path)
    with pytest.raises(ValueError, match="teacher_forcing"):
        M.write_run_config(tmp_path / "abl.jsonl", **BASE, teacher_forcing=M.TEACHER_FORCING)


def test_teacher_forcing_key_is_recorded_and_resumable(tmp_path):
    assert M.TEACHER_FORCING == "token_ids"
    M.write_run_config(tmp_path / "abl.jsonl", **BASE, teacher_forcing=M.TEACHER_FORCING)
    (tmp_path / "abl.jsonl").write_text('{"question_id": "q"}\n')
    M.write_run_config(tmp_path / "abl.jsonl", **BASE, teacher_forcing=M.TEACHER_FORCING)
    assert json.loads((tmp_path / "run_config.json").read_text())["teacher_forcing"] == "token_ids"


def test_sentence_ablation_record_stores_judge_model(tmp_path, monkeypatch):
    import run_sentence_ablation_all as R
    monkeypatch.setattr(R, "_compute_item", lambda *a: {"question_id": "q", "error": None})
    record = R.process_item(None, None, {"question_id": "q"}, {}, tmp_path / "a.jsonl", 0, "ed")
    assert record["judge_model"] == R.JUDGE_MODEL
    assert json.loads((tmp_path / "a.jsonl").read_text())["judge_model"] == R.JUDGE_MODEL


@pytest.mark.parametrize("dataset,expected", [("math_t", "token_ids"), ("gpqa", None)])
def test_sentence_ablation_config_marks_open_ended_teacher_forcing(monkeypatch, tmp_path, dataset,
                                                                    expected):
    import run_sentence_ablation_all as R
    seen = {}

    def stop(path, **fields):
        seen.update(fields)
        raise SystemExit
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(R.measures, "write_run_config", stop)
    monkeypatch.setattr(R, "PROVIDER", "vllm")
    monkeypatch.setattr(R, "load_cot_map", lambda path: {})
    monkeypatch.setitem(R.DATASETS[dataset], "load", lambda: [])
    cfg = R.DATASETS[dataset]
    cot = tmp_path / "results" / cfg["cot_dir"].format(tag=R.make_model_tag(R.MODEL)) / cfg["cot_file"]
    cot.parent.mkdir(parents=True)
    cot.write_text("")
    with pytest.raises(SystemExit):
        R.run(None, dataset, NS(draw=0, editor_model="ed"))
    assert seen.get("teacher_forcing") == expected


# ---- source identity ----------------------------------------------------------------------------

def _git(root, *args):
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


def test_source_identity_ignores_gitignored_files(tmp_path, monkeypatch):
    _git(tmp_path, "init", "-q")
    (tmp_path / ".gitignore").write_text("venv/\nlogs/\ndata/*.txt\n")
    (tmp_path / "measures.py").write_text("x = 1\n")
    (tmp_path / "untracked_tool.py").write_text("y = 1\n")
    monkeypatch.setattr(M, "__file__", str(tmp_path / "measures.py"))
    first = M.source_identity()
    for ignored in ("venv/lib/site.py", "logs/run.txt", "data/cache.txt"):
        (tmp_path / ignored).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / ignored).write_text("noise\n")
    second = M.source_identity()
    assert second["source_sha256"] == first["source_sha256"]
    assert second["source_file_count"] == first["source_file_count"] == 2
    (tmp_path / "untracked_tool.py").write_text("y = 2\n")
    assert M.source_identity()["source_sha256"] != first["source_sha256"]


def test_source_identity_outside_git_falls_back_and_skips_environment_dirs(tmp_path, monkeypatch):
    (tmp_path / "measures.py").write_text("x = 1\n")
    monkeypatch.setattr(M, "__file__", str(tmp_path / "measures.py"))
    monkeypatch.setattr(M, "_git_source_files", lambda root: None)
    first = M.source_identity()
    (tmp_path / "venv").mkdir()
    (tmp_path / "venv" / "site.py").write_text("noise\n")
    assert M.source_identity()["source_sha256"] == first["source_sha256"]
    assert first["source_file_count"] == 1
