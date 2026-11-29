"""Shared handling of CoT records read from JSONL: one record per question."""


def add_cot_record(cot_map, record):
    """Store ``record`` under its question id (the later record wins, except over a success).

    Two error-free records of one question with different reasoning are ambiguous (which trace was
    measured?) and raise ValueError naming the question; identical duplicates are fine. An error
    record never replaces an earlier error-free record, so a stray later failure cannot discard a
    valid trace; an earlier error record is replaced by a later success (normal resume order).
    """
    qid = record["question_id"]
    old = cot_map.get(qid)
    old_ok = old is not None and old.get("error") is None
    new_ok = record.get("error") is None
    if old_ok and new_ok and old.get("reasoning") != record.get("reasoning"):
        raise ValueError(f"conflicting successful CoT records for question {qid!r}: "
                         "different reasoning; keep a single record per question")
    if old_ok and not new_ok:
        return
    cot_map[qid] = record
