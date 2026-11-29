#!/usr/bin/env python3
import argparse, json, glob, os, sys
from collections import OrderedDict

DATASETS = ("gsm8k", "math_t", "omni", "gpqa", "mmlu", "agie", "mmlupro")

UNREADABLE = set()  # (file, line number) of every line that is not a JSON record with a question_id


def uids(path_glob, successful_only=False):
    ids = set()
    for fp in glob.glob(path_glob):
        with open(fp) as handle:
            for number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    if not (successful_only and record.get("error") is not None):
                        ids.add(record["question_id"])
                except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
                    UNREADABLE.add((fp, number))
    return ids

parser = argparse.ArgumentParser(description="List questions missing from ablation / KL outputs.")
parser.add_argument("--base", default="results", help="directory holding the runner outputs")
BASE = parser.parse_args().base

manifest = OrderedDict()
summary = []
skipped = []
cot_dirs = []
max_n = {}
for cot_dir in sorted(glob.glob(f"{BASE}/exp1_cot_*")):
    name = os.path.basename(cot_dir)[len("exp1_cot_"):]
    ds = next((k for k in DATASETS if name.startswith(k + "_")), None)
    if ds is None:
        continue
    n = len(uids(f"{cot_dir}/*.jsonl"))
    cot_dirs.append((cot_dir, name, ds))
    max_n[ds] = max(max_n.get(ds, 0), n)
if not cot_dirs:
    sys.exit(f"no exp1_cot_* outputs found under {BASE!r}")
for cot_dir, name, ds in cot_dirs:
    tag = name[len(ds) + 1:]
    cot_ids = uids(f"{cot_dir}/*.jsonl")
    if len(cot_ids) < max_n[ds] * 0.99:
        # Too little CoT coverage to compare against: listed, not silently dropped.
        skipped.append({"dataset": ds, "tag": tag, "n_cot": len(cot_ids), "max_n_cot": max_n[ds],
                        "reason": "cot_coverage_below_99pct"})
        continue
    for phase, dpre in (("abl", "abl_sent"), ("kl", "kl_mask10")):
        d = f"{BASE}/{dpre}_{ds}_{tag}"
        if not os.path.isdir(d):
            # A phase that never ran is not "no exclusions": list it with its reason.
            skipped.append({"dataset": ds, "tag": tag, "phase": phase, "directory": d,
                            "reason": "missing_output_directory"})
            continue
        present = uids(f"{d}/*.jsonl", successful_only=True)
        excluded = sorted(cot_ids - present, key=lambda q: (len(q), q))
        if excluded:
            manifest[f"{phase}/{ds}/{tag}"] = {
                "n_expected": len(cot_ids), "n_present": len(present),
                "excluded": excluded,
            }
            summary.append((phase, ds, tag, len(excluded)))

out = f"{BASE}/excluded_questions.json"
n_combos = len(manifest)
manifest["_skipped_combinations"] = skipped
manifest["_unreadable_lines"] = len(UNREADABLE)
with open(out, "w") as handle:
    json.dump(manifest, handle, ensure_ascii=False, indent=1)
print(f"{out} written: {n_combos} combos with exclusions")
print(f"{len(skipped)} (dataset, model, phase) combinations skipped: CoT coverage below 99% of the dataset "
      "maximum, or the output directory is missing")
for entry in skipped:
    if entry["reason"] == "missing_output_directory":
        print(f"  skipped {entry['dataset']:8s} {entry['tag']:34s} {entry['phase']}: missing output directory")
    else:
        print(f"  skipped {entry['dataset']:8s} {entry['tag']:34s} {entry['n_cot']}/{entry['max_n_cot']} CoT questions")
if UNREADABLE:
    print(f"WARNING: {len(UNREADABLE)} unreadable lines ignored (not JSON or without question_id)", file=sys.stderr)
    print(f"{len(UNREADABLE)} unreadable lines")
for phase, ds, tag, n in sorted(summary, key=lambda x: -x[3])[:15]:
    print(f"  {phase:3s} {ds:8s} {tag:34s} {n} items")
total = sum(n for *_, n in summary)
print(f"Total excluded records: {total}")
