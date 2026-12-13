"""Score RULER predictions into results.csv: one row per task, one column per run.

The 11 FastKV tasks use RULER's string_match_all and make up the "average" row. qa_1 and
qa_2, when their folders exist, use RULER's string_match_part and come after the average.
A run without a task scores -1 there and averages over the tasks it has. A folder with
qa runs only gets just the qa rows.
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import string_match_all, string_match_part

TASKS = ["niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1",
         "niah_multikey_2", "niah_multikey_3", "niah_multiquery",
         "niah_multivalue", "cwe", "fwe", "vt"]
QA_TASKS = ["qa_1", "qa_2"]


def score_file(path, metric):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return metric([r["pred"] for r in rows], [r["answers"] for r in rows]), len(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", type=str, required=True, help="folder to score, e.g. results/32768")
    p.add_argument("--methods", type=str, default="",
                   help="comma-separated run names (default: every run in --results_dir)")
    args = p.parse_args()

    present = lambda t: os.path.isdir(os.path.join(args.results_dir, t))
    main_tasks = TASKS if any(map(present, TASKS)) else []       # a folder of qa runs only
    qa = [t for t in QA_TASKS if present(t)]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()] or sorted({
        f[:-5] for t in main_tasks + qa if present(t)
        for f in os.listdir(os.path.join(args.results_dir, t))
        if f.endswith(".json") and f != "metrics.json"})

    def table(tasks, metric):
        rows = []
        for t in tasks:
            row = [t]
            for m in methods:
                path = os.path.join(args.results_dir, t, f"{m}.json")
                if os.path.exists(path):
                    s, n = score_file(path, metric)
                    counts[(m, t)] = n
                    row.append(s)
                else:
                    row.append(-1)
            rows.append(row)
        return rows

    counts = {}
    main_rows = table(main_tasks, string_match_all)
    avg = ["average"]
    for j in range(len(methods)):
        s = [r[j + 1] for r in main_rows if r[j + 1] != -1]
        avg.append(round(sum(s) / len(s), 2) if s else -1)
    results = [["dataset"] + methods] + main_rows + ([avg] if main_rows else []) + table(qa, string_match_part)

    with open(os.path.join(args.results_dir, "results.csv"), "w") as fp:
        csv.writer(fp).writerows(results)

    w = max(len(t) for t in TASKS) + 2
    for row in results:
        print(f"{str(row[0]):<{w}}" + "".join(f"{str(c):>14}" for c in row[1:]))

    # a file with fewer questions than the rest is a run still writing or a stale file
    usual = Counter(counts.values()).most_common(1)[0][0] if counts else 0
    for (m, t), n in sorted(counts.items()):
        if n != usual:
            print(f"warning: {m} / {t} has {n} questions, the others have {usual}")
    for j, m in enumerate(methods):
        missing = [r[0] for r in main_rows if r[j + 1] == -1]
        if missing and len(missing) < len(TASKS):
            print(f"warning: {m} has no {', '.join(missing)}; its average covers {len(TASKS) - len(missing)} tasks")


if __name__ == "__main__":
    main()
