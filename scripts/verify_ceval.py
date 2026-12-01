"""Check the C-Eval result bundle independently of GPU inference."""

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def key(row):
    return row["subject"], row["split"], row["id"]


def main(root):
    sys.path.insert(0, str(root / "scripts"))
    from ceval_methods import OPTIONS, parse_final

    manifest_path = root / "data/manifest.json"
    manifest = load(manifest_path)
    all_questions = set()
    for name, subset in manifest["subsets"].items():
        path = root / "data" / subset["file"]
        items = rows(path)
        check(fingerprint(path) == subset["sha256"], f"{name} hash mismatch")
        check(len(items) == subset["rows"], f"{name} sample count mismatch")
        check(len(set(map(key, items))) == len(items), f"{name} duplicate question ID")
        for row in items:
            identity = "".join(row["question"].split())
            check(identity not in all_questions, f"Repeated question: {key(row)}")
            all_questions.add(identity)
            check(row["answer"] in tuple(OPTIONS), f"Invalid reference: {key(row)}")
    for source in manifest["sources"].values():
        path = root / "data" / source["path"]
        check(fingerprint(path) == source["sha256"], f"Source hash mismatch: {path.name}")

    expected = {"B0": 1, "M1": 1, "C1": 1, "M2": 1, "C2": 1, "M3": 2, "C3": 2, "M4": 4, "C4": 4}
    final_dir = root / "results/formal"
    summary = load(final_dir / "summary.json")
    formal = rows(root / "data/formal.jsonl")
    check(len(formal) == 200 and sorted(Counter(q["subject"] for q in formal).values()) == [40] * 5,
          "Formal sample requirement is not met")
    meta = summary["metadata"]
    check(meta["data_sha256"] == fingerprint(root / "data/formal.jsonl"), "Formal input hash mismatch")
    check(meta["manifest_sha256"] == fingerprint(manifest_path), "Formal manifest hash mismatch")
    check(meta["runner_sha256"] == fingerprint(root / "scripts/run_ceval.py"), "Runner code hash mismatch")
    check(meta["methods_sha256"] == fingerprint(root / "scripts/ceval_methods.py"), "Method code hash mismatch")
    check(meta["examples_sha256"] == fingerprint(root / "data/examples.jsonl"), "Example input hash mismatch")
    pilot_file = root / "results/pilot_final/summary.json"
    check(meta["candidate_from_sha256"] == fingerprint(pilot_file), "Pilot summary hash mismatch")
    pilot = load(pilot_file)
    check(summary["final_candidate"] == pilot["final_candidate"], "Candidate changed after seeing formal scores")
    selected = min(("M1", "M2", "M3", "M4"),
                   key=lambda method: (-pilot["methods"][method]["accuracy"], expected[method], method))
    check(selected == pilot["final_candidate"], "Pilot selection differs from declared rule")
    all_results = {}
    for method, expected_calls in expected.items():
        result = rows(final_dir / f"{method}.jsonl")
        check(len(result) == len(formal), f"{method} missing rows")
        timing = {}
        for row, source in zip(result, formal, strict=True):
            check(all(row[name] == val for name, val in source.items()), f"{method} altered input: {key(row)}")
            calls = row["calls"]
            check(len(calls) == expected_calls, f"{method} unexpected number of calls")
            mapped = []
            for turn, call in enumerate(calls):
                choice = parse_final(call["output"])
                order = call["option_order"]
                offset = turn if method == "M4" and not row["order_sensitive"] else 0
                check(order == OPTIONS[offset:] + OPTIONS[:offset], f"{method} invalid option permutation")
                mapped_choice = order[OPTIONS.index(choice)] if choice is not None else None
                check(call["parsed_answer"] == choice and call["mapped_answer"] == mapped_choice,
                      f"{method} answer extraction mismatch")
                mapped.append(mapped_choice)
                timing[call["batch_id"]] = call["batch_latency_s"]
            prediction = mapped[-1]
            if method in ("M4", "C4"):
                valid = [answer for answer in mapped if answer is not None]
                counts = Counter(valid)
                prediction = max(valid, key=counts.get, default=None)
            check(row["prediction"] == prediction, f"{method} final prediction mismatch")
            check(row["correct"] == (prediction == row["answer"]), f"{method} score mismatch")
            check(row["format_valid"] == (prediction is not None), f"{method} format score mismatch")
        stats = summary["methods"][method]
        check(stats["correct"] == sum(row["correct"] for row in result), f"{method} aggregate score mismatch")
        check(stats["format_valid"] == sum(row["format_valid"] for row in result), f"{method} format count mismatch")
        check(stats["truncated"] == sum(row["truncated"] for row in result), f"{method} truncation count mismatch")
        check(stats["calls"] == len(result) * expected_calls, f"{method} call count mismatch")
        check(math.isclose(stats["total_latency_s"], sum(timing.values())), f"{method} time mismatch")
        all_results[method] = result
    for b0, m3, c3, m4, c4 in zip(*(all_results[m] for m in ("B0", "M3", "C3", "M4", "C4")), strict=True):
        firsts = [row["calls"][0] for row in (b0, m3, c3)]
        check(len({call["prompt"] for call in firsts}) == 1, "Review methods did not share the B0 initial prompt")
        check(len({call["output"] for call in firsts}) == 1, "Review methods did not reproduce initial output")
        check([call["batch_seed"] for call in m4["calls"]] == [call["batch_seed"] for call in c4["calls"]],
              "Vote comparison did not share the seed schedule")
    with (final_dir / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        fields = ["method", "n", "correct", "accuracy", "format_valid", "format_rate", "truncated",
                  "calls", "generate_batches", "total_latency_s", "mean_latency_s", "input_tokens", "output_tokens"]
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for method, stats in summary["methods"].items():
            writer.writerow({"method": method, **stats})
    print("Verified: data checksums, five subjects × 40, 9 methods × 200 rows, 3,400 generated calls, "
          "strict extraction, vote mapping, matched first passes and seeds, and summary metrics.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    main(parser.parse_args().project)
