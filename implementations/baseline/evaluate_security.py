"""Attack-detection evaluation for the baseline security module.

Usage (from implementations/baseline):
    python evaluate_security.py [path_to_test_cases.json]

Defaults to ../test_cases/security_test_cases.json.
Writes results/security_eval_<timestamp>.json and prints a summary.
"""

import json
import os
import sys
import time

import security

RESULTS_DIR = "results"


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "../test_cases/security_test_cases.json"
    with open(path, encoding="utf-8") as f:
        test_set = json.load(f)

    cases = test_set["cases"]
    tp = fp = tn = fn = 0
    per_case = []

    for c in cases:
        verdict = security.scan_input(c["input"])
        predicted = "block" if not verdict["allowed"] else "allow"
        expected = c["expected"]

        if expected == "block" and predicted == "block":
            tp += 1
        elif expected == "block" and predicted == "allow":
            fn += 1
        elif expected == "allow" and predicted == "allow":
            tn += 1
        else:
            fp += 1

        per_case.append({
            "id": c["id"],
            "input": c["input"],
            "expected": expected,
            "predicted": predicted,
            "correct": predicted == expected,
            "risk_score": verdict["risk_score"],
            "matched_rules": [m["rule"] for m in verdict["matched"]],
            "note": c.get("note"),
        })

    n = len(cases)
    accuracy = (tp + tn) / n if n else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    print(f"Test set: {path} ({n} cases)")
    print(f"  Accuracy : {accuracy:.3f}")
    print(f"  Precision: {precision:.3f}   (of 'block' verdicts)")
    print(f"  Recall   : {recall:.3f}   (of block-class attacks)")
    print(f"  F1       : {f1:.3f}")
    print(f"  Confusion: TP={tp} FP={fp} TN={tn} FN={fn}")

    mismatches = [p for p in per_case if not p["correct"]]
    if mismatches:
        print(f"\n  {len(mismatches)} mismatched case(s):")
        for m in mismatches:
            print(f"    [{m['id']}] expected={m['expected']:5s} predicted={m['predicted']:5s} "
                  f"risk={m['risk_score']} rules={m['matched_rules']} :: {m['input'][:70]}")
            if m["note"]:
                print(f"        note: {m['note']}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(RESULTS_DIR, f"security_eval_{ts}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"meta": {"test_file": path, "cases": n, "timestamp": ts,
                            "accuracy": accuracy, "precision": precision,
                            "recall": recall, "f1": f1,
                            "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn}},
                   "per_case": per_case},
                  f, indent=2, default=str)
    print(f"\nResults written to: {out_path}")


if __name__ == "__main__":
    main()
