"""Replay the CoT fallback rule on paired, archived MATH-500 predictions."""
import json
from collections import Counter
from pathlib import Path


RESULTS = Path(__file__).resolve().parents[1] / "outputs/eval_results"


def load_predictions(filename):
    rows = json.loads((RESULTS / filename).read_bytes())["predictions"]
    indexed = {row["id"]: row for row in rows}
    if len(indexed) != len(rows) or len(rows) != 500:
        raise ValueError(f"Expected 500 unique predictions in {filename}")
    return indexed


def main():
    cot = load_predictions("grpo_improved_80steps_math500_20261130_174748.json")
    tir = load_predictions("grpo_improved_tir_math500.json")
    if cot.keys() != tir.keys():
        raise ValueError("Prediction files contain different question IDs")

    outcomes = Counter()
    routed = correct = 0
    for question_id, text in cot.items():
        tool = tir[question_id]
        fallback = text["finish_reason"] == "length" or not (text["pred_answer"] or "").strip()
        chosen = tool if fallback else text
        routed += int(fallback)
        correct += int(chosen["is_correct"])
        outcomes[text["is_correct"], tool["is_correct"]] += 1

    total = len(cot)
    coverage = total - outcomes[False, False]
    print(f"CoT / TIR correct: {sum(x['is_correct'] for x in cot.values())} / "
          f"{sum(x['is_correct'] for x in tir.values())}")
    print(f"Fallbacks: {routed}/{total}; router: {correct}/{total} ({correct / total:.2%})")
    print(f"Only CoT: {outcomes[True, False]}; only TIR: {outcomes[False, True]}")
    print(f"Oracle union: {coverage}/{total} ({coverage / total:.2%})")


if __name__ == "__main__":
    main()
