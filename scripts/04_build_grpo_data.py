import json
import random
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec

# 复用 SFT 阶段的题干归一化和基线评测的标准答案提取器
spec = spec_from_file_location("sft_data", Path(__file__).with_name("03_build_sft_data.py"))
sft_data = module_from_spec(spec)
spec.loader.exec_module(sft_data)
extract_boxed_answer = sft_data.extract_boxed_answer
normalize_problem_text = sft_data.normalize_problem_text


def estimate_difficulty_score(item: dict) -> float:
    """用来源、解答长度和数学符号估算难度。"""
    score = 0.0
    source = item.get("source", "").lower()
    prob = item["problem"]
    sol = item["solution"]
    if any(tag in source for tag in ["olympiad", "aime", "amc", "math", "cn_k12"]):
        score += 3.0
    if 600 <= len(sol) <= 3500:
        score += 2.0
    elif len(sol) > 3500:
        score += 1.0
    if len(prob) > 150:
        score += 1.0
    hard_tokens = [r"\sum", r"\prod", r"\int", r"\binom", r"\equiv", r"\pmod",
                   r"\sin", r"\cos", r"\log", "matrix"]
    combined = (prob + sol).lower()
    return score + sum(0.5 for token in hard_tokens if token in combined)


def build_grpo_dataset():
    rng = random.Random(42)
    data_dir = Path(__file__).resolve().parent.parent / "data"
    with (data_dir / "raw/math500.jsonl").open(encoding="utf-8") as f:
        excluded = {normalize_problem_text(json.loads(line)["problem"]) for line in f}
    with (data_dir / "raw/numina_math_30k.jsonl").open(encoding="utf-8") as f:
        all_items = [json.loads(line) for line in f]
    excluded.update(normalize_problem_text(x["problem"]) for x in all_items[:20000])
    rl_pool = all_items[20000:30000]
    print(f"预留 RL 候选池: {len(rl_pool)} 条")

    candidates = []
    for item in rl_pool:
        prob = item["problem"].strip()
        sol = item["solution"].strip()
        fingerprint = normalize_problem_text(prob)
        if fingerprint in excluded:
            continue
        gt = extract_boxed_answer(sol)
        if not gt or len(gt) > 60 or len(sol) < 300:
            continue
        excluded.add(fingerprint)
        candidates.append({
            "id": item["id"],
            "source": item.get("source", "unknown"),
            "problem": prob,
            "ground_truth": gt,
            "difficulty_score": estimate_difficulty_score(item),
        })

    candidates.sort(key=lambda x: x["difficulty_score"], reverse=True)
    selected_3k = rng.sample(candidates[:5000], 3000)
    out_path = data_dir / "processed/grpo_3k.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(selected_3k, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"有效候选: {len(candidates)} | 最终选取: {len(selected_3k)} -> {out_path}")
    print(f"平均难度评分: {sum(x['difficulty_score'] for x in selected_3k) / len(selected_3k):.2f}")
    print(f"字段: {list(selected_3k[0])}")


if __name__ == "__main__":
    build_grpo_dataset()
