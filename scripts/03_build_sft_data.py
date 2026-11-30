import json
import random
import re
from pathlib import Path
from collections import Counter

# 复用 01_eval_math500.py 中经过验证的嵌套大括号提取器
from importlib.util import spec_from_file_location, module_from_spec

spec = spec_from_file_location(
    "eval_mod", Path(__file__).resolve().parent / "01_eval_math500.py"
)
eval_mod = module_from_spec(spec)
spec.loader.exec_module(eval_mod)
extract_boxed_answer = eval_mod.extract_boxed_answer

SYSTEM_PROMPT = (
    "You are a helpful math assistant. Solve the problem step by step "
    "and put your final answer within \\boxed{}."
)


def normalize_problem_text(text: str) -> str:
    """题干归一化，用于与 MATH-500 进行严格防泄露查重"""
    s = text.lower()
    s = re.sub(r"[^a-z0-9]", "", s)
    return s


def has_repetition_loop(text: str) -> bool:
    """检测解答中是否存在类似基线错题中的死循环复读现象"""
    lines = [line.strip() for line in text.split("\n") if len(line.strip()) > 20]
    if len(lines) < 6:
        return False
    counts = Counter(lines)
    # 任意长句重复出现 >= 3 次即判定为复读脏数据
    return any(cnt >= 3 for cnt in counts.values())


def is_weak_subject(problem: str, solution: str) -> bool:
    """
    基于阶段 1 诊断出的三大短板学科进行定向识别：
    Geometry (48.8%) / Precalculus (51.8%) / Intermediate Algebra (59.8%)
    """
    combined = (problem + " " + solution).lower()
    weak_keywords = [
        # Geometry 几何
        "triangle", "circle", "polygon", "hexagon", "pentagon", "tetrahedron",
        "octahedron", "sphere", "cylinder", "cone", "trapezoid", "parallelogram",
        "perpendicular", "tangent", "inscribed", "circumscribed", "radius",
        "diameter", "angle", "altitude", "centroid", "orthocenter", "area of",
        # Precalculus 三角/向量/复数/矩阵
        "\\sin", "\\cos", "\\tan", "\\arcsin", "\\arccos", "\\arctan",
        "vector", "matrix", "determinant", "complex number", "polar",
        "eigenvalue", "projection", "cross product", "dot product", "radian",
        # Intermediate Algebra 高阶多项式/不等式/级数/对数
        "polynomial", "inequality", "am-gm", "cauchy-schwarz", "logarithm",
        "\\log", "asymptote", "hyperbola", "ellipse", "parabola", "recurrence",
        "infinite series", "functional equation", "conic",
    ]
    return any(kw in combined for kw in weak_keywords)


def to_llamafactory_sharegpt(item: dict) -> dict:
    """转换为 LLaMA-Factory 标准的 ShareGPT 微调格式"""
    return {
        "conversations": [
            {"from": "system", "value": SYSTEM_PROMPT},
            {"from": "human", "value": item["problem"].strip()},
            {"from": "gpt", "value": item["solution"].strip()},
        ],
        "id": item["id"],
        "source": item.get("source", "unknown"),
    }


def build_sft_datasets():
    random.seed(42)
    project_root = Path(__file__).resolve().parent.parent
    raw_numina = project_root / "data" / "raw" / "numina_math_30k.jsonl"
    raw_math500 = project_root / "data" / "raw" / "math500.jsonl"
    processed_dir = project_root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    # 1. 加载 MATH-500 题干集合（用于防泄露查重）
    with open(raw_math500, "r", encoding="utf-8") as f:
        math500_norms = {
            normalize_problem_text(json.loads(line)["problem"]) for line in f
        }
    print(f"🔒 已加载 MATH-500 防泄露指纹库: {len(math500_norms)} 道题")

    # 2. 读取 NuminaMath 前 20,000 条作为 SFT 专属候选池（后 10,000 条严格留给 GRPO）
    with open(raw_numina, "r", encoding="utf-8") as f:
        all_lines = [json.loads(line) for line in f]
    sft_pool = all_lines[:20000]
    print(f"📦 SFT 专属候选池加载完成: {len(sft_pool)} 条 (严格隔离后 10,000 条供阶段 3 RL 使用)")

    # 3. 构建 Dataset A: 随机基线对照组 (sft_random_5k.json)
    random_pool = [
        item for item in sft_pool
        if normalize_problem_text(item["problem"]) not in math500_norms
    ]
    dataset_a_raw = random.sample(random_pool, 5000)
    dataset_a = [to_llamafactory_sharegpt(item) for item in dataset_a_raw]
    out_a = processed_dir / "sft_random_5k.json"

    # 4. 构建 Dataset B: 错因驱动定向治理实验组 (sft_opt_5k.json)
    stats = Counter()
    weak_bucket = []
    general_bucket = []

    for item in sft_pool:
        prob = item["problem"].strip()
        sol = item["solution"].strip()

        # 规则 1: 零泄露过滤
        if normalize_problem_text(prob) in math500_norms:
            stats["drop_leakage"] += 1
            continue

        # 规则 2: 格式净化（必须能提取 boxed 答案）
        ans = extract_boxed_answer(sol)
        if not ans:
            stats["drop_no_boxed"] += 1
            continue

        # 规则 3: 长度与死循环截断治理（治 Error Type A）
        sol_len = len(sol)
        if sol_len < 150:
            stats["drop_too_short"] += 1
            continue
        if sol_len > 3200:
            stats["drop_too_long"] += 1
            continue
        if has_repetition_loop(sol):
            stats["drop_repetition"] += 1
            continue

        stats["valid_total"] += 1
        if is_weak_subject(prob, sol):
            weak_bucket.append(item)
        else:
            general_bucket.append(item)

    # 定向重采样：短板关键词命中组占 40%，其余样本占 60%
    target_total = 5000
    target_weak = int(target_total * 0.40)
    target_general = target_total - target_weak

    assert len(weak_bucket) >= target_weak, f"短板学科可用样本不足: {len(weak_bucket)} < {target_weak}"
    assert len(general_bucket) >= target_general, f"常规学科可用样本不足: {len(general_bucket)} < {target_general}"

    selected_weak = random.sample(weak_bucket, target_weak)
    selected_general = random.sample(general_bucket, target_general)
    dataset_b_raw = selected_weak + selected_general
    random.shuffle(dataset_b_raw)

    dataset_b = [to_llamafactory_sharegpt(item) for item in dataset_b_raw]
    out_b = processed_dir / "sft_opt_5k.json"

    # 5. 阶段 2 本地数据质量验收报告
    print("\n" + "=" * 60)
    print("📊 阶段 2 SFT 数据清洗与配比验收报告")
    print("=" * 60)
    print(f"  - 过滤数据泄露样本: {stats['drop_leakage']} 条")
    print(f"  - 过滤缺失 \\boxed{{}} 脏数据: {stats['drop_no_boxed']} 条")
    print(f"  - 过滤过短 (<150字符) 跳步样本: {stats['drop_too_short']} 条")
    print(f"  - 过滤过长 (>3200字符) 冗余样本: {stats['drop_too_long']} 条")
    print(f"  - 过滤死循环复读脏数据: {stats['drop_repetition']} 条")
    print(f"  - 清洗后高质量可用池: {stats['valid_total']} 条 (短板池 {len(weak_bucket)} | 常规池 {len(general_bucket)})")

    # ShareGPT 消息依次为 system、human、gpt
    problems = [x["conversations"][1]["value"] for x in dataset_b]
    solutions = [x["conversations"][2]["value"] for x in dataset_b]
    b_lengths = [len(solution) for solution in solutions]
    b_boxed_rate = sum(bool(extract_boxed_answer(s)) for s in solutions) / len(solutions) * 100
    b_leak_count = sum(normalize_problem_text(p) in math500_norms for p in problems)

    with open(out_a, "w", encoding="utf-8") as f:
        json.dump(dataset_a, f, ensure_ascii=False, indent=2)
    with open(out_b, "w", encoding="utf-8") as f:
        json.dump(dataset_b, f, ensure_ascii=False, indent=2)

    print(f"\n✅ Dataset A (随机基线) 已保存: {out_a} ({len(dataset_a)} 条)")
    print(f"✅ Dataset B (定向治理) 已保存: {out_b} ({len(dataset_b)} 条)")
    print(f"  ✔ Dataset B 答案提取率: {b_boxed_rate:.1f}% (验收标准: 100%)")
    print(f"  ✔ Dataset B 字符长度均值: {sum(b_lengths)/len(b_lengths):.0f} (范围: {min(b_lengths)} ~ {max(b_lengths)})")
    print(f"  ✔ Dataset B 短板学科占比: {target_weak/target_total*100:.1f}% ({target_weak}/{target_total})")
    print(f"  ✔ Dataset B 与 MATH-500 重合度: {b_leak_count} (验收标准: 0)")


if __name__ == "__main__":
    build_sft_datasets()
