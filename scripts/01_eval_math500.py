import argparse
import json
import re
from pathlib import Path
from collections import defaultdict
import sympy
from sympy.parsing.latex import parse_latex


# =====================================================================
# 1. 核心提取器：支持任意层级嵌套大括号的 \boxed{...} 提取
# =====================================================================
def extract_boxed_answer(text: str) -> str:
    if not text:
        return ""
    # 找到最后一个 \boxed{ 的位置（模型通常在最后给出最终答案）
    idx = text.rfind("\\boxed{")
    if idx == -1:
        # 兜底：部分模型可能输出 \boxed 123（无大括号）
        match = re.search(r"\\boxed\s+([^\s$\\]+)", text)
        return match.group(1).strip() if match else ""

    start = idx + len("\\boxed{")
    brace_count = 1
    i = start
    while i < len(text) and brace_count > 0:
        if text[i] == "{":
            brace_count += 1
        elif text[i] == "}":
            brace_count -= 1
        i += 1

    if brace_count == 0:
        return text[start : i - 1].strip()
    return ""


# =====================================================================
# 2. 数学表达式清洗与 SymPy 等价性判分引擎
# =====================================================================
def normalize_latex(expr_str: str) -> str:
    if not expr_str:
        return ""
    s = expr_str.strip()
    # 移除外围常见包装如 \text{...}, \mathrm{...}, $...$
    s = s.replace("$", "").strip()
    s = s.replace(r"\%", "%")
    s = re.sub(r"\\(text|mathrm|mathbf|textbf)\{([^}]*)\}", r"\2", s)
    # 统一分数写法 \dfrac, \tfrac -> \frac
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    # 移除 \left 和 \right
    s = s.replace("\\left", "").replace("\\right", "")
    # 移除单位或末尾句号、逗号
    s = s.rstrip(".,;")
    # 移除千位分隔符逗号（如 1,000 -> 1000），但保留坐标/集合中的逗号
    if re.match(r"^-?\d{1,3}(,\d{3})+(\.\d+)?$", s):
        s = s.replace(",", "")
    # 去除多余空格
    s = re.sub(r"\s+", " ", s).strip()
    return s


def is_math_equal(pred_str: str, gt_str: str) -> bool:
    pred_norm = normalize_latex(pred_str)
    gt_norm = normalize_latex(gt_str)

    if not pred_norm or not gt_norm:
        return False

    # 第一层：归一化字符串直接相等
    if pred_norm == gt_norm or pred_norm.replace(" ", "") == gt_norm.replace(" ", ""):
        return True

    # 第二层：处理等式（如 x = 5 vs 5）
    if "=" in pred_norm and "=" not in gt_norm:
        pred_norm = pred_norm.split("=")[-1].strip()
    elif "=" in gt_norm and "=" not in pred_norm:
        gt_norm = gt_norm.split("=")[-1].strip()
    if pred_norm.replace(" ", "") == gt_norm.replace(" ", ""):
        return True

    # 坐标和区间的分量按顺序判等，保留端点括号的含义。
    def components(expr):
        if expr[0] not in "([" or expr[-1] not in ")]":
            return []
        parts = []
        depth = 0
        start = 1
        for i in range(1, len(expr) - 1):
            char = expr[i]
            if char in "([{":
                depth += 1
            elif char in ")]}":
                depth -= 1
            elif char == "," and depth == 0:
                parts.append(expr[start:i])
                start = i + 1
        return parts + [expr[start:-1]] if parts else []

    pred_coords = components(pred_norm) if pred_norm else []
    gt_coords = components(gt_norm) if gt_norm else []
    if pred_coords or gt_coords:
        return (
            len(pred_coords) == len(gt_coords)
            and pred_norm[0] == gt_norm[0]
            and pred_norm[-1] == gt_norm[-1]
            and all(is_math_equal(p, g) for p, g in zip(pred_coords, gt_coords))
        )

    # 第三层：处理集合/多解（如 1, 2 vs 2, 1）
    if "," in pred_norm and "," in gt_norm and not (
        pred_norm.startswith("(") or pred_norm.startswith("[")
    ):
        pred_parts = sorted([p.strip() for p in pred_norm.split(",")])
        gt_parts = sorted([g.strip() for g in gt_norm.split(",")])
        if len(pred_parts) == len(gt_parts) and all(
            is_math_equal(p, g) for p, g in zip(pred_parts, gt_parts)
        ):
            return True

    # 第四层：SymPy LaTeX 符号等价性验证
    try:
        # 处理百分号（如 50% -> 0.5）
        p_eval = pred_norm[:-1] + "/100" if pred_norm.endswith("%") else pred_norm
        g_eval = gt_norm[:-1] + "/100" if gt_norm.endswith("%") else gt_norm

        sym_pred = parse_latex(p_eval)
        sym_gt = parse_latex(g_eval)

        # 1) 直接化简差值
        diff = sympy.simplify(sym_pred - sym_gt)
        if diff == 0:
            return True

        # 2) 数值近似兜底（针对根式、三角函数、对数等复杂化简）
        if sym_pred.is_number and sym_gt.is_number:
            if abs(complex(sym_pred.evalf()) - complex(sym_gt.evalf())) < 1e-6:
                return True
    except Exception:
        pass

    return False


# =====================================================================
# 3. 阶段 0 验收：本地 CPU 10 组边界用例单元测试
# =====================================================================
def run_unit_tests():
    print("🧪 正在运行阶段 0 判分引擎单元测试（10 组边界用例）...\n")
    test_cases = [
        # (模型完整输出, 标准答案, 期望判分结果, 用例说明)
        ("经过推导，最终结果为 $\\boxed{\\frac{1}{2}}$。", "0.5", True, "嵌套大括号分数 vs 小数"),
        ("化简得 \\boxed{2\\sqrt{3}} 即可。", "\\sqrt{12}", True, "最简二次根式 vs 未化简根式"),
        ("解方程得 \\boxed{x = -4}", "-4", True, "带变量名等式 vs 纯数值"),
        ("面积为 \\boxed{\\dfrac{3\\pi}{4}}", "\\frac{3}{4}\\pi", True, "dfrac 写法与 pi 位置差异"),
        ("共有 \\boxed{1,250} 种方法。", "1250", True, "千位分隔符逗号处理"),
        ("方程的两个根为 \\boxed{3, -1}。", "-1, 3", True, "多解集合顺序无关性"),
        ("概率为 \\boxed{25\\%}。", "\\frac{1}{4}", True, "百分数 vs 分数"),
        ("坐标为 \\boxed{\\left(1, \\frac{1}{2}\\right)}", "(1, 0.5)", True, "left/right 括号修饰清洗"),
        ("计算错误，得出 \\boxed{\\frac{1}{3}}", "0.33", False, "近似小数与精确分数严格区分"),
        ("没有使用 boxed 格式，答案是 42。", "42", False, "未按指令输出 \\boxed{} 判错"),
    ]

    passed = 0
    for idx, (model_out, gt, expected, desc) in enumerate(test_cases, 1):
        extracted = extract_boxed_answer(model_out)
        actual = is_math_equal(extracted, gt)
        status = "✅ PASS" if actual == expected else "❌ FAIL"
        if actual == expected:
            passed += 1
        print(f"[{idx:02d}/10] {status} | {desc}")
        if actual != expected:
            print(f"       提取值: '{extracted}' | 标准答案: '{gt}' | 期望: {expected}, 实际: {actual}")

    print(f"\n📊 单元测试结果: {passed}/{len(test_cases)} 通过 ({passed / len(test_cases) * 100:.1f}%)")
    assert passed == len(test_cases), "❌ 单元测试未达到 100%，请检查依赖或逻辑！"
    print("🎉 恭喜！阶段 0 验收全部通过，评测引擎已准备就绪，随时可以上云！")


# =====================================================================
# 4. 云端 GPU 批量推理与评测主流程（依赖 vLLM）
# =====================================================================
def evaluate_math500(model_path: str, output_file: str, tensor_parallel_size: int = 1, max_tokens: int = 2048, lora_path: str = ""):
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "raw" / "math500.jsonl"
    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(data_path, "r", encoding="utf-8") as f:
        dataset = [json.loads(line) for line in f]

    print(f"🚀 加载分词器与 vLLM 模型: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    llm = LLM(
        model=model_path,
        enable_lora=bool(lora_path),
        tensor_parallel_size=tensor_parallel_size,
        trust_remote_code=True,
        gpu_memory_utilization=0.90,
    )

    # 构造标准 ChatML 推理 Prompt
    prompts = []
    for item in dataset:
        messages = [
            {
                "role": "system",
                "content": "You are a helpful math assistant. Solve the problem step by step and put your final answer within \\boxed{}.",
            },
            {"role": "user", "content": item["problem"]},
        ]
        prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompts.append(prompt_text)

    # Greedy 解码（temperature=0）确保评测结果 100% 可复现
    sampling_params = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    print(f"⚡ 开始批量推理 {len(prompts)} 道 MATH-500 题目 (max_tokens={max_tokens})...")
    adapter = None
    if lora_path:
        from vllm.lora.request import LoRARequest

        adapter = LoRARequest(Path(lora_path).name, 1, str(Path(lora_path).resolve()))
    outputs = llm.generate(prompts, sampling_params, lora_request=adapter)

    correct_count = 0
    subject_stats = defaultdict(lambda: {"total": 0, "correct": 0})
    results = []

    for item, output in zip(dataset, outputs):
        generated_text = output.outputs[0].text
        finish_reason = output.outputs[0].finish_reason  # 'stop' 或 'length'（是否被截断）
        token_len = len(output.outputs[0].token_ids)

        pred_ans = extract_boxed_answer(generated_text)
        correct = is_math_equal(pred_ans, item["answer"])

        if correct:
            correct_count += 1
        subj = item.get("subject", "Unknown")
        subject_stats[subj]["total"] += 1
        if correct:
            subject_stats[subj]["correct"] += 1

        results.append({
            "id": item["id"],
            "subject": subj,
            "level": item.get("level", -1),
            "problem": item["problem"],
            "ground_truth": item["answer"],
            "pred_answer": pred_ans,
            "is_correct": correct,
            "finish_reason": finish_reason,
            "output_tokens": token_len,
            "model_response": generated_text,
        })

    overall_acc = correct_count / len(dataset) * 100
    print("\n" + "=" * 55)
    print(f"🏆 模型 [{model_path}] MATH-500 最终准确率: {overall_acc:.2f}% ({correct_count}/{len(dataset)})")
    print("=" * 55)
    print("📚 各学科细分准确率:")
    for subj, stat in sorted(subject_stats.items()):
        acc = stat["correct"] / stat["total"] * 100
        print(f"  - {subj:<25}: {acc:5.1f}% ({stat['correct']}/{stat['total']})")

    summary = {
        "model_path": model_path,
        "lora_path": lora_path,
        "overall_accuracy": round(overall_acc, 2),
        "correct": correct_count,
        "total": len(dataset),
        "subject_accuracy": {
            k: round(v["correct"] / v["total"] * 100, 2) for k, v in subject_stats.items()
        },
        "predictions": results,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n💾 完整预测明细已保存至: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MATH-500 统一推理与判分引擎")
    parser.add_argument("--test", action="store_true", help="运行本地 CPU 单元测试")
    parser.add_argument("--model_path", type=str, default="", help="模型路径或 HuggingFace/ModelScope ID")
    parser.add_argument("--output_file", type=str, default="outputs/eval_results/eval.json", help="结果输出路径")
    parser.add_argument("--tp", type=int, default=1, help="张量并行卡数 (tensor_parallel_size)")
    parser.add_argument("--max_tokens", type=int, default=2048, help="最大生成 token 数")
    parser.add_argument("--lora_path", default="", help="Path to the trained LoRA adapter")
    args = parser.parse_args()

    if args.test:
        run_unit_tests()
    elif args.model_path:
        evaluate_math500(args.model_path, args.output_file, args.tp, args.max_tokens, args.lora_path)
    else:
        print("请指定 --test 运行本地单元测试，或指定 --model_path 进行云端评测。")
