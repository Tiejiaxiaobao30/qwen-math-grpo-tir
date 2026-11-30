import csv
import json
import argparse
from pathlib import Path
from collections import Counter


def analyze_badcases(eval_json_path: str, output_csv_path: str, top_k_for_manual: int = 60):
    eval_path = Path(eval_json_path)
    assert eval_path.exists(), f"❌ 找不到评测结果文件: {eval_path}"

    with open(eval_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    predictions = data["predictions"]
    wrong_cases = [p for p in predictions if not p["is_correct"]]

    print("=" * 60)
    print(f"📊 基线模型评测归因报告 | 总题数: {len(predictions)} | 错题数: {len(wrong_cases)}")
    print(f"🏆 基线准确率 (Score_Base): {data['overall_accuracy']}%")
    print("=" * 60)

    # 1. 自动统计维度：截断与格式异常（Error Type A 初步定位）
    truncated_cases = [p for p in wrong_cases if p["finish_reason"] == "length"]
    no_boxed_cases = [
        p for p in wrong_cases if p["finish_reason"] != "length" and not p["pred_answer"]
    ]
    print(f"\n🔍 [自动化诊断] 格式与长度问题:")
    print(f"  - 触及 max_tokens 截断 (finish_reason='length'): {len(truncated_cases)} 题 ({len(truncated_cases)/len(wrong_cases)*100:.1f}% of 错题)")
    print(f"  - 未被截断但未提取出 \\boxed{{}}: {len(no_boxed_cases)} 题 ({len(no_boxed_cases)/len(wrong_cases)*100:.1f}% of 错题)")

    # 2. 自动统计维度：各学科错题分布
    subj_counter = Counter(p["subject"] for p in wrong_cases)
    print(f"\n📚 [自动化诊断] 错题学科分布 Top:")
    for subj, cnt in subj_counter.most_common():
        print(f"  - {subj:<25}: {cnt} 题 (占总错题 {cnt/len(wrong_cases)*100:.1f}%)")

    # 3. 导出错题 CSV 供人工标注前 60 题
    out_csv = Path(output_csv_path)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    # 优先把未截断的错题排在前面方便看逻辑错误，同时保留截断题标记
    sorted_wrong = sorted(wrong_cases, key=lambda x: (x["finish_reason"] == "length", x["id"]))

    fieldnames = [
        "manual_mark_priority",
        "id",
        "subject",
        "level",
        "finish_reason",
        "output_tokens",
        "error_type_manual",  # 请在 Excel 中填写: A(截断/格式) / B(算术符号失误) / C(知识点盲区)
        "notes_manual",       # 备注具体错因
        "problem",
        "ground_truth",
        "pred_answer",
        "model_response",
    ]

    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, item in enumerate(sorted_wrong, 1):
            # 自动预填明显的截断类错误，减轻人工标注负担
            auto_hint = "A" if (item["finish_reason"] == "length" or not item["pred_answer"]) else ""
            writer.writerow({
                "manual_mark_priority": f"TOP_{idx}" if idx <= top_k_for_manual else "EXTRA",
                "id": item["id"],
                "subject": item["subject"],
                "level": item["level"],
                "finish_reason": item["finish_reason"],
                "output_tokens": item["output_tokens"],
                "error_type_manual": auto_hint,
                "notes_manual": "自动标记: 长度截断或缺失boxed" if auto_hint == "A" else "",
                "problem": item["problem"],
                "ground_truth": item["ground_truth"],
                "pred_answer": item["pred_answer"],
                "model_response": item["model_response"],
            })

    print(f"\n✅ 错题明细已导出至: {out_csv}")
    print(f"👉 下一步：用 Excel / WPS 打开该 CSV，重点人工阅读前 {top_k_for_manual} 道错题，补全 'error_type_manual' 列（A/B/C）！")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MATH-500 错题自动分析与人工标注表导出")
    parser.add_argument("--input", type=str, default="outputs/eval_results/base_math500.json", help="评测结果 JSON 路径")
    parser.add_argument("--output", type=str, default="data/badcases/badcase_report.csv", help="输出 CSV 路径")
    args = parser.parse_args()
    analyze_badcases(args.input, args.output)
