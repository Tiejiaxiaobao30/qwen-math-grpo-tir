import os

# 【关键】必须在导入 datasets 之前设置国内镜像环境变量
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import json
from pathlib import Path
from tqdm import tqdm
from datasets import load_dataset


def download_and_save_datasets():
    # 定位到 data/raw 目录
    project_root = Path(__file__).resolve().parent.parent
    raw_dir = project_root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------
    # 1. 下载评测集: HuggingFaceH4/MATH-500 (500条)
    # ---------------------------------------------------------
    math500_path = raw_dir / "math500.jsonl"
    print("🚀 [1/2] 正在从镜像站下载 HuggingFaceH4/MATH-500...")
    ds_math500 = load_dataset("HuggingFaceH4/MATH-500", split="test")

    with open(math500_path, "w", encoding="utf-8") as f:
        for idx, item in enumerate(ds_math500):
            record = {
                "id": item.get("unique_id", f"math500_{idx}"),
                "problem": item["problem"],
                "solution": item["solution"],
                "answer": item["answer"],
                "subject": item.get("subject", "Unknown"),
                "level": item.get("level", -1),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"✅ MATH-500 下载完成，共 {len(ds_math500)} 条 -> {math500_path}")

    # ---------------------------------------------------------
    # 2. 流式下载训练集候选池: AI-MO/NuminaMath-CoT (前 30,000 条)
    # ---------------------------------------------------------
    numina_path = raw_dir / "numina_math_30k.jsonl"
    target_count = 30000
    print(f"\n🚀 [2/2] 正在流式下载 AI-MO/NuminaMath-CoT 前 {target_count} 条...")

    # 使用 streaming=True 避免下载全量 86w 数据，大幅节省时间与磁盘空间
    ds_numina_stream = load_dataset("AI-MO/NuminaMath-CoT", split="train", streaming=True)

    saved_count = 0
    with open(numina_path, "w", encoding="utf-8") as f:
        for idx, item in enumerate(tqdm(ds_numina_stream, total=target_count, desc="拉取进度")):
            if saved_count >= target_count:
                break
            record = {
                "id": f"numina_{idx}",
                "source": item.get("source", "Unknown"),
                "problem": item["problem"],
                "solution": item["solution"],
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            saved_count += 1

    print(f"✅ NuminaMath-CoT 候选池下载完成，共 {saved_count} 条 -> {numina_path}")

    # ---------------------------------------------------------
    # 3. 阶段 0 数据完整性自检
    # ---------------------------------------------------------
    print("\n🔍 正在执行数据完整性与字段映射自检...")
    verify_jsonl(math500_path, expected_len=500, required_keys=["id", "problem", "answer", "subject"])
    verify_jsonl(numina_path, expected_len=30000, required_keys=["id", "source", "problem", "solution"])
    print("🎉 所有原始数据集准备就绪！")


def verify_jsonl(file_path: Path, expected_len: int, required_keys: list):
    assert file_path.exists(), f"❌ 文件不存在: {file_path}"
    with open(file_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    assert len(lines) == expected_len, f"❌ {file_path.name} 条数不符: 期望 {expected_len}, 实际 {len(lines)}"
    sample = json.loads(lines[0])
    for k in required_keys:
        assert k in sample and sample[k], f"❌ {file_path.name} 缺少关键字段或为空: {k}"
    print(f"  ✔ {file_path.name} 校验通过 ({len(lines)} 条 | 示例字段: {list(sample.keys())})")


if __name__ == "__main__":
    download_and_save_datasets()
