import os
from pathlib import Path

def init_project():
    root = Path("llm-reasoning-agent")

    # 标准目录清单
    dirs = [
        "data/raw",
        "data/processed",
        "data/badcases",
        "scripts",
        "configs",
        "outputs/eval_results",
        "outputs/checkpoints",
        "outputs/logs",
    ]

    # 预先创建空脚本与配置文件占位，方便后续填充
    files = [
        "PROJECT_SPEC.md",
        "requirements.txt",
        "scripts/00_download_data.py",
        "scripts/01_eval_math500.py",
        "scripts/02_analyze_badcase.py",
        "scripts/03_build_sft_data.py",
        "scripts/04_build_grpo_data.py",
        "scripts/05_train_grpo.py",
        "scripts/06_agent_tir_eval.py",
        "configs/sft_random.yaml",
        "configs/sft_opt.yaml",
        "configs/ds_z2_config.json",
    ]

    for d in dirs:
        (root / d).mkdir(parents=True, exist_ok=True)
        # 在空数据/输出目录放 .gitkeep，保证打包或 git 同步时不丢失目录结构
        if d.startswith(("data/", "outputs/")):
            (root / d / ".gitkeep").touch()

    for f in files:
        file_path = root / f
        if not file_path.exists():
            file_path.touch()

    # 写入本地开发基础依赖
    req_content = (
        "datasets>=2.18.0\n"
        "huggingface_hub>=0.22.0\n"
        "sympy>=1.12\n"
        "tqdm>=4.66.0\n"
        "pandas>=2.0.0\n"
    )
    (root / "requirements.txt").write_text(req_content, encoding="utf-8")

    print(f"✅ 项目目录 '{root.resolve()}' 已初始化完成！")
    print("👉 下一步请执行: cd llm-reasoning-agent && pip install -r requirements.txt")

if __name__ == "__main__":
    init_project()
