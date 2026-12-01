# Qwen Math GRPO-TIR · 数学推理后训练与 Python 工具调用

基于 Qwen2.5-7B-Instruct 的 MATH-500 对照实验，覆盖定向 LoRA SFT、GRPO、Python 多轮工具推理、拒绝采样微调与按需路由。

同一批 500 道题上，原始 Instruct 用纯文本答对 **367 题**，GRPO 答对 **364 题**。给 GRPO 接入 Python 后，它解出了 **29 道纯文本答错的题**，同时失去了 45 道原本答对的题。项目由此考察两个问题：模型能从成功执行的工具轨迹中学到什么？什么时候值得切换到工具推理？

**无需 GPU 即可复盘。** 在仓库根目录运行 `python scripts/08_replay_router.py`，用已归档的预测复算按需路由（366/500）和两路事后择优的覆盖上限（393/500）。详见 [实验总表](PROJECT_SUMMARY.md)。

---

## 目录

- [一页速览](#一页速览)
- [1. 结果总览](#1-结果总览)
- [2. 数据与权重是怎么流动的](#2-数据与权重是怎么流动的)
- [3. 仓库结构拆解](#3-仓库结构拆解)
- [4. 方法拆解](#4-方法拆解)
- [5. 复现](#5-复现)
- [6. 口径与边界](#6-口径与边界重要)
- [7. 与简历表述的对应关系](#7-与简历表述的对应关系)
- [8. 未入库的内容](#8-未入库的内容)

---

## 一页速览

| 指标 | 数值 | 说明 |
| --- | --- | --- |
| 基座 CoT 基线 | **73.40%**（367/500） | 原始 Instruct，`max_tokens=2048`，贪心解码 |
| 最优 SFT | **67.00%**（335/500） | 5k 定向样本，lr=2e-5，1 epoch |
| 改进 GRPO | **72.80%**（364/500） | 从原始 Instruct 起训，3k RL 题池，80 步 |
| 两版 TIR-SFT | **70.20%** / **69.40%** | 分别用 23 条、66 条沙箱验证轨迹续训 |
| 两路互补上限 | **78.60%**（393/500） | CoT ∪ TIR 事后择优，非部署口径 |
| 置信度路由 | **73.20%**（366/500） | CoT 优先，仅 6/500 题回退 TIR |

同超参数下，定向 SFT 比随机 SFT 多答对 5 题。进一步调整学习率和训练轮数后，定向 SFT 达到 335/500。GRPO 直接从原始 Instruct 起训。两版 TIR-SFT 从同一个 GRPO 适配器起训，扩量后工具执行成功率升高，但最终少答对 4 题。

---

## 1. 结果总览

所有准确率均按逐题 `is_correct` 汇总，评测集固定为 MATH-500 的同一组 500 题；平均输出长度取 500 题的 `output_tokens` 算术平均。原始明细见 [`outputs/eval_results/`](outputs/eval_results/)，实验叙述见 [`PROJECT_SUMMARY.md`](PROJECT_SUMMARY.md)。

| # | 阶段 | 方法与配置 | MATH-500 | 平均 tokens | 截断 | 关键指标 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Exp 0 | 基线 CoT | 原始 Qwen2.5-7B-Instruct，逐步推理 + `\boxed{}` | **73.40%** (367) | 571.6 | 5 | 确立基准 |
| Exp 1 | SFT Random | 5k 随机样本 · lr=1e-4 · 2 epochs | 58.80% (294) | 389.7 | 19 | 较 Base **−14.60** |
| Exp 2a | SFT Opt v1 | 5k 定向样本 · lr=1e-4 · 2 epochs | 59.80% (299) | 361.0 | 15 | 较随机 SFT +1.00 |
| Exp 2b | SFT Opt v2 | 5k 定向样本 · lr=2e-5 · 1 epoch | **67.00%** (335) | 498.7 | 9 | 较随机 SFT **+8.20** |
| Exp 4 | GRPO Improved | 3k RL 题池 · G=4 · 80 步 · 复合奖励 | **72.80%** (364) | 570.8 | 6 | 较最优 SFT **+5.80**；较 Base −0.60 |
| Exp 5a | Base + TIR | 最多 3 轮 Python 工具交互 | 69.40% (347) | — | — | 触发 40.80%，执行成功 69.02% |
| Exp 5b | GRPO + TIR | 同上，接入 Exp 4 适配器 | 69.60% (348) | — | — | 触发 40.80%，执行成功 67.63%，自纠答对 **39** 题 |
| Exp 6a | TIR-SFT v1 | 23 条黄金轨迹 · 2 epochs | **70.20%** (351) | — | — | 触发 38.60%，执行成功 69.40% |
| Exp 6b | TIR-SFT v2 | 66 条黄金轨迹 · 2 epochs | 69.40% (347) | — | — | 触发 36.60%，执行成功 **73.82%**（较 5b +6.19） |
| Exp 7 | 置信度路由 | CoT 优先 + 截断/缺答案回退 TIR（离线回放） | **73.20%** (366) | — | — | 仅触发 6/500 题，较 GRPO CoT +2 题 |

读表要点：

- **SFT 的两次结果不是超参扫描**，而是"先按 1e-4/2 epochs 跑出 v1（59.80%），再降到 2e-5/1 epoch 得到 v2（67.00%）"。同一份数据、不同优化强度，差异 7.2 个百分点。
- **GRPO 的相对收益要看清参照系**：相对随机 SFT +14.00，相对最优 SFT +5.80，但相对原始 Instruct 是 −0.60（新答对 9 题、同时丢失 12 题）。
- **TIR 的准确率与工具成功率是两条曲线**：全量 3k 扩量把执行成功率推到 73.82%，但准确率回落到 69.40%，说明"代码跑通"不等于"答案算对"。
- **路由是事后回放**，用同一批 500 题的两份预测按规则拼接，不包含在线延迟与失败重试成本。

---

## 2. 数据与权重是怎么流动的

### 2.1 全链路数据流

实线标注"读/写"的文件级依赖。每个脚本只做一件事，中间产物落在 `data/` 与 `outputs/` 下，便于单点重跑。

```mermaid
flowchart TD
    HF["HuggingFace 镜像<br/>HuggingFaceH4/MATH-500<br/>AI-MO/NuminaMath-CoT"]

    subgraph P1["① 数据准备"]
        S00["00_download_data.py"]
        M500["data/raw/math500.jsonl<br/>500 题"]
        NUM["data/raw/numina_math_30k.jsonl<br/>30,000 条"]
    end

    subgraph P2["② 基线与错因归因"]
        S01["01_eval_math500.py"]
        BASE["outputs/eval_results/base_math500.json"]
        S02["02_analyze_badcase.py"]
        CSV["data/badcases/badcase_report.csv<br/>（本地生成，未入库）"]
    end

    subgraph P3["③ 项目一：定向 SFT → 改进 GRPO"]
        S03["03_build_sft_data.py"]
        RAND["data/processed/sft_random_5k.json"]
        OPT["data/processed/sft_opt_5k.json"]
        LF["LLaMA-Factory<br/>sft_random.yaml / sft_opt.yaml"]
        S04["04_build_grpo_data.py"]
        G3K["data/processed/grpo_3k.json"]
        S05["05_train_grpo.py"]
        GRPO["outputs/checkpoints/<br/>grpo_improved_1280_80steps_.../"]
    end

    subgraph P4["④ 项目二：TIR 评测与两版 TIR-SFT"]
        S06["06_agent_tir_eval.py"]
        TIRJ["outputs/eval_results/<br/>*_tir_math500.json"]
        S07S["07 --stage sample"]
        DS["data/processed/<br/>tir_sft_train.jsonl（23 条）<br/>tir_sft_all3k_accepted.jsonl（66 条）"]
        S07T["07 --stage train"]
        TIRL["outputs/checkpoints/<br/>grpo_tir_sft_lora / grpo_tir_sft_all3k_lora"]
        EV["outputs/eval_results/<br/>grpo_tir_sft_*_math500.json"]
    end

    HF --> S00
    S00 -->|写| M500
    S00 -->|写| NUM

    M500 -->|读| S01
    S01 -->|写| BASE
    BASE -->|读| S02
    S02 -->|写| CSV

    NUM -->|"读前 20,000 条"| S03
    M500 -->|"读题干指纹（防泄露）"| S03
    S03 -->|写| RAND
    S03 -->|写| OPT
    RAND -->|读| LF
    OPT -->|读| LF

    NUM -->|"读后 10,000 条"| S04
    M500 -->|"读（排除）"| S04
    S04 -->|写| G3K
    G3K -->|读| S05
    S05 -->|写| GRPO

    M500 -->|读| S06
    GRPO -->|"读 LoRA"| S06
    S06 -->|写| TIRJ

    G3K -->|"读 3k 训练池"| S07S
    M500 -->|"读（排除）"| S07S
    S07S -->|写| DS
    DS -->|读| S07T
    GRPO -->|"读 LoRA 起点"| S07T
    S07T -->|写| TIRL

    TIRL -->|"读 LoRA"| S06
    S06 -->|写| EV
```

### 2.2 脚本读写清单

| 脚本 | 读取 | 写出 | 作用 |
| --- | --- | --- | --- |
| [`00_download_data.py`](scripts/00_download_data.py) | `hf-mirror.com` 上的 MATH-500、NuminaMath-CoT | `data/raw/math500.jsonl`（500）<br/>`data/raw/numina_math_30k.jsonl`（30,000） | 流式下载 + 字段映射 + 条数/字段自检 |
| [`01_eval_math500.py`](scripts/01_eval_math500.py) | `data/raw/math500.jsonl`<br/>基座模型 / LoRA | `outputs/eval_results/<name>.json` | 统一推理与判分引擎；`--test` 跑 10 组 CPU 单测 |
| [`02_analyze_badcase.py`](scripts/02_analyze_badcase.py) | `base_math500.json` | `data/badcases/badcase_report.csv` | 截断/格式/学科分布统计，导出人工标注表 |
| [`03_build_sft_data.py`](scripts/03_build_sft_data.py) | `numina_math_30k.jsonl`（前 20k）<br/>`math500.jsonl`（指纹）<br/>复用 `01` 的 `extract_boxed_answer` | `sft_random_5k.json`<br/>`sft_opt_5k.json` | 归一化题面排重、长度净化、短板定向配比 40% |
| [`04_build_grpo_data.py`](scripts/04_build_grpo_data.py) | `numina_math_30k.jsonl`（后 10k）<br/>`math500.jsonl`<br/>复用 `03` 的归一化函数 | `grpo_3k.json` | 难度打分 + 仅保留题干/答案，采样 3,000 题 |
| [`05_train_grpo.py`](scripts/05_train_grpo.py) | `grpo_3k.json`<br/>原始 Instruct | `outputs/checkpoints/grpo_improved_.../` | TRL GRPO + 复合奖励 + 零优势微批屏蔽 |
| [`06_agent_tir_eval.py`](scripts/06_agent_tir_eval.py) | `math500.jsonl`<br/>基座 + 可选 LoRA | `base_tir_math500.json`<br/>`grpo_improved_tir_math500.json`<br/>`grpo_tir_sft_*_math500.json` | 多轮沙箱 TIR 评测，统计触发率/执行成功率/自纠 |
| [`07_build_tir_sft_and_train.py`](scripts/07_build_tir_sft_and_train.py) `--stage sample` | `grpo_3k.json`（训练池）<br/>`math500.jsonl`（排除）<br/>复用 `06` 的沙箱与 `03` 的归一化 | `tir_sft_train.jsonl`（23 条）<br/>`tir_sft_q1001_3000.jsonl`（43 条）<br/>`tir_sft_all3k_accepted.jsonl`（66 条） | 采样 + 拒绝采样，只保留"零报错 + SymPy 判对"的轨迹 |
| 同上 `--stage train` | 上述 `.jsonl`<br/>原始 Instruct + GRPO 适配器 | `grpo_tir_sft_lora/`<br/>`grpo_tir_sft_all3k_lora/` | Mask Prompt 的增量 LoRA 微调（2 epochs） |
| [`configs/sft_random.yaml`](configs/sft_random.yaml)<br/>[`configs/sft_opt.yaml`](configs/sft_opt.yaml) | `data/processed/sft_*_5k.json` | `outputs/checkpoints/sft_*_lora/` | LLaMA-Factory + DeepSpeed ZeRO-2 + LoRA r=16 α=32 |

### 2.3 权重血缘：三条训练链，起点各不相同

这是最容易看错的一张图：**GRPO 从原始 Instruct 起训；两版 TIR-SFT 都不是从零开始，而是并列地从同一份 80 步 GRPO 适配器出发**。TIR-SFT v2 不是 v1 的继续训练。

```mermaid
flowchart LR
    BASE0["Qwen2.5-7B-Instruct<br/>（原始 Instruct 权重）"]
    SR["sft_random_lora<br/>5k 随机 · lr 1e-4 · 2 ep"]
    SO1["sft_opt_lora（v1）<br/>5k 定向 · lr 1e-4 · 2 ep"]
    SO2["sft_opt_lr2e5_lora（v2）<br/>5k 定向 · lr 2e-5 · 1 ep"]
    G["grpo_improved_1280_80steps_20261130_133019<br/>GRPO LoRA · G=4 · 80 步"]
    T1["grpo_tir_sft_lora（v1）<br/>23 条轨迹 · 2 ep"]
    T2["grpo_tir_sft_all3k_lora（v2）<br/>66 条轨迹 · 2 ep"]

    BASE0 -->|"LLaMA-Factory"| SR
    BASE0 -->|"LLaMA-Factory"| SO1
    BASE0 -->|"LLaMA-Factory"| SO2
    BASE0 -->|"05_train_grpo.py"| G
    G -->|"07 --stage train"| T1
    G -->|"07 --stage train"| T2

    T1 -.->|"评测"| E1["70.20%（351/500）"]
    T2 -.->|"评测"| E2["69.40%（347/500）"]
    G -.->|"评测"| E3["72.80%（364/500）"]
```

三条链的起点与超参：

| 训练链 | 起点权重 | 训练数据 | 关键超参 | 产物 |
| --- | --- | --- | --- | --- |
| SFT Random / Opt | 原始 Instruct | 5k ShareGPT | LoRA r=16/α=32，ZeRO-2，cutoff 2048 | `sft_random_lora/`、`sft_opt_lora/`、`sft_opt_lr2e5_lora/` |
| **GRPO Improved** | **原始 Instruct** | `grpo_3k.json`（3,000 题） | G=4，lr 5e-6，KL β=0.01，max_len 1280，80 步 | `grpo_improved_1280_80steps_20261130_133019/` |
| **TIR-SFT v1** | **GRPO 适配器** | 23 条黄金轨迹 | lr 1e-5，2 epochs，max_len 2048 | `grpo_tir_sft_lora/` |
| **TIR-SFT v2** | **同一份 GRPO 适配器** | 66 条黄金轨迹（含 v1 的 23 条） | 同 v1 | `grpo_tir_sft_all3k_lora/` |

> 关键点：v1 用训练池前 1,000 题采样，得到 23 条；v2 只再采第 1,001–3,000 题，新增 43 条，合并成 66 条后**从同一 GRPO 权重重新训练**。因此 v1/v2 是"数据量消融"，不是"接力训练"。66 条中包含 v1 的全部 23 条（已逐 ID 校验）。

---

## 3. 仓库结构拆解

### 3.1 目录树

```text
qwen-math-grpo-tir/
├── README.md                       # 本文件：结论、数据流、结构、复现与口径
├── PROJECT_SUMMARY.md              # 实验总表与复盘（实测口径，单一事实来源）
├── PROJECT_SPEC.md                 # 最初的工程设计稿（含当时的目标值，非实测结果）
├── requirements.txt                # 本地 CPU 侧依赖（下载/清洗/判分）
├── init_project.py                 # 目录脚手架（幂等，可重复执行）
│
├── scripts/
│   ├── 00_download_data.py         # 镜像下载 MATH-500 + NuminaMath 前 30k
│   ├── 01_eval_math500.py          # vLLM 批量推理 + boxed 提取 + SymPy 判分
│   ├── 02_analyze_badcase.py       # 错题统计 → 人工标注 CSV
│   ├── 03_build_sft_data.py        # 归一化题面排重 / 长度净化 / 短板重采样
│   ├── 04_build_grpo_data.py       # RL 题池：难度打分 + 3k 采样
│   ├── 05_train_grpo.py            # 改进 GRPO（复合奖励 + 零优势微批屏蔽）
│   ├── 06_agent_tir_eval.py        # AST 白名单沙箱 + 多轮 TIR 评测
│   ├── 07_build_tir_sft_and_train.py  # 拒绝采样 + Mask-Prompt 增量微调
│   └── 08_replay_router.py         # 按题 ID 回放路由与互补覆盖
│
├── configs/
│   ├── dataset_info.json           # LLaMA-Factory 数据集注册（ShareGPT）
│   ├── ds_z2_config.json           # DeepSpeed ZeRO-2
│   ├── sft_random.yaml             # 随机对照组
│   └── sft_opt.yaml                # 定向治理组（v1 超参）
│
├── data/
│   ├── raw/
│   │   ├── math500.jsonl           # 500 题评测集
│   │   └── numina_math_30k.jsonl   # 47 MB，未入库，由 00 脚本重建
│   ├── processed/
│   │   ├── sft_random_5k.json      # 随机 SFT 组（9.6 MB）
│   │   ├── sft_opt_5k.json         # 定向 SFT 组（9.2 MB）
│   │   ├── grpo_3k.json            # RL 题池，仅题干 + 答案 + 难度分
│   │   ├── tir_sft_train.jsonl     # 23 条黄金轨迹（v1）
│   │   ├── tir_sft_q1001_3000.jsonl# 第 1001–3000 题新增的 43 条
│   │   └── tir_sft_all3k_accepted.jsonl  # 66 条合并集（v2）
│   └── badcases/                   # 人工标注表（本地生成，未入库）
│
└── outputs/
    ├── eval_results/               # 9 份逐题预测 JSON（含 model_response）
    ├── logs/                       # 两版 TIR-SFT 的完整采样/训练日志
    └── checkpoints/                # 仅保留 adapter_config / trainer_state / loss 曲线
```

### 3.2 三层结构

| 层 | 目录 | 职责 | 是否依赖 GPU |
| --- | --- | --- | --- |
| **数据层** | `data/`、`03`、`04` | 去重、净化、配比、防泄露、难度采样 | 否（本地 CPU） |
| **训练层** | `configs/`、`05`、`07` | SFT / GRPO / TIR-SFT 三类训练 | 是（2×4090） |
| **评测与闭环层** | `01`、`02`、`06`、`outputs/` | 统一判分、错因归因、沙箱交互、指标统计 | 推理需 GPU，判分只需 CPU |

配套的三条设计约束：

1. **判分只有一处实现**。`01_eval_math500.py` 的 `extract_boxed_answer` / `is_math_equal` 被 `03`、`05`、`06`、`07` 直接 `import` 复用，避免"训练奖励"和"评测口径"漂移。
2. **训练池与评测集物理隔离**。`03` 用题干归一化指纹把 MATH-500 从训练池剔除，`04` 再次排除 MATH-500 与前 20k，`07` 第三次排除。
3. **产物按阶段落盘**。每个脚本的输出都能单独重跑，不需要从头串整条链路。

---

## 4. 方法拆解

### 4.1 统一判分引擎

`01_eval_math500.py` 承担四层判等，全部在 CPU 上可单测：

1. **嵌套大括号提取**：手写括号计数，支持 `\boxed{\frac{1}{2}}` 这类多层嵌套，而不是正则硬匹配。
2. **归一化**：清洗 `\text{}`、`\dfrac`、`\left/\right`、千分位逗号、百分号、末尾标点。
3. **结构判等**：等式取右值、坐标/区间按分量递归比较（保留 `()` 与 `[]` 的语义差异）、多解集合排序后比较。
4. **SymPy 兜底**：`parse_latex` + `simplify(a-b)==0`，再用数值近似（1e-6）兜住根式/三角/对数。

`--test` 内置 10 组边界用例（`\frac{1}{2}` vs `0.5`、`2\sqrt{3}` vs `\sqrt{12}`、`1,250` vs `1250`、`25\%` vs `\frac{1}{4}`、近似小数必须判错等），断言 100% 通过才允许上云。

> 这套判分对基线做过一次重打分复核：`base_math500_rescore_summary.json` 记录 `extracted` 判分与原始判分**逐题一致（0 处变动）**，并保存了源文件与判分脚本的 SHA-256。

### 4.2 训练池划分与题面去重

NuminaMath 前 30,000 条按用途切两段，**SFT 用前 20k，RL 只用后 10k**，避免 RL 阶段反复见 SFT 原题。

- **防泄露**：题干转小写、去非字母数字后做指纹，与 MATH-500 的 500 个指纹比对，命中即丢。该检查覆盖规范化后相同的题面，语义改写和预训练数据重叠仍属未知。
- **格式净化**：解答必须能提取非空 `\boxed{}`；字符数 `<150`（跳步）或 `>3200`（冗余）剔除。
- **复读检测**：任意长句（>20 字符）重复 ≥3 次判为脏数据——这是从基线截断错题里学来的规则。
- **定向配比**：按 Geometry / Precalculus / Intermediate Algebra 的短板关键词分桶，短板桶占 **40%**，其余 60%。
- **对照组**：`sft_random_5k.json` 只做格式转换后随机抽样 5,000；`sft_opt_5k.json` 走完整流水线再抽 5,000。两组同超参、同评测。

### 4.3 定向 SFT：从 58.80% 到 67.00%

| 配置 | 数据 | 学习率 / epoch | 结果 |
| --- | --- | --- | --- |
| 随机对照 | `sft_random_5k` | 1e-4 · 2 ep | 58.80%（比 Base 低 14.60） |
| 定向 v1 | `sft_opt_5k` | 1e-4 · 2 ep | 59.80% |
| 定向 v2 | `sft_opt_5k` | **2e-5 · 1 ep** | **67.00%**（比随机 +8.20） |

两个观察：

- **随机 5k LoRA 会伤基线**：58.80% 比原始 Instruct 低 14.60 个百分点，且输出反而变短（389.7 tokens）、截断变多（19 题）。这说明"全量随机微调"在数学任务上会带来明显的分布偏移。
- **同一份数据，优化强度是关键变量**：v1 用 1e-4 跑 2 epochs 只回到 59.80%；降到 2e-5、1 epoch 才拿到 67.00%。仅归因于"数据清洗"会高估数据工程的贡献——这是本仓库刻意保留的反例。

### 4.4 改进 GRPO

实现在 [`05_train_grpo.py`](scripts/05_train_grpo.py)，基于 `trl==0.19.1` 的 `GRPOTrainer`，LoRA r=16、α=32，全线性层注入，bf16，`use_vllm=False`。

**复合奖励**

```text
R_total = 0.8 × R_acc + 0.2 × R_format − R_len

R_acc    : SymPy 判等（与评测同一函数）
R_format : 恰好一个 \boxed{ + 答案非空 + 回复 ≥120 字符
R_len    : 字符数 ≤6,500 时为 0；6,500→8,500 线性升到上限 0.3
```

`R_format` 用"恰一个 `\boxed{`"约束答案唯一性，`R_len` 只惩罚超长尾部而非直接惩罚长度，避免模型为了短而牺牲推导。

**零优势微批屏蔽（借鉴 DAPO）**

```python
zero_adv = advantages.abs() < 1e-6
return loss * (~zero_adv.all()).to(loss.dtype)
```

- 检查组内优势是否**整批**接近零（同组采样全对或全错时），是则把这一微批的 loss 置零——**包括 KL 项**，但保留计算图，保证 DDP 反向传播不挂起。
- 与 DAPO 的差异要说清楚：DAPO 是**在线重采样**补齐有效样本；这里受显存与时间约束，做的是**微批级 Loss 置零**，不重采样、不改变采样分布。它过滤的是无效梯度噪声，不增加有效样本量。
- 训练时每一步记录 `zero_advantage_fraction`（近零优势回答占比），但该指标日志未随归档保留（见 [§6](#6-口径与边界重要)）。

**训练配置**：lr 5e-6、cosine、warmup 5%、G=4、`max_prompt_length=512`、`max_completion_length=1280`、per-device batch 1 × grad-accum 8、KL β=0.01、80 步。

### 4.5 Agentic TIR 沙箱

[`06_agent_tir_eval.py`](scripts/06_agent_tir_eval.py) 是一个"生成 → 执行 → 回灌"的状态机：

1. **AST 静态审计**：只允许 `math / fractions / itertools / sympy / cmath / decimal / functools`；`eval / exec / open / __import__ / compile / input` 一律拦截。
2. **子进程隔离**：`python -I -c`（隔离模式，屏蔽用户环境与当前目录导入），3 秒超时，只回传 `stdout` 前 500 字符或 `stderr` 最后一行。
3. **幻觉截断**：模型经常在写完代码后自己"脑补"一段 `Observation:`。控制器在第一个闭合 ` ``` ` 处截断，只把代码块交给沙箱，并用 `stop=["Observation:", "\nObservation:"]` 阻止自问自答。
4. **多轮闭环**：最多 3 轮工具调用；第 3 轮后强制追加 `Now write the final answer in \boxed{}:` 收尾。若中途报错后修复并最终答对，计为一次 `self_corrected`。

指标定义：**触发率**分母是 500 题（有多少题至少调用一次）；**执行成功率**分母是实际调用次数（同一题可多次调用）。两者不可混用。

### 4.6 拒绝采样与两版 TIR-SFT

[`07_build_tir_sft_and_train.py`](scripts/07_build_tir_sft_and_train.py) 分 `sample` / `train` 两个阶段，采样端就是一次"自我对弈 + 验收"：

- 只从 `grpo_3k.json` 的训练池出题（再次排除 MATH-500），温度 0.7 / top-p 0.95，每题最多 3 轮工具。
- 轨迹必须同时满足：**至少一次真实 Python 调用**、每次执行成功且有输出、无残留 ` ``` `、最终答案通过 SymPy 判等、总长 ≤2,048 tokens。
- 三档拒绝原因分别计数：`no_tool`（压根没调工具）、`tool_error_or_empty`（报错/无输出）、`invalid_final_answer`（答案错或超长/截断）。

产出率极低，这本身是结论：

| 题池 | 采样题数 | 入选轨迹 | 产出率 |
| --- | ---: | ---: | ---: |
| 第 1–1,000 题 | 1,000 | 23 | 2.30% |
| 第 1,001–3,000 题 | 2,000 | 43 | 2.15% |
| 合计 | 3,000 | **66** | **2.20%** |

**训练侧的两个关键点**：

- **Mask Prompt，只算 Assistant Loss**：`encode()` 按字符偏移映射出 assistant 片段，prompt 与外部 `Observation` 全部 `-100`，只监督模型自己生成的推理、代码和最终作答。这避免了"模型学会复述工具输出"。
- **固定 2 epochs，长度过滤**：23 条训练 6 步（17 秒）、66 条训练 18 步（48 秒）；`max_length=2048` 下 23/23、66/66 全部保留。

结果上，v1（70.20%）比 5b（69.60%）高 0.60；v2（69.40%）准确率反而回落，但执行成功率从 67.63% 升到 73.82%、工具触发率从 40.80% 收敛到 36.60%。**"工具用得更准"和"答案更对"在这批数据上没有同向变化**，单次实验不足以给出因果解释。

### 4.7 置信度混合路由

常规题调工具要付"语法税"（生成代码 + 等待执行）。路由规则刻意不依赖标准答案：

```text
if CoT 的 finish_reason == "length" or pred_answer 为空:
    使用同题 TIR 的答案
else:
    使用 CoT 的答案
```

在 500 题上只触发 6 题，把 GRPO CoT 的 364 题补到 366 题（73.20%）。同时给出上界分析：

| 组合 | 题数 | 占比 |
| --- | ---: | ---: |
| CoT 与 TIR 都对 | 319 | 63.80% |
| 仅 CoT 对 | 45 | 9.00% |
| 仅 TIR 对 | 29 | 5.80% |
| 都错 | 107 | 21.40% |
| **至少一路对（上限）** | **393** | **78.60%** |

29 道"只有 TIR 对"的题说明工具确实补了长尾计算；107 道"都错"的题是当前方法的天花板所在。

---

## 5. 复现

环境：Python 3.10+、PyTorch 2.6.0+cu124、vLLM 0.8.5、TRL 0.19.1、LLaMA-Factory（SFT 侧）。以下路径中的 `/root/autodl-tmp` 为云端约定，请按本机修改。

```bash
mkdir -p outputs/reruns
# 0) 依赖
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install "antlr4-python3-runtime==4.11.1"
# GPU 阶段分别使用 vLLM 0.8.5 推理环境、TRL 0.19.1 训练环境及 LLaMA-Factory SFT 环境。

# 1) 数据 + 判分自测（CPU 即可）
python scripts/00_download_data.py
python scripts/01_eval_math500.py --test               # 期望 10/10

# 2) 基线评测 + 错因归因
python scripts/01_eval_math500.py \
  --model_path /root/autodl-tmp/models/Qwen2.5-7B-Instruct \
  --output_file outputs/reruns/base_math500.json --max_tokens 2048
python scripts/02_analyze_badcase.py --input outputs/reruns/base_math500.json

# 3) 数据构建
python scripts/03_build_sft_data.py
python scripts/04_build_grpo_data.py

# 4) SFT（2 卡，ZeRO-2）
llamafactory-cli train configs/sft_random.yaml
llamafactory-cli train configs/sft_opt.yaml

# 5) 改进 GRPO（2 卡；启动命令按 TRL/accelerate 惯例，归档未保存原始命令）
accelerate launch --num_processes 2 scripts/05_train_grpo.py --mode improved \
  --output_dir outputs/reruns/grpo

# 6) TIR 评测（基座 / GRPO / TIR-SFT 三种适配器换 --lora_path 即可）
python scripts/06_agent_tir_eval.py \
  --model_path /root/autodl-tmp/models/Qwen2.5-7B-Instruct \
  --lora_path outputs/reruns/grpo \
  --output_file outputs/reruns/grpo_tir.json --tp 1

# 7) TIR-SFT：先采样，再训练（输出目录必须为空）
python scripts/07_build_tir_sft_and_train.py --stage sample \
  --adapter outputs/reruns/grpo \
  --data outputs/reruns/tir_sft_train.jsonl --limit 1000 --offset 0
python scripts/07_build_tir_sft_and_train.py --stage train \
  --adapter outputs/reruns/grpo \
  --data outputs/reruns/tir_sft_train.jsonl \
  --output-dir outputs/reruns/grpo_tir_sft_lora
```

扩量版只是换采样区间、合并结果再训练：

```bash
python scripts/07_build_tir_sft_and_train.py --stage sample \
  --adapter outputs/reruns/grpo --data outputs/reruns/tir_sft_q1001_3000.jsonl --limit 2000 --offset 1000
cat outputs/reruns/tir_sft_train.jsonl outputs/reruns/tir_sft_q1001_3000.jsonl > outputs/reruns/tir_sft_all3k_accepted.jsonl
python scripts/07_build_tir_sft_and_train.py --stage train \
  --adapter outputs/reruns/grpo --data outputs/reruns/tir_sft_all3k_accepted.jsonl \
  --output-dir outputs/reruns/grpo_tir_sft_all3k_lora
```

冒烟建议：训练前跑 `--smoke_test`（16 题 2 步）确认双卡采样与反传正常，对应 `outputs/checkpoints/smoke_test_b1_ga16/`。

---

## 6. 口径与边界（重要）

这个仓库只写**能从文件里复核的数字**。以下几点必须一并阅读：

1. **GRPO 没有超过原始 Instruct 基线**。72.80% vs 73.40%，净少 3 题（新答对 9、丢失 12）。它的真实收益体现在"相对随机 SFT +14.00、相对最优 SFT +5.80"。
2. **"零优势样本占比 68%"、"末期截断率 3.75%"、"平均输出 600.9 tokens" 无法从本仓库复核**。`05_train_grpo.py` 会记录 `zero_advantage_fraction`，但完整 80 步指标日志没有归档；评测侧只有 `trunc=6/500`（1.20%）与 570.8 tokens 可查。这三项不作为本仓库的结论。
3. **原生 GRPO（Exp 3）没有归档结果**。代码里 `--mode vanilla` 是纯结果奖励的对照组，但没有对应的评测 JSON，因此本表不列该行。
4. **TIR-SFT v2 不是严格消融**：数据量（23→66）与优化步数（6→18 步）同时变化，不能把准确率变化单独归因给数据量。
5. **路由是离线回放**：用同一批 500 题的两份预测按规则拼接，不含在线推理延迟、重试与超时成本；规则也只在这批 MATH-500 上验证过，跨数据集收益未知。
6. **所有结果都是单次实验、固定 seed、贪心解码**，没有多 seed 方差，差异 <1 个百分点（例如 70.20 vs 69.60）不宜过度解读。
7. **"工具执行成功率"不等于"答题正确率"**：代码顺利退出也可能算错；3k 版执行成功率最高（73.82%）但准确率最低，正是这两条曲线分离的证据。

---

## 7. 与简历表述的对应关系

| 简历表述 | 归档证据 | 口径提示 |
| --- | --- | --- |
| 构建 3,000 题零泄露训练集 | [`grpo_3k.json`](data/processed/grpo_3k.json)、[`04`](scripts/04_build_grpo_data.py) | 3,000 是 **RL 题池**；SFT 侧另有 5,000 条 |
| 随机微调跌至 58.80%，定向 SFT 升至 67.00%（+8.20） | `sft_random_math500.json`、`sft_opt_v2_math500.json` | 均为 LoRA；67.00% 对应 lr=2e-5、1 epoch |
| GRPO 72.80%，较随机 SFT +14.00、较最优 SFT +5.80 | `grpo_improved_80steps_math500_*.json` | 相对 Base 为 −0.60 |
| 较 Base 净胜 9 道高难逻辑题 | 同上，逐题对齐 | 实为"新答对 9 题、丢失 12 题"，**净 −3** |
| 截断率 3.75% / 600.9 tokens | 无对应归档 | 仅评测侧 6/500、570.8 tokens 可查 |
| 全周期零优势样本约 68% | 无对应归档 | 代码有埋点，日志未保留 |
| TIR 自纠挽回 39 道 | `grpo_improved_tir_math500.json` | `self_corrected & is_correct = 39` |
| 1k 微调 → 70.20% | `grpo_tir_sft_math500_*.json` | 触发 38.60%，执行成功 69.40% |
| 3k 扩量 → 执行成功率 73.80%（+6.17） | `grpo_tir_sft_all3k_math500_*.json` | 精确 73.82%，较 5b +6.19；准确率 69.40% |
| 工具触发率收敛至 36.6% | 同上 | 183/500 |
| 路由恢复至 73.20%（366/500） | 两份预测按 ID 对齐回放 | 触发 6/500；未测在线延迟 |
| CoT∪TIR 上限 78.60% | 同上 | 事后择优，非部署口径 |

---

## 8. 未入库的内容

| 内容 | 体积 | 原因 | 如何获得 |
| --- | ---: | --- | --- |
| `data/raw/numina_math_30k.jsonl` | 47 MB | 原始语料，可重新下载 | `python scripts/00_download_data.py` |
| `adapter_model.safetensors`（本地归档 3 份） | 约 162 MB/份 | GRPO 和两版 TIR-SFT 的大文件权重单独归档 | 使用实验备份，或按 [§5](#5-复现) 重新训练 |
| `tokenizer.json` / `vocab.json` / `merges.txt` | 11 MB / 2.7 MB / 1.6 MB | 基座模型自带，无需重复入库 | 跟随基座模型 |
| 根目录 `*.zip` / `*.tar.gz` 备份包 | 4.5–306 MB | 云端回传整包，非源码 | 本地留存 |
| `data/badcases/badcase_report.csv` | 含人工标注 | 个人标注过程文件 | `02_analyze_badcase.py` 重新导出 |

`outputs/checkpoints/` 下仍保留了 `adapter_config.json`（LoRA 结构）、`trainer_state.json`（步数/损失曲线）与 `training_loss.png`，可在不下载权重的情况下复核训练配置。

---

## 9. 参考与致谢

- 基座：[Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)
- 评测集：[HuggingFaceH4/MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500)
- 训练语料：[AI-MO/NuminaMath-CoT](https://huggingface.co/datasets/AI-MO/NuminaMath-CoT)
- 方法：[DeepSeek-R1](https://arxiv.org/abs/2501.12948)（GRPO）、[DAPO](https://arxiv.org/abs/2503.14476)（动态采样思路）、[TRL](https://github.com/huggingface/trl)
- 数据与评测集遵循各自原始许可；本仓库仅保留复现所需的脚本、配置与评测结果。

---

<sub>作者：[@Tiejiaxiaobao30](https://github.com/Tiejiaxiaobao30) · 实验环境：2×RTX 4090 24 GB · 全部指标可在 `outputs/eval_results/` 中逐题复核</sub>
