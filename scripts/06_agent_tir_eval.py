import argparse
import ast
import json
import re
import subprocess
import sys
from pathlib import Path
from collections import defaultdict
from importlib.util import spec_from_file_location, module_from_spec

# 复用 01_eval_math500.py 中的答案提取与 SymPy 等价判分引擎
spec = spec_from_file_location(
    "eval_mod", Path(__file__).resolve().parent / "01_eval_math500.py"
)
eval_mod = module_from_spec(spec)
spec.loader.exec_module(eval_mod)
extract_boxed_answer = eval_mod.extract_boxed_answer
is_math_equal = eval_mod.is_math_equal

TIR_SYSTEM_PROMPT = (
    "You are an expert math reasoning assistant equipped with a Python interpreter. "
    "Solve the problem step by step. Whenever you encounter complex arithmetic, algebraic simplification, "
    "equation solving, or combinatorics counting, write a Python code block enclosed in ```python ... ``` "
    "and use print() to output the result. Wait for the execution Observation before continuing. "
    "Finally, put your final answer within \\boxed{}."
)

ALLOWED_MODULES = {"math", "fractions", "itertools", "sympy", "cmath", "decimal", "functools"}
FORBIDDEN_CALLS = {"eval", "exec", "open", "__import__", "compile", "input"}


def check_code_safety_ast(code: str) -> tuple[bool, str]:
    """使用 AST 抽象语法树静态审计模型生成的 Python 代码，拦截非数学库导入与危险内置调用"""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"SyntaxError: {e.msg}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".")[0]
                if root_pkg not in ALLOWED_MODULES:
                    return False, f"SecurityError: Module '{root_pkg}' is not in allowed math whitelist."
        elif isinstance(node, ast.ImportFrom):
            root_pkg = (node.module or "").split(".")[0]
            if root_pkg not in ALLOWED_MODULES:
                return False, f"SecurityError: Module '{root_pkg}' is not in allowed math whitelist."
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                return False, f"SecurityError: Builtin call '{node.func.id}()' is forbidden."
    return True, ""


def execute_python_sandbox(code: str, timeout: int = 3) -> tuple[bool, str]:
    """安全 Python 子进程执行沙箱：AST 白名单审计 + 独立子进程 + 3 秒超时限制"""
    code_clean = code.strip()
    if not code_clean:
        return False, "SyntaxError: Empty code block."

    safe, err_msg = check_code_safety_ast(code_clean)
    if not safe:
        return False, err_msg

    wrapped_code = (
        "import math\n"
        "import fractions\n"
        "import itertools\n"
        "import sympy\n"
        f"{code_clean}\n"
    )

    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", wrapped_code],  # -I 开启隔离模式，屏蔽用户环境变量与当前目录导入
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode == 0:
            out = proc.stdout.strip()
            if not out:
                return True, "(Code executed successfully, but nothing was printed. Remember to use print().)"
            return True, out[:500]
        else:
            err_lines = proc.stderr.strip().splitlines()
            short_err = err_lines[-1] if err_lines else "Unknown Runtime Error"
            return False, f"ExecutionError: {short_err}"
    except subprocess.TimeoutExpired:
        return False, f"TimeoutError: Code execution exceeded {timeout} seconds."
    except Exception as e:
        return False, f"SandboxError: {str(e)}"


def truncate_after_first_code_block(text: str) -> tuple[str, str]:
    """
    定位模型输出中的第一个完整 ```python ... ``` 代码块：
    返回 (截至第一个闭合 ``` 的有效片段, 提取出的纯 Python 代码)
    防止模型在写完代码块后自己“脑补/幻觉”出 Observation 结果。
    """
    match = re.search(r"```python\s*(.*?)```", text, flags=re.DOTALL)
    if not match:
        return text, ""
    end_pos = match.end()
    return text[:end_pos], match.group(1).strip()


def run_agent_tir_eval(model_path: str, output_file: str, tp: int = 1, max_rounds: int = 3, lora_path: str = None):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    lora_req = LoRARequest('grpo_adapter', 1, lora_path) if lora_path else None
    from transformers import AutoTokenizer

    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "raw" / "math500.jsonl"
    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(data_path, "r", encoding="utf-8") as f:
        dataset = [json.loads(line) for line in f]

    print(f"🚀 [项目二：Agentic TIR] 加载最强推理基座: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    llm = LLM(
        model=model_path,
        tensor_parallel_size=tp,
        trust_remote_code=True,
        gpu_memory_utilization=0.90,
        enable_lora=bool(lora_path),
        max_lora_rank=32,
    )

    # 设置 stop=["Observation:"] 防止模型自己伪造观测输出，同时允许完整生成 ```python ... ```
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=1024,
        stop=["Observation:", "\nObservation:"],
    )

    states = []
    for item in dataset:
        messages = [
            {"role": "system", "content": TIR_SYSTEM_PROMPT},
            {"role": "user", "content": item["problem"]},
        ]
        prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        states.append({
            "item": item,
            "prompt": prompt_text,
            "full_trajectory": "",
            "done": False,
            "tool_calls": 0,
            "tool_success": 0,
            "self_corrected": False,
            "had_error": False,
        })

    for round_idx in range(1, max_rounds + 1):
        active_indices = [i for i, st in enumerate(states) if not st["done"]]
        if not active_indices:
            break

        print(f"🔄 第 {round_idx}/{max_rounds} 轮 Agent 推理中 (活跃题目数: {len(active_indices)})...")
        active_prompts = [states[i]["prompt"] for i in active_indices]
        outputs = llm.generate(active_prompts, sampling_params, lora_request=lora_req)

        for idx, out in zip(active_indices, outputs):
            st = states[idx]
            raw_chunk = out.outputs[0].text

            # 检查是否包含完整代码块，并在第一个代码块闭合处截断幻觉续写
            clean_chunk, code = truncate_after_first_code_block(raw_chunk)

            if code:
                st["prompt"] += clean_chunk
                st["full_trajectory"] += clean_chunk
                st["tool_calls"] += 1

                ok, obs = execute_python_sandbox(code)
                if ok:
                    st["tool_success"] += 1
                    if st["had_error"]:
                        st["self_corrected"] = True
                else:
                    st["had_error"] = True

                obs_block = f"\nObservation: {obs}\n"
                st["prompt"] += obs_block
                st["full_trajectory"] += obs_block
            else:
                # 未调用工具，记录完整输出并结束该题
                st["prompt"] += raw_chunk
                st["full_trajectory"] += raw_chunk
                st["done"] = True

    unfinished = [i for i, st in enumerate(states) if not st["done"]]
    if unfinished:
        print(f"🏁 对 {len(unfinished)} 道多轮交互题目执行最终答案收尾...")
        final_params = SamplingParams(temperature=0.0, max_tokens=512)
        final_prompts = [states[i]["prompt"] + "\nNow write the final answer in \\boxed{}:\n" for i in unfinished]
        final_outs = llm.generate(final_prompts, final_params, lora_request=lora_req)
        for idx, out in zip(unfinished, final_outs):
            chunk = out.outputs[0].text
            states[idx]["full_trajectory"] += chunk
            states[idx]["done"] = True

    correct_count = 0
    total_tool_calls = 0
    total_tool_success = 0
    triggered_problems = 0
    self_corrected_cases = []
    subject_stats = defaultdict(lambda: {"total": 0, "correct": 0})
    results = []

    for st in states:
        item = st["item"]
        traj = st["full_trajectory"]
        pred_ans = extract_boxed_answer(traj)
        correct = is_math_equal(pred_ans, item["answer"])

        if correct:
            correct_count += 1
        if st["tool_calls"] > 0:
            triggered_problems += 1
        total_tool_calls += st["tool_calls"]
        total_tool_success += st["tool_success"]

        if st["self_corrected"] and correct:
            self_corrected_cases.append({
                "id": item["id"],
                "problem": item["problem"],
                "ground_truth": item["answer"],
                "trajectory": traj,
            })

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
            "tool_calls": st["tool_calls"],
            "tool_success": st["tool_success"],
            "self_corrected": st["self_corrected"],
            "model_response": traj,
        })

    overall_acc = correct_count / len(dataset) * 100
    trigger_rate = triggered_problems / len(dataset) * 100
    exec_success_rate = (total_tool_success / total_tool_calls * 100) if total_tool_calls > 0 else 0.0

    print("\n" + "=" * 60)
    print(f"🏆 [项目二 Agentic TIR] MATH-500 最终准确率: {overall_acc:.2f}% ({correct_count}/{len(dataset)})")
    print(f"🛠️  工具调用触发率: {trigger_rate:.1f}% ({triggered_problems}/500 题)")
    print(f"✅ 代码沙箱执行成功率: {exec_success_rate:.1f}% ({total_tool_success}/{total_tool_calls} 次)")
    print(f"🔄 代码报错后自我修正并答对 Case 数: {len(self_corrected_cases)} 题")
    print("=" * 60)

    summary = {
        "model_path": model_path,
    "lora_path": lora_path,
        "overall_accuracy": round(overall_acc, 2),
        "correct": correct_count,
        "total": len(dataset),
        "tool_trigger_rate": round(trigger_rate, 2),
        "code_exec_success_rate": round(exec_success_rate, 2),
        "self_corrected_count": len(self_corrected_cases),
        "subject_accuracy": {
            k: round(v["correct"] / v["total"] * 100, 2) for k, v in subject_stats.items()
        },
        "self_corrected_examples": self_corrected_cases[:5],
        "predictions": results,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"💾 Agent 完整多轮轨迹与指标已保存至: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="项目二：Agentic TIR 多轮工具集成推理与评测")
    parser.add_argument("--model_path", type=str, required=True, help="阶段 3 训出的最强模型路径")
    parser.add_argument("--output_file", type=str, default="outputs/eval_results/agent_tir_math500.json")
    parser.add_argument("--tp", type=int, default=2)
    parser.add_argument("--max_rounds", type=int, default=3)
    parser.add_argument("--lora_path", type=str, default=None, help="可选 LoRA 适配器路径")
    args = parser.parse_args()
    run_agent_tir_eval(args.model_path, args.output_file, args.tp, args.max_rounds, args.lora_path)
