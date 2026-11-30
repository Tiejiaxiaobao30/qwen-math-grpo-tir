"""Sample tool-verified trajectories from the training pool and continue a GRPO adapter."""
import argparse
import hashlib
import json
import runpy
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/tir_sft_train.jsonl"
ADAPTER = ROOT / "outputs/checkpoints/grpo_improved_1280_80steps_20261130_133019"
FINAL_HINT = "\nNow write the final answer in \\boxed{}:\n"


def training_pool():
    normalize = runpy.run_path(str(ROOT / "scripts/03_build_sft_data.py"))["normalize_problem_text"]

    def key(problem):
        return hashlib.sha256(normalize(problem).encode()).hexdigest()

    with (ROOT / "data/raw/math500.jsonl").open(encoding="utf-8") as f:
        excluded = {key(json.loads(line)["problem"]) for line in f}
    rows = json.loads((ROOT / "data/processed/grpo_3k.json").read_bytes())
    pool = {}
    for row in rows:
        fingerprint = key(row["problem"])
        if fingerprint not in excluded:
            pool[row["id"]] = row
            excluded.add(fingerprint)
    return pool


def sample_batch(rows, llm, tokenizer, adapter, params, final_params, agent, counts):
    active = []
    for row in rows:
        messages = [{"role": "system", "content": agent["TIR_SYSTEM_PROMPT"]},
                    {"role": "user", "content": row["problem"]}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        active.append((row, messages, prompt))

    for turn in range(4):  # Three tool turns and, if necessary, one final answer.
        if not active:
            break
        prompts = [prompt for _, _, prompt in active]
        outputs = llm.generate(prompts, final_params if turn == 3 else params,
                               lora_request=adapter, use_tqdm=False)
        continuing = []
        for (row, messages, prompt), output in zip(active, outputs, strict=True):
            completion = output.outputs[0]
            text, code = agent["truncate_after_first_code_block"](completion.text)
            if code and turn < 3:
                ok, observation = agent["execute_python_sandbox"](code)
                if not ok or not observation.strip() or observation.startswith("(Code executed successfully, but nothing was printed."):
                    counts["tool_error_or_empty"] += 1
                    continue
                messages.append({"role": "assistant", "content": text})
                feedback = "\nObservation: " + observation + "\n"
                if turn == 2:
                    feedback += FINAL_HINT
                messages.append({"role": "tool", "content": feedback})
                continuing.append((row, messages, prompt + text + feedback))
                continue
            if len(messages) == 2:
                counts["no_tool"] += 1
                continue
            answer = agent["extract_boxed_answer"](text)
            if ("```" in text or completion.finish_reason == "length" or not answer
                    or not agent["is_math_equal"](answer, row["ground_truth"])):
                counts["invalid_final_answer"] += 1
                continue
            messages.append({"role": "assistant", "content": text})
            counts["accepted"] += 1
            yield {"id": row["id"], "messages": messages}
        active = continuing


def sample(args, pool):
    from sympy import Rational, simplify
    from sympy.parsing.latex import parse_latex
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    if simplify(parse_latex(r"\frac{1}{2}") - Rational(1, 2)) != 0:
        raise RuntimeError("SymPy LaTeX grading check failed.")
    agent = runpy.run_path(str(ROOT / "scripts/06_agent_tir_eval.py"))
    rows = list(pool.values())[args.offset:args.offset + args.limit]
    if not rows:
        raise ValueError(f"Offset {args.offset} is beyond the {len(pool)} available questions.")
    print(f"Sampling questions {args.offset + 1} through {args.offset + len(rows)} of {len(pool)}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    llm = LLM(model=args.model, tensor_parallel_size=1, enable_lora=True,
              max_lora_rank=32, max_model_len=8192, seed=args.seed)
    adapter = LoRARequest("grpo", 1, str(args.adapter.resolve()))
    params = SamplingParams(temperature=0.7, top_p=0.95, max_tokens=1024,
                            stop=["Observation:", "\nObservation:"])
    final_params = SamplingParams(temperature=0.7, top_p=0.95, max_tokens=512)
    counts = Counter()
    args.data.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=args.data.parent,
                            delete=False, suffix=".partial") as f:
        temp = Path(f.name)
        print("Partial output:", temp, flush=True)
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            for record in sample_batch(batch, llm, tokenizer, adapter, params, final_params, agent, counts):
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{start + len(batch)}/{len(rows)}: {dict(counts)}", flush=True)
    if not counts["accepted"]:
        temp.unlink()
        raise ValueError("No trajectories passed rejection sampling.")
    temp.replace(args.data)
    print("Saved:", args.data)


def encode(messages, tokenizer, max_length):
    # Match 06's single open assistant turn with external Observation text inserted inline.
    prompt = tokenizer.apply_chat_template(messages[:2], tokenize=False, add_generation_prompt=True)
    parts = [prompt]
    spans = []
    pos = len(prompt)
    for message in messages[2:]:
        text = message["content"]
        if message["role"] == "assistant":
            spans.append((pos, pos + len(text)))
        parts.append(text)
        pos += len(text)
    tokens = tokenizer("".join(parts), add_special_tokens=False, return_offsets_mapping=True)
    ids = tokens["input_ids"] + [tokenizer.eos_token_id]
    if len(ids) > max_length:
        return None  # Keep the complete final answer or drop the sample.
    labels = [token if begin < end and any(a <= begin and end <= b for a, b in spans) else -100
              for token, (begin, end) in zip(tokens["input_ids"], tokens["offset_mapping"], strict=True)]
    return {"input_ids": ids, "attention_mask": [1] * len(ids),
            "labels": labels + [tokenizer.eos_token_id]}


def train(args, pool):
    import torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq,
                              Trainer, TrainingArguments)

    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError(f"Choose an empty adapter output directory: {args.output_dir}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    seen = set()
    encoded = []
    with args.data.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            messages = row["messages"]
            roles = [m["role"] for m in messages]
            if (row["id"] in seen or row["id"] not in pool or len(roles) < 5
                    or roles != ["system", "user"] + ["assistant", "tool"] * ((len(roles)-3)//2) + ["assistant"]
                    or messages[1]["content"] != pool[row["id"]]["problem"]):
                raise ValueError(f"Invalid training-pool record: {row['id']}")
            seen.add(row["id"])
            instance = encode(messages, tokenizer, args.max_length)
            if instance is not None:
                encoded.append(instance)
    print(f"Training trajectories: {len(encoded)}/{len(seen)} after length filtering", flush=True)
    if not encoded:
        raise ValueError("No complete training trajectories fit max_length.")
    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, str(args.adapter), is_trainable=True)
    model.print_trainable_parameters()
    options = TrainingArguments(output_dir=str(args.output_dir), learning_rate=args.lr,
                                num_train_epochs=2, per_device_train_batch_size=1,
                                gradient_accumulation_steps=8, bf16=True,
                                gradient_checkpointing=True,
                                gradient_checkpointing_kwargs={"use_reentrant": False},
                                logging_steps=1, save_strategy="no", report_to="none", seed=args.seed)
    trainer = Trainer(model=model, args=options, train_dataset=Dataset.from_list(encoded),
                      data_collator=DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100))
    trainer.train()
    model.save_pretrained(args.output_dir, save_embedding_layers=False)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=["sample", "train"])
    parser.add_argument("--model", default="/root/autodl-tmp/models/Qwen2.5-7B-Instruct")
    parser.add_argument("--adapter", type=Path, default=ADAPTER)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/checkpoints/grpo_tir_sft_lora")
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--offset", type=int, default=0, help="Skip this many filtered training questions before sampling")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.offset < 0:
        parser.error("offset must be non-negative")
    if min(args.limit, args.batch_size, args.max_length) < 1:
        parser.error("limit, batch-size and max-length must be positive")
    if args.stage == "sample" and args.data.exists():
        parser.error(f"Data file already exists; choose a new --data path: {args.data}")
    pool = training_pool()
    (sample if args.stage == "sample" else train)(args, pool)
