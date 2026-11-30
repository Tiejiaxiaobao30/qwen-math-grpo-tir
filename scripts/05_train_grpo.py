"""GRPO 对照实验。Trainer 接口按 trl==0.19.1 编写。"""
import argparse
import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

spec = spec_from_file_location("eval_mod", Path(__file__).with_name("01_eval_math500.py"))
eval_mod = module_from_spec(spec)
spec.loader.exec_module(eval_mod)
extract_boxed_answer = eval_mod.extract_boxed_answer
is_math_equal = eval_mod.is_math_equal

SYSTEM_PROMPT = (
    "You are a helpful math assistant. Solve the problem step by step "
    "and put your final answer within \\boxed{}."
)


def completion_text(completion):
    return completion[-1]["content"] if isinstance(completion, list) else str(completion)


def vanilla_outcome_reward_func(completions, ground_truth, **kwargs):
    rewards = []
    for completion, gt in zip(completions, ground_truth):
        pred = extract_boxed_answer(completion_text(completion))
        rewards.append(float(is_math_equal(pred, gt)))
    return rewards


def improved_composite_reward_func(completions, ground_truth, **kwargs):
    """按用户指定的字符数阈值施加线性长度惩罚。"""
    rewards = []
    for completion, gt in zip(completions, ground_truth):
        text = completion_text(completion)
        pred = extract_boxed_answer(text)
        r_acc = float(is_math_equal(pred, gt))
        r_format = float(text.count(r"\boxed{") == 1 and bool(pred) and len(text.strip()) >= 120)
        r_len = 0.3 * min(1.0, max(0.0, (len(text) - 6500) / 2000))
        rewards.append(round(0.8 * r_acc + 0.2 * r_format - r_len, 4))
    return rewards


def main():
    parser = argparse.ArgumentParser(description="阶段 3：GRPO 强化学习训练")
    parser.add_argument("--model_path", default="/root/autodl-tmp/models/Qwen2.5-7B-Instruct")
    parser.add_argument("--mode", choices=["vanilla", "improved"], default="improved")
    parser.add_argument("--output_dir", help="默认按模式和冒烟/全量分别保存")
    parser.add_argument("--smoke_test", action="store_true", help="取 16 题训练 2 步")
    args = parser.parse_args()

    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    class DAPOFilteredGRPOTrainer(GRPOTrainer):
        """屏蔽全零优势微批的 loss，保留计算图以支持多卡反传；不重采样。"""
        def _compute_loss(self, model, inputs):
            loss = super()._compute_loss(model, inputs)
            advantages = inputs["advantages"]
            zero_adv = advantages.abs() < 1e-6
            zero_fraction = self.accelerator.gather(zero_adv.detach()).float().mean()
            self._metrics["train" if model.training else "eval"]["zero_advantage_fraction"].append(
                zero_fraction.item()
            )
            return loss * (~zero_adv.all()).to(loss.dtype)

    root = Path(__file__).resolve().parent.parent
    data_path = root / "data/processed/grpo_3k.json"
    with data_path.open(encoding="utf-8") as f:
        raw_data = json.load(f)
    if args.smoke_test:
        raw_data = raw_data[:16]
    output = args.output_dir or str(root / "outputs/checkpoints" /
                                    (f"grpo_{args.mode}_lora" + ("_smoke" if args.smoke_test else "")))

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    records = []
    for item in raw_data:
        records.append({
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": item["problem"]},
            ],
            "ground_truth": item["ground_truth"],
        })
    peft_config = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    training_args = GRPOConfig(
        output_dir=output,
        learning_rate=5e-6,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        bf16=True,
        model_init_kwargs={"torch_dtype": "bfloat16"},
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        generation_batch_size=4,
        num_generations=4,
        max_prompt_length=512,
        max_completion_length=1280,
        beta=0.01,
        logging_steps=1 if args.smoke_test else 5,
        save_steps=100,
        max_steps=2 if args.smoke_test else 80,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none",
        use_vllm=False,
    )
    improved = args.mode == "improved"
    trainer_class = DAPOFilteredGRPOTrainer if improved else GRPOTrainer
    trainer = trainer_class(
        model=args.model_path,
        reward_funcs=improved_composite_reward_func if improved else vanilla_outcome_reward_func,
        args=training_args,
        train_dataset=Dataset.from_list(records),
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(output)
    if args.smoke_test:
        import torch

        device = trainer.accelerator.device
        if device.type == "cuda":
            allocated = torch.cuda.max_memory_allocated(device) / 1024**3
            reserved = torch.cuda.max_memory_reserved(device) / 1024**3
            print(f"[{device}] PyTorch peak allocated={allocated:.2f} GiB, "
                  f"peak reserved={reserved:.2f} GiB", flush=True)
    if trainer.is_world_process_zero():
        print(f"GRPO 训练完成：{output}")


if __name__ == "__main__":
    main()
