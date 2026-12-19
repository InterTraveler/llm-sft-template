"""同一个问题，对比基座模型和微调后（LoRA adapter）的输出。在项目根目录运行：

    python src/compare_infer.py --question "订单显示已签收三天了，但我根本没收到包裹。"
    python src/compare_infer.py --file data/eval.jsonl
    python src/compare_infer.py --question "..." --adapter checkpoints/demo2/adapter

基座和微调用同一份 tokenizer 和同一套解码参数（贪心），只差 adapter。
"""

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from data_utils import to_prompt_completion


def build_messages(question: str, system: str) -> list[dict]:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": question})
    return messages


def generate(model, tokenizer, messages: list[dict], max_new_tokens: int) -> str:
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(
        output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
    )


def load_items(args) -> list[str]:
    items = list(args.question or [])
    if args.file:
        for line in Path(args.file).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            example = to_prompt_completion(json.loads(line), args.system)
            items.append(example["prompt"][-1]["content"])
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="基座 vs 微调 输出对比")
    parser.add_argument("--model", default="models/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--adapter", default="checkpoints/demo/adapter")
    parser.add_argument("--question", action="append", help="问题，可重复传入多个")
    parser.add_argument("--file", help="Alpaca 格式 JSONL，从文件取问题")
    parser.add_argument("--system", default="")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()

    items = load_items(args)
    if not items:
        raise SystemExit("请用 --question 或 --file 提供问题")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()
    print(f"加载模型：{Path(args.model).resolve()}")

    base_results = [
        generate(model, tokenizer, build_messages(q, args.system), args.max_new_tokens)
        for q in items
    ]

    tuned_results = None
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
        model.eval()
        print(f"加载模型：{Path(args.adapter).resolve()}（adapter）")
        tuned_results = [
            generate(model, tokenizer, build_messages(q, args.system), args.max_new_tokens)
            for q in items
        ]

    for index, question in enumerate(items):
        print(f"- 问题：{question}")
        print(f"\n- 基座模型：{base_results[index]}")
        if tuned_results is not None:
            print(f"\n- 微调模型：{tuned_results[index]}")
        print()


if __name__ == "__main__":
    main()
