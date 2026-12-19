"""把 LoRA adapter 合并进基座，导出标准 HF 全量模型（供 vLLM / Ollama 等加载）。

    python src/merge_lora.py --model models/Qwen2.5-0.5B-Instruct \
        --adapter checkpoints/demo/adapter --output merged/domain-model
"""

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="合并 LoRA 并导出全量模型")
    parser.add_argument("--model", required=True, help="基座模型名或路径")
    parser.add_argument("--adapter", required=True, help="训练输出的 adapter 目录")
    parser.add_argument("--output", required=True, help="合并后模型的导出目录")
    args = parser.parse_args()

    print(f"加载模型：{Path(args.model).resolve()}")

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    merged = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    merged.save_pretrained(args.output)
    AutoTokenizer.from_pretrained(args.model).save_pretrained(args.output)
    print(f"全量模型已导出到 {args.output}")


if __name__ == "__main__":
    main()
