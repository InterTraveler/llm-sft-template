"""LoRA 指令微调。在项目根目录运行：

    python src/train_sft.py --config configs/default_sft.yaml
    python src/train_sft.py --config configs/default_sft.yaml \
        --init-adapter checkpoints/demo/adapter          # 基于已有 adapter 继续训练

数据里的 prompt/completion 由 SFTTrainer 自动套用基座的 chat template，
并且只对 completion 部分计算 loss。
"""

import argparse
from pathlib import Path

import torch
import yaml
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM
from trl import SFTConfig, SFTTrainer

from data_utils import load_sft_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA SFT 训练")
    parser.add_argument("--config", default="configs/default_sft.yaml")
    parser.add_argument("--init-adapter", help="基于已有 LoRA adapter 继续训练")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    data_cfg = cfg["data"]
    print(f"加载模型：{Path(cfg['model']).resolve()}")

    model = cfg["model"]
    peft_config = LoraConfig(**cfg["lora"])
    if args.init_adapter:
        base = AutoModelForCausalLM.from_pretrained(cfg["model"], dtype=torch.bfloat16)
        model = PeftModel.from_pretrained(base, args.init_adapter, is_trainable=True)
        peft_config = None
        print(f"基于已有 adapter 继续训练：{Path(args.init_adapter).resolve()}")

    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(
            model_init_kwargs={"dtype": torch.bfloat16},
            max_length=data_cfg["max_length"],
            **cfg["train"],  # 其余超参原样传给 SFTConfig
        ),
        train_dataset=load_sft_dataset(data_cfg["train_file"], cfg["system"]),
        eval_dataset=(
            load_sft_dataset(data_cfg["eval_file"], cfg["system"])
            if data_cfg.get("eval_file")
            else None
        ),
        peft_config=peft_config,
    )

    trainer.train()

    adapter_dir = f"{cfg['train']['output_dir']}/adapter"
    trainer.save_model(adapter_dir)  # PEFT 训练时只保存 adapter 和 tokenizer
    print(f"LoRA adapter 已保存到 {adapter_dir}")


if __name__ == "__main__":
    main()
