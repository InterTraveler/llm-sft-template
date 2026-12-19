"""把 Alpaca 格式的 JSONL 转成 TRL 需要的 prompt-completion 对话格式。

样本格式（一行一条）：
    {"system": "可选", "instruction": "任务指令", "input": "可选", "output": "期望回答"}
"""

from datasets import load_dataset


def to_prompt_completion(example: dict, system: str = "") -> dict:
    """instruction(+input) 拼成 prompt，output 作为 completion。

    system 优先级：样本内 system > 配置默认值；都为空则不加 system 轮次。
    """
    instruction = (example.get("instruction") or "").strip()
    output = (example.get("output") or "").strip()
    if not instruction or not output:
        raise ValueError(f"样本缺少 instruction 或 output：{example}")

    user = instruction
    if example.get("input"):
        user += "\n" + example["input"].strip()

    system = example.get("system") or system
    prompt = [{"role": "system", "content": system}] if system else []
    prompt.append({"role": "user", "content": user})
    return {
        "prompt": prompt,
        "completion": [{"role": "assistant", "content": output}],
    }


def load_sft_dataset(file_path: str, system: str = ""):
    """加载 JSONL 并转换为 prompt-completion 数据集。"""
    dataset = load_dataset("json", data_files=file_path, split="train")
    return dataset.map(
        to_prompt_completion,
        fn_kwargs={"system": system},
        remove_columns=dataset.column_names,
    )
