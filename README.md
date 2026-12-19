# llm-sft-template

LoRA + TRL 的最小指令微调脚手架，换配置和数据即可接入新领域。

## 目录

```
configs/default_sft.yaml   模型 / 数据 / LoRA / 训练超参
data/train.jsonl           训练集（Alpaca 格式）
data/eval.jsonl            评测集
src/data_utils.py          Alpaca → prompt-completion
src/download_model.py      下载基座模型
src/train_sft.py           LoRA 训练
src/compare_infer.py       同一问题对比基座与微调输出
src/merge_lora.py          合并 LoRA，导出全量模型
tests/                     单元测试
```

## 环境

```bash
pip install -r requirements.txt      # torch 按自己的 CUDA 版本装
```

国内网络加载模型前先关掉 Hub 内核，否则会报 `kernels-community/rotary` 信任校验失败：

```bash
export USE_HUB_KERNELS=NO            # Windows: $env:USE_HUB_KERNELS = 'NO'
```

## 流程

```bash
# 下载基座模型（默认国内镜像，落到 models/）
python src/download_model.py

# 训练
python src/train_sft.py --config configs/default_sft.yaml

# 基于已有 adapter 继续训练，output_dir 换新目录，避免覆盖旧结果
python src/train_sft.py --config configs/default_sft.yaml --init-adapter checkpoints/demo/adapter

# 对比推理
python src/compare_infer.py --file data/eval.jsonl

# 合并导出全量模型
python src/merge_lora.py --model models/Qwen2.5-0.5B-Instruct \
    --adapter checkpoints/demo/adapter --output merged/domain-model
```

## 数据格式

```json
{"system": "可选，角色设定", "instruction": "任务指令", "input": "可选，补充上下文", "output": "期望回答"}
```

`system` 缺省时用配置里的 `system`；两者都为空则不加 system 轮次。

## 显存

0.5B + LoRA 实测（GTX 1060 6GB）：权重 fp32 约 1.9GB，激活约 5MB/token，LoRA 梯度与优化器状态约 0.1GB。batch 4 × 128 token 已接近上限，长序列加 `gradient_checkpointing: true` 或减小 batch。

- 配置里 `use_cpu: true` 为纯 CPU 训练，有 GPU 时改成 `false`。
- bf16 训练需要 Ampere 及以上，GTX 1060 这类老卡保持 `bf16: false`。

## 调参

- 训练按 epoch 打印 `eval_loss`，用于判断是否过拟合。
- 先动 `learning_rate`（LoRA 常用 1e-4 ~ 2e-4）和 `num_train_epochs`。
- 示例数据只有 12 条，只够验证流程跑通和输出格式被学会，稳定效果需要几百条以上真实数据。

## 测试

```bash
pytest
```
