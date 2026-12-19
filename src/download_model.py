"""把 Hugging Face 模型下载到项目根目录的 models/ 下。

    python src/download_model.py                     # 默认 Qwen/Qwen2.5-0.5B-Instruct，国内镜像
    python src/download_model.py --official          # 官方源
    python src/download_model.py --model Qwen/Qwen2.5-1.5B-Instruct --local-dir models/qwen15b

依赖：pip install huggingface_hub
"""

import argparse
import inspect
import os
from pathlib import Path

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_ENDPOINT = "https://hf-mirror.com"   # 国内镜像
OFFICIAL_ENDPOINT = "https://huggingface.co"  # 官方源

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"


def resolve_local_dir(local_dir: str | None, model: str) -> Path:
    if not local_dir:
        return MODELS_DIR / model.split("/")[-1]
    path = Path(local_dir)
    return path if path.is_absolute() else PROJECT_ROOT / path


def main() -> None:
    parser = argparse.ArgumentParser(description="下载 Hugging Face 模型到本地目录")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="HF 模型名，默认 %(default)s")
    parser.add_argument(
        "--local-dir",
        default=None,
        help="下载目标目录，默认 项目根目录/models/<模型名最后一段>；相对路径按项目根目录算",
    )
    parser.add_argument("--revision", default=None, help="分支或提交，默认 main")
    parser.add_argument(
        "--endpoint",
        default=DEFAULT_ENDPOINT,
        help=f"下载源，默认 {DEFAULT_ENDPOINT}（国内镜像）",
    )
    parser.add_argument(
        "--official",
        action="store_true",
        help=f"改用官方源 {OFFICIAL_ENDPOINT}",
    )
    args = parser.parse_args()

    endpoint = OFFICIAL_ENDPOINT if args.official else args.endpoint
    target = resolve_local_dir(args.local_dir, args.model)

    # 必须在导入 huggingface_hub 之前设置
    os.environ["HF_ENDPOINT"] = endpoint

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise SystemExit("缺少依赖，请先执行：pip install huggingface_hub")

    target.mkdir(parents=True, exist_ok=True)
    print(f"下载源：{endpoint}")
    print(f"开始下载 {args.model} -> {target}")

    kwargs = {
        "repo_id": args.model,
        "revision": args.revision,
        "local_dir": str(target),
    }
    # 老版本只认 HF_ENDPOINT
    if "endpoint" in inspect.signature(snapshot_download).parameters:
        kwargs["endpoint"] = endpoint

    try:
        path = snapshot_download(**kwargs)
    except Exception as exc:
        print(f"下载失败：{exc}")
        print("可重跑同一条命令续传；镜像不通时换源再试：")
        print("  python src/download_model.py --official")
        print("  python src/download_model.py --endpoint https://hf-mirror.com")
        raise SystemExit(1)

    print(f"模型已下载到 {path}")
    try:
        relative = target.relative_to(PROJECT_ROOT).as_posix()
        print(f"离线使用时把 --model 或配置里的 model 指向：{relative}（在项目根目录运行时）")
    except ValueError:
        print(f"离线使用时把 --model 或配置里的 model 指向：{target}")


if __name__ == "__main__":
    main()
