import pytest

from src.data_utils import to_prompt_completion


def test_prompt_and_completion():
    result = to_prompt_completion(
        {"instruction": "解释概念", "input": "补充上下文", "output": "答案"}
    )
    assert result["prompt"] == [{"role": "user", "content": "解释概念\n补充上下文"}]
    assert result["completion"] == [{"role": "assistant", "content": "答案"}]


def test_system_priority():
    example = {"instruction": "问题", "output": "回答"}
    default = to_prompt_completion(example, system="默认角色")["prompt"][0]
    own = to_prompt_completion({**example, "system": "样本角色"}, "默认角色")["prompt"][0]
    assert default == {"role": "system", "content": "默认角色"}
    assert own == {"role": "system", "content": "样本角色"}
    assert to_prompt_completion(example)["prompt"][0]["role"] == "user"


def test_missing_output_raises():
    with pytest.raises(ValueError):
        to_prompt_completion({"instruction": "问题", "output": "  "})
