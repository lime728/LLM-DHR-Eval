"""抽象基类，定义所有模型后端的统一接口。"""

from abc import ABC, abstractmethod
from typing import List


class BaseLLM(ABC):
    """所有模型后端的抽象基类。

    子类需实现 `generate` 和 `generate_batch` 方法。
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.name: str = cfg.get("name", "unnamed")
        self.model_type: str = cfg.get("type", "")

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """对单条 prompt 执行推理，返回生成文本。

        Args:
            prompt: 输入文本

        Returns:
            模型生成的文本（不含输入部分）
        """

    def generate_batch(self, prompts: List[str]) -> List[str]:
        """对一批 prompts 执行推理，返回生成文本列表。

        默认实现为逐条调用 `generate`；子类可重写以支持真正的批量推理。

        Args:
            prompts: 输入文本列表

        Returns:
            与输入一一对应的生成文本列表
        """
        return [self.generate(p) for p in prompts]

    @abstractmethod
    def is_ready(self) -> bool:
        """检查模型是否已加载就绪。"""

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r}, type={self.model_type!r})"
