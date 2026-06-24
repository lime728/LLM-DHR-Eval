from .base import BaseLLM
from .hf_model import HFModel
from .vllm_model import VLLMModel
from .api_model import APIModel


def build_model(cfg: dict) -> BaseLLM:
    """根据配置字典构建对应后端的模型实例。"""
    model_type = cfg.get("type", "").lower()
    if model_type == "hf":
        return HFModel(cfg)
    elif model_type == "vllm":
        return VLLMModel(cfg)
    elif model_type == "api":
        return APIModel(cfg)
    else:
        raise ValueError(f"不支持的模型类型: {model_type!r}，请使用 hf / vllm / api")


__all__ = ["BaseLLM", "HFModel", "VLLMModel", "APIModel", "build_model"]
