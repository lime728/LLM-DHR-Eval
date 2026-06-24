"""HuggingFace transformers 本地加载后端。"""

import dataclasses
import logging
import os
import sys
from typing import List, Optional

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from .base import BaseLLM

logger = logging.getLogger(__name__)


def _patch_dynamic_cache_get_usable_length() -> None:
    """新版 transformers 把 ``DynamicCache.get_usable_length`` 改名为 ``get_seq_length``，
    Phi-3-small 等较老的 trust_remote_code 模型仍调用旧名，导致前向报 AttributeError。
    给 DynamicCache 补一个等价 alias。幂等。
    """
    try:
        from transformers.cache_utils import DynamicCache
    except ImportError:
        return
    if hasattr(DynamicCache, "get_usable_length"):
        return

    def get_usable_length(self, new_seq_length: int = 0, layer_idx: int = 0) -> int:
        return self.get_seq_length(layer_idx)

    DynamicCache.get_usable_length = get_usable_length
    logger.info("[hf_model] 已为 transformers.DynamicCache 补 get_usable_length 兼容方法")


# 模块加载时就 patch DynamicCache，避免运行时偶发触发
_patch_dynamic_cache_get_usable_length()


def _patch_remote_code_strict_dataclasses() -> None:
    """修复部分 trust_remote_code 模型在新版 transformers 下加载失败的问题。

    典型代表：Phi-3-small-128k-instruct。它自带的 ``LongRopeConfig.from_dict``
    会在 ``rope_scaling`` 出现 dataclass 未声明的 key 时直接 raise；而较新版本的
    transformers 会在 PretrainedConfig 处理 rope 配置时注入 ``rope_type`` 等额外
    key，导致模型构造阶段崩溃（``ValueError: Unrecognized keys in config_dict``）。

    本函数扫描 ``sys.modules`` 中已经被 trust_remote_code 加载进来的自定义模块，
    给所有形如 ``LongRopeConfig`` 的 dataclass 套一层 ``from_dict`` 包装：先按
    dataclass 字段过滤 config_dict 再下发，等价于"忽略未知 key"。重复调用幂等。

    幂等通过类属性 ``_dhr_lenient_from_dict`` 标记。
    """
    for name, mod in list(sys.modules.items()):
        if "transformers_modules" not in name or mod is None:
            continue
        cls = getattr(mod, "LongRopeConfig", None)
        if cls is None or getattr(cls, "_dhr_lenient_from_dict", False):
            continue
        try:
            field_names = {f.name for f in dataclasses.fields(cls)}
        except TypeError:
            continue  # 不是 dataclass，跳过

        original = cls.from_dict  # bound classmethod

        def lenient_from_dict(klass, config_dict, _orig=original, _fields=field_names):
            cleaned = {k: v for k, v in config_dict.items() if k in _fields}
            dropped = set(config_dict.keys()) - _fields
            if dropped:
                logger.warning(
                    f"[hf_model] {klass.__name__}.from_dict 忽略未识别 key: {sorted(dropped)}"
                )
            return _orig.__func__(klass, cleaned)

        cls.from_dict = classmethod(lenient_from_dict)
        cls._dhr_lenient_from_dict = True
        logger.info(f"[hf_model] 已 patch {cls.__module__}.{cls.__name__}.from_dict")


class HFModel(BaseLLM):
    """使用 HuggingFace transformers 在本地加载并运行模型。

    多卡支持：
      - 在 config 中指定 gpus 列表（如 [0, 1, 2, 3]），将设置 CUDA_VISIBLE_DEVICES
        并使用 device_map="auto"，由 accelerate 自动完成张量并行切分。
      - 未指定 gpus 时，沿用 device 字段（如 cuda:0 / auto / cpu）。
    """

    def __init__(self, cfg: dict):
        super().__init__(cfg)
        self._model = None
        self._tokenizer = None
        self._load()

    def _load(self) -> None:
        path = self.cfg.get("path")
        if not path:
            raise ValueError(f"[{self.name}] 缺少 'path' 字段（HF 本地模型需指定权重路径）")

        gpus: Optional[List[int]] = self.cfg.get("gpus")
        if gpus:
            # 将 CUDA_VISIBLE_DEVICES 限定到指定 GPU，使用 device_map="auto" 让
            # accelerate 自动完成跨卡切分（流水线并行 / 张量并行）
            cuda_visible = ",".join(str(g) for g in gpus)
            os.environ["CUDA_VISIBLE_DEVICES"] = cuda_visible
            device_map = "auto"
            logger.info(
                f"[{self.name}] 多卡模式：CUDA_VISIBLE_DEVICES={cuda_visible}，device_map=auto"
            )
        else:
            device_map = self.cfg.get("device", "auto")

        dtype_str = self.cfg.get("dtype", "auto")
        dtype_map = {
            "auto": "auto",
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        torch_dtype = dtype_map.get(dtype_str, "auto")

        logger.info(
            f"[{self.name}] 正在加载 HF 模型: {path}"
            f"（device_map={device_map}, dtype={dtype_str}）"
        )

        # 先加载 config，目的是触发 trust_remote_code 把自定义模型代码注册到 sys.modules
        # 之后才能 monkey-patch 自定义 dataclass（如 Phi-3-small 的 LongRopeConfig）
        AutoConfig.from_pretrained(path, trust_remote_code=True)
        _patch_remote_code_strict_dataclasses()

        self._tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        self._model = AutoModelForCausalLM.from_pretrained(
            path,
            torch_dtype=torch_dtype,
            device_map=device_map,
            trust_remote_code=True,
        )
        self._model.eval()
        logger.info(f"[{self.name}] 模型加载完成")

    def _get_generation_kwargs(self) -> dict:
        gen_cfg = self.cfg.get("generation", {})
        kwargs = {}
        for key in (
            "max_new_tokens", "temperature", "do_sample", "top_p", "top_k",
            "repetition_penalty", "num_beams",
        ):
            if key in gen_cfg:
                kwargs[key] = gen_cfg[key]
        # 贪心解码时去掉采样参数，避免 transformers 警告
        if not kwargs.get("do_sample", True):
            kwargs.pop("temperature", None)
            kwargs.pop("top_p", None)
        return kwargs

    def generate(self, prompt: str) -> str:
        inputs = self._tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(self._model.device) for k, v in inputs.items()}
        gen_kwargs = self._get_generation_kwargs()

        with torch.no_grad():
            output_ids = self._model.generate(**inputs, **gen_kwargs)

        input_len = inputs["input_ids"].shape[1]
        new_ids = output_ids[0][input_len:]
        return self._tokenizer.decode(new_ids, skip_special_tokens=True)

    def generate_batch(self, prompts: List[str]) -> List[str]:
        if not prompts:
            return []

        self._tokenizer.padding_side = "left"
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        inputs = self._tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        inputs = {k: v.to(self._model.device) for k, v in inputs.items()}
        gen_kwargs = self._get_generation_kwargs()

        with torch.no_grad():
            output_ids = self._model.generate(**inputs, **gen_kwargs)

        results = []
        input_len = inputs["input_ids"].shape[1]
        for ids in output_ids:
            new_ids = ids[input_len:]
            text = self._tokenizer.decode(new_ids, skip_special_tokens=True)
            results.append(text)
        return results

    def is_ready(self) -> bool:
        return self._model is not None and self._tokenizer is not None
