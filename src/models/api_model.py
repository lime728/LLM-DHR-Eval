"""OpenAI 兼容 API 后端（支持 OpenAI、Azure、第三方兼容服务等）。"""

import logging
import os
import random
import threading
import time
from typing import List, Optional

from .base import BaseLLM

logger = logging.getLogger(__name__)


class _RateLimiter:
    """线程安全的请求速率限制器，按"最小请求间隔"排队。

    rps=2 → min_interval=0.5s，多线程并发调用时每个 acquire 之间至少间隔 0.5s。
    使用单调"下一可发时间戳"调度：N 个线程同时到达时会被排成 0.5s 间隔的队列，
    而非全部挤在同一时刻。
    """

    def __init__(self, rps: float):
        if rps <= 0:
            raise ValueError(f"rate_limit_per_second 必须 > 0，收到 {rps}")
        self._min_interval = 1.0 / rps
        self._lock = threading.Lock()
        self._next_allowed = 0.0  # monotonic clock

    def acquire(self) -> None:
        with self._lock:
            now = time.monotonic()
            if now >= self._next_allowed:
                self._next_allowed = now + self._min_interval
                sleep_for = 0.0
            else:
                sleep_for = self._next_allowed - now
                self._next_allowed += self._min_interval
        if sleep_for > 0:
            time.sleep(sleep_for)


class APIModel(BaseLLM):
    """通过 OpenAI 兼容 API 调用远程模型。

    支持任何实现了 OpenAI Chat Completions 接口的服务，
    包括 OpenAI、Anthropic（via 代理）、各类国产大模型 API 等。
    """

    def __init__(self, cfg: dict):
        super().__init__(cfg)
        self._client = None
        self._model_name: str = ""
        self._rate_limiter: Optional[_RateLimiter] = None
        # fallback：可选备用端点。primary 重试耗尽 / 不可达时切换到此。
        self._fallback_client = None
        self._fallback_rate_limiter: Optional[_RateLimiter] = None
        self._load()

    def _load(self) -> None:
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("请安装 openai 包：pip install openai")

        api_base = self.cfg.get("api_base", "https://api.openai.com/v1")
        api_key = self._resolve_env(self.cfg.get("api_key", ""))
        self._model_name = self.cfg.get("model", "")

        if not api_key:
            raise ValueError(
                f"[{self.name}] 缺少 API Key。"
                "请在 config.yaml 中设置 api_key，或通过环境变量传入（如 ${OPENAI_API_KEY}）"
            )
        if not self._model_name:
            raise ValueError(f"[{self.name}] 缺少 'model' 字段")

        # 某些自建服务（如小红书 MaaS）使用 Azure 风格的 `api-key` 请求头而非
        # `Authorization: Bearer`；同时注入两个头可兼容两种鉴权方式。
        # 若 config 中提供了 `default_headers` 字段，则额外合并用户自定义头。
        extra_headers: dict = dict(self.cfg.get("default_headers") or {})
        if api_key:
            extra_headers.setdefault("api-key", api_key)

        # max_retries=0：禁用 SDK 自带的隐式重试，由本类的显式重试循环统一管控
        # （避免双重重试导致行为难追溯）
        logger.info(f"[{self.name}] 初始化 API 客户端: {api_base}，模型: {self._model_name}")
        self._client = OpenAI(
            base_url=api_base,
            api_key=api_key,
            default_headers=extra_headers if extra_headers else None,
            max_retries=0,
        )

        # cfg.rate_limit_per_second：可选，限制本实例每秒最多发起多少次请求
        # （即 generate() 入口处的全局排队，跨线程共享 — 比 concurrency 更严格）。
        # 与 concurrency 互补：concurrency 限制 in-flight，rate_limit 限制启动节奏。
        rps = self.cfg.get("rate_limit_per_second")
        if rps is not None and float(rps) > 0:
            self._rate_limiter = _RateLimiter(float(rps))
            logger.info(f"[{self.name}] 启用速率限制：{rps} req/s（最小间隔 {1.0/float(rps):.3f}s）")

        # cfg.fallback：可选备用端点配置（dict），结构：
        #   fallback:
        #     api_base: "..."
        #     api_key: "..."                        # 必填；纯转发服务可填 "EMPTY"
        #     default_headers: {...}                # 可选
        #     rate_limit_per_second: 2              # 可选，缺省继承 primary 的 rps
        # primary 在自己的 retry 预算（cfg.max_retries）耗尽后会切到 fallback，
        # fallback 也有同样独立的 retry 预算。两者都失败才向上 raise。
        fallback_cfg = self.cfg.get("fallback")
        if fallback_cfg:
            fb_api_base = fallback_cfg.get("api_base")
            fb_api_key = self._resolve_env(fallback_cfg.get("api_key", ""))
            if not fb_api_base:
                raise ValueError(f"[{self.name}] fallback 缺少 'api_base'")
            if not fb_api_key:
                raise ValueError(f"[{self.name}] fallback 缺少 'api_key'（无鉴权可填 'EMPTY'）")
            fb_headers: dict = dict(fallback_cfg.get("default_headers") or {})
            fb_headers.setdefault("api-key", fb_api_key)
            logger.info(f"[{self.name}] 初始化 fallback 客户端: {fb_api_base}")
            self._fallback_client = OpenAI(
                base_url=fb_api_base,
                api_key=fb_api_key,
                default_headers=fb_headers if fb_headers else None,
                max_retries=0,
            )
            # fallback 限速：显式指定优先，否则继承 primary（同一服务后端，避免压垮）
            fb_rps = fallback_cfg.get("rate_limit_per_second", rps)
            if fb_rps is not None and float(fb_rps) > 0:
                self._fallback_rate_limiter = _RateLimiter(float(fb_rps))
                logger.info(f"[{self.name}/fallback] 启用速率限制：{fb_rps} req/s")

    @staticmethod
    def _resolve_env(value: str) -> str:
        """解析 ${ENV_VAR} 格式的环境变量引用。"""
        if value and value.startswith("${") and value.endswith("}"):
            var_name = value[2:-1]
            resolved = os.environ.get(var_name, "")
            if not resolved:
                logger.warning(f"环境变量 {var_name} 未设置或为空")
            return resolved
        return value

    def _get_generation_kwargs(self) -> dict:
        gen_cfg = self.cfg.get("generation", {})
        kwargs = {}
        for key in ("max_tokens", "temperature", "top_p", "frequency_penalty",
                    "presence_penalty", "n", "stop"):
            if key in gen_cfg:
                kwargs[key] = gen_cfg[key]
        return kwargs

    @staticmethod
    def _is_retriable(exc: Exception) -> bool:
        """判断异常是否值得重试。

        重试：网络错误（连接断开、读超时）、API 5xx（含 500/502/503/504）、429 限流。
        不重试：其他 4xx（400/401/403/404 等），属确定性错误，重试结果不变（如
        prompt 超长 → 400，retry 也是 400），强行重试只浪费配额。
        """
        try:
            from openai import (
                APIConnectionError,
                APIStatusError,
                APITimeoutError,
                RateLimitError,
            )
        except ImportError:
            return False
        if isinstance(exc, (APIConnectionError, APITimeoutError, RateLimitError)):
            return True
        if isinstance(exc, APIStatusError):
            status = getattr(exc, "status_code", None)
            if status is not None and 500 <= status < 600:
                return True
        return False

    def _call_once(self, client, limiter, prompt, gen_kwargs) -> str:
        """单次 API 调用（无重试）。过限速器后直发请求。"""
        if limiter is not None:
            limiter.acquire()
        response = client.chat.completions.create(
            model=self._model_name,
            messages=[{"role": "user", "content": prompt}],
            **gen_kwargs,
        )
        return response.choices[0].message.content or ""

    def generate(self, prompt: str) -> str:
        """调用远端 API 生成。

        单个 attempt 流程：先调 primary，若可重试错（5xx/网络/超时/429）则**立即**
        转 fallback（无退避），fallback 成功即返回；两端都败则计入一次 attempt。
        attempt 之间走指数退避，最多 cfg.max_retries 轮。

        非可重试错（4xx 其它）—— 不论 primary 还是 fallback —— 立即 raise，
        重试结果不变。
        """
        gen_kwargs = self._get_generation_kwargs()
        max_retries = int(self.cfg.get("max_retries", 50))
        base_delay = float(self.cfg.get("retry_base_delay", 5.0))
        max_delay = float(self.cfg.get("retry_max_delay", 30.0))

        for attempt in range(max_retries + 1):
            primary_err = None
            fallback_err = None

            # === step 1: primary ===
            try:
                return self._call_once(self._client, self._rate_limiter, prompt, gen_kwargs)
            except Exception as e:
                if not self._is_retriable(e):
                    logger.error(
                        f"[{self.name}/primary] 不可重试错误（{type(e).__name__}: {e}），"
                        "立即放弃，不切 fallback"
                    )
                    raise
                primary_err = e

            # === step 2: fallback（无 fallback 则跳过）===
            if self._fallback_client is not None:
                p_status = getattr(primary_err, "status_code", "?")
                logger.warning(
                    f"[{self.name}/primary] attempt {attempt + 1}/{max_retries + 1} 失败 "
                    f"({type(primary_err).__name__} status={p_status})，立即试 fallback"
                )
                try:
                    return self._call_once(
                        self._fallback_client, self._fallback_rate_limiter, prompt, gen_kwargs,
                    )
                except Exception as e:
                    if not self._is_retriable(e):
                        logger.error(
                            f"[{self.name}/fallback] 不可重试错误（{type(e).__name__}: {e}），"
                            "立即放弃"
                        )
                        raise
                    fallback_err = e

            # === step 3: 两端都败，判定是否退避后再来一轮 ===
            if fallback_err is not None:
                err_summary = (
                    f"primary={type(primary_err).__name__}(status="
                    f"{getattr(primary_err, 'status_code', '?')}): {primary_err} | "
                    f"fallback={type(fallback_err).__name__}(status="
                    f"{getattr(fallback_err, 'status_code', '?')}): {fallback_err}"
                )
                last_err = fallback_err
            else:
                err_summary = (
                    f"primary={type(primary_err).__name__}(status="
                    f"{getattr(primary_err, 'status_code', '?')}): {primary_err} (无 fallback)"
                )
                last_err = primary_err

            if attempt >= max_retries:
                logger.error(
                    f"[{self.name}] attempt {attempt + 1}/{max_retries + 1} 仍败，"
                    f"重试耗尽：{err_summary}"
                )
                raise last_err

            delay = min(base_delay * (2 ** attempt), max_delay)
            delay *= 1.0 + random.uniform(-0.1, 0.1)
            logger.warning(
                f"[{self.name}] attempt {attempt + 1}/{max_retries + 1} 两端都败"
                f"（{err_summary}），{delay:.1f}s 后再试整个流程"
            )
            time.sleep(delay)

    def generate_batch(self, prompts: List[str]) -> List[str]:
        """并发调用 generate。

        并发度由顶层 cfg.concurrency 控制，默认 8（远端 API 鉴权/限流较敏感，
        默认值低于 vLLM 本地服务）。如远端 5xx/限流频发可调小至 1（退回串行）。
        """
        if not prompts:
            return []
        concurrency = int(self.cfg.get("concurrency", 8))
        if concurrency <= 1 or len(prompts) == 1:
            return [self.generate(p) for p in prompts]
        from concurrent.futures import ThreadPoolExecutor
        max_workers = min(concurrency, len(prompts))
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            return list(ex.map(self.generate, prompts))

    def is_ready(self) -> bool:
        return self._client is not None
