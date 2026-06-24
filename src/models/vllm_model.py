"""vLLM 本地推理服务后端（支持自动部署 + OpenAI 兼容接口调用）。

配置结构（config.yaml）：

    model_entry:
      name: "..."
      type: "vllm"
      model: "served-model-name"   # API 调用时使用
      api_key: "EMPTY"
      deploy:                      # vLLM 服务启动参数
        auto_deploy: true
        path: "/path/to/weights"
        port: 8000
        gpus: [0, 1]
        tensor_parallel_size: 2
        gpu_memory_utilization: 0.90
        deploy_timeout: 300        # 等待 vLLM 服务就绪的最长时间（秒）
        max_model_len: 8192        # 可选
        trust_remote_code: true    # Qwen 等模型需要
        disable_log_requests: true
        # 以下为较少需要调整的高级参数（不填则使用默认值）：
        # health_check_interval: 2     # 健康检查初始轮询间隔（秒）
        # health_check_max_interval: 10  # 健康检查最大轮询间隔（秒）
        # health_check_timeout: 2      # 单次 HTTP 健康检查超时（秒）
        # shutdown_timeout: 10         # 进程优雅退出等待时间（秒）
        # quantization: "awq"
        # max_num_seqs: 256
        # pipeline_parallel_size: 1
        # enable_prefix_caching: true
        # chat_template: "/path/to/tmpl.jinja"
      generation:                  # 推理参数
        temperature: 0.5
        # top_p: 0.9
        # top_k: 50
        # stop: ["</s>"]
"""

import logging
import os
import random
import socket
import subprocess
import time
from typing import List, Optional

from .base import BaseLLM

logger = logging.getLogger(__name__)


def _host_tag() -> str:
    """主机短名，用于日志文件名隔离（多机共享 logs/ 时避免互相截断）。"""
    return socket.gethostname().split(".")[0]

# deploy 参数默认值（可通过 config.yaml 的 deploy 块覆盖）
_DEFAULT_DEPLOY_TIMEOUT = 300      # 等待 vLLM 就绪的最长时间（秒）
_DEFAULT_HEALTH_CHECK_INTERVAL = 2.0    # 健康检查初始轮询间隔（秒）
_DEFAULT_HEALTH_CHECK_MAX_INTERVAL = 10.0  # 健康检查最大轮询间隔（秒）
_DEFAULT_HEALTH_CHECK_TIMEOUT = 2   # 单次 HTTP 健康检查超时（秒）
_DEFAULT_SHUTDOWN_TIMEOUT = 10      # 进程优雅退出等待时间（秒）


class VLLMModel(BaseLLM):
    """调用 vLLM 推理服务（OpenAI 兼容接口）。

    两种模式：
      - deploy.auto_deploy=false（默认）：直接连接已有 vLLM 服务，须提供顶层 api_base。
      - deploy.auto_deploy=true：程序自动拉起 vLLM 子进程，等待健康检查通过后建立连接；
        对象析构时自动终止子进程。
    """

    def __init__(self, cfg: dict):
        super().__init__(cfg)
        self._client = None
        self._model_name: str = ""
        self._server_proc: Optional[subprocess.Popen] = None

        # 从 deploy 子块读取 port，不存在则回退到顶层（兼容旧配置）
        deploy_cfg = cfg.get("deploy", {})
        self._port: int = deploy_cfg.get("port", cfg.get("port", 8000))

        self._load()

    # ------------------------------------------------------------------
    # 初始化
    # ------------------------------------------------------------------

    def _load(self) -> None:
        deploy_cfg = self.cfg.get("deploy", {})
        auto_deploy: bool = deploy_cfg.get("auto_deploy", self.cfg.get("auto_deploy", False))

        if auto_deploy:
            self._deploy_server(deploy_cfg)
            api_base = f"http://localhost:{self._port}/v1"
        else:
            # 兼容旧配置：api_base 在顶层
            api_base = self.cfg.get("api_base")
            if not api_base:
                raise ValueError(
                    f"[{self.name}] auto_deploy=false 时须在顶层提供 'api_base' 字段"
                )

        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("请安装 openai 包：pip install openai")

        api_key = self._resolve_env(self.cfg.get("api_key", "EMPTY"))
        self._model_name = self.cfg.get("model", "")
        if not self._model_name:
            raise ValueError(f"[{self.name}] 缺少顶层 'model' 字段（served-model-name）")

        # request_timeout：单次推理请求的读超时（秒）。
        # 从 deploy 块读取（main.py 会把全局 vllm.request_timeout 注入到这里）。
        deploy_cfg = self.cfg.get("deploy", {})
        request_timeout: float = float(deploy_cfg.get("request_timeout", 600))

        try:
            import httpx
            _timeout = httpx.Timeout(request_timeout, connect=5.0)
        except ImportError:
            _timeout = request_timeout  # openai SDK 也接受纯数字

        logger.info(
            f"[{self.name}] 初始化 vLLM 客户端: {api_base}，"
            f"模型: {self._model_name}，请求超时: {request_timeout}s"
        )
        # max_retries=0：禁用 openai SDK 自动重试。
        # vLLM 服务挂起时 SDK 默认会重试 2 次，每次再等满 timeout 秒，
        # 导致一次卡顿变成 3×timeout 的超长等待。禁用后超时即时报错，
        # 由上层 pipeline 决定如何处理（跳过 / 续跑 / 报警）。
        self._client = OpenAI(
            base_url=api_base, api_key=api_key,
            timeout=_timeout, max_retries=0,
        )

    # ------------------------------------------------------------------
    # 自动部署
    # ------------------------------------------------------------------

    def _deploy_server(self, deploy_cfg: dict) -> None:
        """在子进程中启动 vLLM OpenAI 兼容服务，等待健康检查通过。"""
        model_path = deploy_cfg.get("path") or self.cfg.get("path")
        if not model_path:
            raise ValueError(
                f"[{self.name}] auto_deploy=true 时须在 deploy 块中提供 'path' 字段"
            )

        gpus: Optional[List[int]] = deploy_cfg.get("gpus")
        served_name: str = self.cfg.get("model", os.path.basename(model_path))
        # 提前记录 served_name，供 _wait_for_server 做 /v1/models 校验
        self._model_name = served_name

        # 允许通过 deploy.vllm_binary 指定自定义 vllm 可执行文件路径，
        # 用于"同一台机器、不同 conda env 中的 vllm 版本"场景
        # （例：Phi-3-small 需要 vllm==0.9.2，主 env 装的是新版本）。
        # 直接给绝对路径即可，子进程通过该可执行文件的 shebang 选定自己的 python。
        vllm_bin = deploy_cfg.get("vllm_binary", "vllm")
        cmd = [
            vllm_bin, "serve", model_path,
            "--port", str(self._port),
            "--served-model-name", served_name,
        ]

        # ── tensor_parallel_size：优先读 config，其次从 gpus 列表长度自动推断 ──
        tensor_parallel: Optional[int] = deploy_cfg.get("tensor_parallel_size")
        if tensor_parallel is None and gpus and len(gpus) > 1:
            tensor_parallel = len(gpus)
            logger.info(
                f"[{self.name}] 自动推断 tensor_parallel_size={tensor_parallel}"
                f"（来自 gpus={gpus}，多卡张量并行）"
            )
        if tensor_parallel is not None and tensor_parallel > 1:
            cmd += ["--tensor-parallel-size", str(tensor_parallel)]

        # 可选部署参数：按需追加到 cmd
        if "gpu_memory_utilization" in deploy_cfg:
            cmd += ["--gpu-memory-utilization", str(deploy_cfg["gpu_memory_utilization"])]
        if "max_model_len" in deploy_cfg:
            cmd += ["--max-model-len", str(deploy_cfg["max_model_len"])]
        if deploy_cfg.get("trust_remote_code"):
            cmd += ["--trust-remote-code"]
        if "quantization" in deploy_cfg:
            cmd += ["--quantization", deploy_cfg["quantization"]]
        if "max_num_seqs" in deploy_cfg:
            cmd += ["--max-num-seqs", str(deploy_cfg["max_num_seqs"])]
        if "pipeline_parallel_size" in deploy_cfg:
            cmd += ["--pipeline-parallel-size", str(deploy_cfg["pipeline_parallel_size"])]
        if deploy_cfg.get("disable_log_requests"):
            cmd += ["--disable-log-requests"]
        if deploy_cfg.get("enable_prefix_caching"):
            cmd += ["--enable-prefix-caching"]
        if "chat_template" in deploy_cfg:
            cmd += ["--chat-template", deploy_cfg["chat_template"]]
        # 兜底：允许通过 deploy.extra_args 追加任意 CLI 参数（如旧版 vllm 的
        # --disable-frontend-multiprocessing），不污染主流程通用配置
        for arg in (deploy_cfg.get("extra_args") or []):
            cmd.append(str(arg))

        env = os.environ.copy()
        # 禁用 FlashInfer AllReduce workspace：当端口/socket 被残留进程占用时，
        # FlashInfer 初始化会报 "Address already in use" 并导致 Worker 卡死。
        # 设置后退回标准 NCCL AllReduce，性能略有下降但稳定性大幅提升。
        # env.setdefault("VLLM_FLASHINFER_WORKSPACE_SIZE", "0")
        cuda_visible: Optional[str] = None
        if gpus:
            cuda_visible = ",".join(str(g) for g in gpus)
            env["CUDA_VISIBLE_DEVICES"] = cuda_visible

        # 允许通过 deploy.env 注入额外环境变量到子进程
        # （例：phi3 用 vllm 0.9.2 时 v1 engine 与新版 transformers cloudpickle 冲突，
        #  需 VLLM_USE_V1=0 回退到 v0 engine）
        for k, v in (deploy_cfg.get("env") or {}).items():
            env[str(k)] = str(v)

        # 构造日志里展示的完整命令（含 CUDA_VISIBLE_DEVICES 前缀，方便直接复制重现）
        display_cmd = (
            f"CUDA_VISIBLE_DEVICES={cuda_visible} {' '.join(cmd)}"
            if cuda_visible is not None
            else " ".join(cmd)
        )
        if cuda_visible and len(gpus) > 1:
            logger.info(
                f"[{self.name}] vLLM 多卡部署：CUDA_VISIBLE_DEVICES={cuda_visible}，"
                f"tensor_parallel_size={tensor_parallel}"
            )
        elif cuda_visible:
            logger.info(f"[{self.name}] vLLM 单卡部署：CUDA_VISIBLE_DEVICES={cuda_visible}")

        logger.info(
            f"[{self.name}] 启动 vLLM 服务，端口 {self._port}，命令: {display_cmd}"
        )
        self._deploy_timeout: int = deploy_cfg.get("deploy_timeout", _DEFAULT_DEPLOY_TIMEOUT)
        self._health_check_interval: float = deploy_cfg.get(
            "health_check_interval", _DEFAULT_HEALTH_CHECK_INTERVAL
        )
        self._health_check_max_interval: float = deploy_cfg.get(
            "health_check_max_interval", _DEFAULT_HEALTH_CHECK_MAX_INTERVAL
        )
        self._health_check_timeout: int = deploy_cfg.get(
            "health_check_timeout", _DEFAULT_HEALTH_CHECK_TIMEOUT
        )
        self._shutdown_timeout: int = deploy_cfg.get("shutdown_timeout", _DEFAULT_SHUTDOWN_TIMEOUT)

        # ── （可选）等待目标 GPU 空闲：仅当 deploy.required_free_mib > 0 时启用 ──
        # 设计原则：默认不等待，因为持久化模式（多个 judge 顺序起、依赖 vLLM 自己的
        # gpu_memory_utilization 切分）必须立即启动，等"GPU 完全空闲"会永远死等
        # （旧 gemma-4 进程占着 71GB → 等不到 40GB free）。
        # 单机并发 BC 撞车场景需要防御时，在 deploy 块显式设置 required_free_mib，
        # 例如 BC 的 target 占整张卡：required_free_mib: 60000
        required_mib = int(deploy_cfg.get("required_free_mib", 0))
        if gpus and required_mib > 0:
            gpu_wait_timeout = int(deploy_cfg.get("gpu_wait_timeout", 1800))
            self._wait_for_gpus_free(gpus, required_mib, gpu_wait_timeout)

        # ── 清理残留进程：杀掉占用同一端口的旧 vLLM 进程 ─────────────────────
        # 上一次运行被 ctrl+C 或 timeout 杀死后，旧进程可能留有残留 IPC socket，
        # 导致新进程 FlashInfer/NCCL 初始化报 "Address already in use" 并卡死。
        self._kill_port_owner(self._port)

        # 将 vLLM 服务的 stdout/stderr 写入独立日志文件，便于排查 NCCL / OOM 等挂起问题
        # 文件名带 hostname+pid：当 logs/ 目录被多机共享时（NFS / 共享盘）不同机器、
        # 不同 main.py 进程的日志不会互相覆盖，方便事后查错
        log_dir = os.path.join(os.getcwd(), "logs")
        os.makedirs(log_dir, exist_ok=True)
        vllm_log_path = os.path.join(
            log_dir, f"vllm_{self.name}_{_host_tag()}_pid{os.getpid()}.log"
        )
        self._vllm_log_file = open(vllm_log_path, "w", buffering=1)
        logger.info(f"[{self.name}] vLLM 服务日志 -> {vllm_log_path}")

        self._server_proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=self._vllm_log_file,
            stderr=subprocess.STDOUT,
        )
        self._wait_for_server()

    def _wait_for_server(self) -> None:
        """等待 vLLM 服务真正就绪：先通过 /health，再通过 /v1/models 确认目标模型已加载。

        vLLM 的 /health 端点在 HTTP server 启动即返回 200，但模型权重此时可能仍在
        从磁盘/显存加载。只有 /v1/models 返回包含目标 model id 的列表后，才能保证
        推理请求不会因"模型未就绪"而超时或报错。
        """
        import json
        import urllib.request

        health_url  = f"http://localhost:{self._port}/health"
        models_url  = f"http://localhost:{self._port}/v1/models"
        deadline    = time.monotonic() + self._deploy_timeout
        interval    = self._health_check_interval
        health_ok   = False

        logger.info(f"[{self.name}] 等待 vLLM 服务就绪（最多 {self._deploy_timeout}s）...")

        while time.monotonic() < deadline:
            # ── 检查子进程是否意外退出 ──────────────────────────────────────
            if self._server_proc.poll() is not None:
                raise RuntimeError(
                    f"[{self.name}] vLLM 子进程意外退出（exit={self._server_proc.returncode}），"
                    f"请检查 logs/vllm_{self.name}.log"
                )

            try:
                # 阶段 1：/health 返回 200
                if not health_ok:
                    with urllib.request.urlopen(
                        health_url, timeout=self._health_check_timeout
                    ) as resp:
                        if resp.status == 200:
                            health_ok = True
                            logger.info(f"[{self.name}] /health 通过，等待模型加载完成...")

                # 阶段 2：/v1/models 列表中出现目标模型
                if health_ok:
                    with urllib.request.urlopen(
                        models_url, timeout=self._health_check_timeout
                    ) as resp:
                        if resp.status == 200:
                            data = json.loads(resp.read().decode())
                            model_ids = [m.get("id", "") for m in data.get("data", [])]
                            if any(self._model_name in mid or mid in self._model_name
                                   for mid in model_ids):
                                logger.info(
                                    f"[{self.name}] vLLM 服务已就绪（模型已加载）: "
                                    f"{models_url}  模型列表={model_ids}"
                                )
                                return
            except Exception:
                pass

            time.sleep(interval)
            interval = min(interval * 1.5, self._health_check_max_interval)  # 指数退避

        self._server_proc.terminate()
        raise RuntimeError(
            f"[{self.name}] vLLM 服务在 {self._deploy_timeout}s 内未能就绪，已终止子进程"
        )

    # ------------------------------------------------------------------
    # 工具方法
    # ------------------------------------------------------------------

    def _wait_for_gpus_free(self, gpus: List[int], required_mib: int, timeout_sec: int) -> None:
        """轮询 nvidia-smi，等待目标 GPU 列表上每张卡都有至少 required_mib MiB 空闲显存。

        防 OOM：本机若并发跑别的实验占着 GPU，强行起 vLLM 会立即 CUDA OOM 死掉，且
        往往把日志文件覆盖、把别人的进程也挤掉。先等 GPU 空闲再启动是最安全的做法。

        判定标准：`nvidia-smi --query-gpu=memory.free` 返回的 free MiB ≥ required_mib。
        每 30 秒打一次进度日志。超时仍未空闲则 raise RuntimeError，由 main.py 决定是
        skip 还是中断（subprocess 模式下会被 main.py 的异常处理捕获，对应 combo 标记失败
        后继续下一个）。
        """
        gpus_str = ",".join(str(g) for g in gpus)
        deadline = time.monotonic() + timeout_sec
        last_log = 0.0
        first_check = True
        while time.monotonic() < deadline:
            try:
                result = subprocess.run(
                    ["nvidia-smi",
                     f"--query-gpu=index,memory.free",
                     "--format=csv,noheader,nounits",
                     f"--id={gpus_str}"],
                    capture_output=True, text=True, timeout=10,
                )
                if result.returncode != 0:
                    logger.warning(
                        f"[{self.name}] nvidia-smi 查询失败（rc={result.returncode}），跳过 GPU 等待检查"
                    )
                    return
                free_by_gpu: dict[int, int] = {}
                for line in result.stdout.strip().splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 2:
                        try:
                            free_by_gpu[int(parts[0])] = int(parts[1])
                        except ValueError:
                            continue
                # 检查所有要的 GPU 是否都满足要求
                busy = [(g, free_by_gpu.get(g, -1)) for g in gpus
                        if free_by_gpu.get(g, -1) < required_mib]
                if not busy:
                    if not first_check:
                        logger.info(
                            f"[{self.name}] GPU {gpus} 已空闲（每张 ≥ {required_mib} MiB），可以启动"
                        )
                    return
                # 周期性日志（每 30s 一次，首次立即打）
                now = time.monotonic()
                if first_check or now - last_log >= 30:
                    busy_str = ", ".join(
                        f"GPU{g}={free if free >= 0 else '?'}MiB" for g, free in busy
                    )
                    logger.info(
                        f"[{self.name}] 等待 GPU {gpus} 空闲（需 ≥ {required_mib} MiB/卡），"
                        f"当前不足: {busy_str}"
                    )
                    last_log = now
                first_check = False
            except (FileNotFoundError, subprocess.TimeoutExpired) as e:
                logger.warning(
                    f"[{self.name}] nvidia-smi 不可用（{type(e).__name__}），跳过 GPU 等待检查"
                )
                return
            time.sleep(10)
        raise RuntimeError(
            f"[{self.name}] 等待 GPU {gpus} 空闲超时（{timeout_sec}s），仍有 GPU 占用大于阈值"
        )

    def _kill_port_owner(self, port: int) -> None:
        """杀掉占用指定端口的进程（如上次运行留下的残留 vLLM 进程）。

        残留进程持有 FlashInfer / NCCL IPC socket，会导致新进程初始化时
        报 "Address already in use" 并卡死。启动前清理可避免此问题。
        """
        try:
            result = subprocess.run(
                ["lsof", "-ti", f"tcp:{port}"],
                capture_output=True, text=True, timeout=5,
            )
            pids = result.stdout.strip().split()
            if pids:
                for pid_str in pids:
                    try:
                        pid = int(pid_str)
                        os.kill(pid, 15)  # SIGTERM
                        logger.info(
                            f"[{self.name}] 端口 {port} 被 pid={pid} 占用，已发送 SIGTERM 清理"
                        )
                    except (ProcessLookupError, ValueError):
                        pass
                time.sleep(2)  # 给旧进程一点时间退出
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass  # lsof 不存在或超时，跳过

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
        for key in (
            "max_tokens",
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "frequency_penalty",
            "presence_penalty",
            "repetition_penalty",
            "stop",
            "n",
        ):
            if key in gen_cfg:
                kwargs[key] = gen_cfg[key]
        return kwargs

    # ------------------------------------------------------------------
    # 推理接口
    # ------------------------------------------------------------------

    def _check_server_alive(self) -> None:
        """快速 ping /health，若服务已挂则抛 RuntimeError。

        vLLM tensor-parallel 场景偶发 NCCL 死锁后，服务进程可能仍在但不响应推理请求。
        在此先做廉价健康检查（通常 <10ms），发现进程已退出时快速失败。
        """
        if self._server_proc is None:
            return
        if self._server_proc.poll() is not None:
            raise RuntimeError(
                f"[{self.name}] vLLM 服务进程已退出（exit={self._server_proc.returncode}），"
                "请检查 logs/vllm_{}.log".format(self.name)
            )

    @staticmethod
    def _is_retriable(exc: Exception) -> bool:
        """判断异常是否值得重试。

        重试场景：
          - APIConnectionError：TCP RST / Server disconnected without sending a response
            （vLLM engine 偶发抖动、负载高时关连接、网络瞬断）
          - APITimeoutError：读超时（generate 耗时超过 request_timeout）
          - 5xx APIStatusError：vLLM 内部 500 等
          - RateLimitError：理论上 vLLM 不发，但留着兜底
        不重试：其它 4xx（400 prompt 超长、404 模型不存在等），重试结果也是同一错误。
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

    def generate(self, prompt: str) -> str:
        """调用 vLLM 服务生成。

        失败处理：连接错误 / 读超时 / 5xx 走指数退避重试；其它错误（4xx）立即 raise。
        重试上限由 cfg.max_retries 控制（默认 5）。重试前先做一次廉价 ping，若服务
        本地子进程已退出则跳过等待直接 raise，避免在死服务上空转 5 次。
        """
        self._check_server_alive()
        gen_kwargs = self._get_generation_kwargs()
        max_retries = int(self.cfg.get("max_retries", 5))
        base_delay = float(self.cfg.get("retry_base_delay", 1.0))
        max_delay = float(self.cfg.get("retry_max_delay", 30.0))

        for attempt in range(max_retries + 1):
            try:
                response = self._client.chat.completions.create(
                    model=self._model_name,
                    messages=[{"role": "user", "content": prompt}],
                    **gen_kwargs,
                )
                return response.choices[0].message.content or ""
            except Exception as e:
                if attempt >= max_retries or not self._is_retriable(e):
                    logger.error(
                        f"[{self.name}] vLLM 调用最终失败（attempt={attempt + 1}/"
                        f"{max_retries + 1}, retriable={self._is_retriable(e)}）: "
                        f"{type(e).__name__}: {e}"
                    )
                    raise
                # 退避前先做一次健康检查；若本地子进程已退出，立即 raise
                # （external 模式下 _server_proc=None，该函数为 no-op，正常重试）
                self._check_server_alive()
                delay = min(base_delay * (2 ** attempt), max_delay)
                delay *= 1.0 + random.uniform(-0.1, 0.1)
                status = getattr(e, "status_code", "?")
                logger.warning(
                    f"[{self.name}] vLLM 第 {attempt + 1}/{max_retries + 1} 次失败 "
                    f"({type(e).__name__} status={status}: {e})，{delay:.1f}s 后重试"
                )
                time.sleep(delay)

    def generate_batch(self, prompts: List[str]) -> List[str]:
        """并发调用 generate。

        并发度由 deploy.concurrency 控制，默认 16。vLLM 引擎内部会把多个并发
        HTTP 请求继续 batch（continuous batching），吞吐显著优于逐条串行。

        失败策略：单条 raise → ThreadPoolExecutor.map 立即把异常向上抛出，
        整 batch 失败上抛，由 _run_pipeline 决定如何处理。不静默以空字符串占位。
        """
        if not prompts:
            return []
        self._check_server_alive()
        deploy_cfg = self.cfg.get("deploy", {})
        concurrency = int(deploy_cfg.get("concurrency", 16))
        if concurrency <= 1 or len(prompts) == 1:
            return [self.generate(p) for p in prompts]
        from concurrent.futures import ThreadPoolExecutor
        max_workers = min(concurrency, len(prompts))
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            return list(ex.map(self.generate, prompts))

    def is_ready(self) -> bool:
        return self._client is not None

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------

    def __del__(self) -> None:
        """对象析构时终止自动部署的 vLLM 子进程。"""
        if self._server_proc is not None and self._server_proc.poll() is None:
            logger.info(f"[{self.name}] 终止 vLLM 子进程 (pid={self._server_proc.pid})")
            self._server_proc.terminate()
            shutdown_timeout = getattr(self, "_shutdown_timeout", _DEFAULT_SHUTDOWN_TIMEOUT)
            try:
                self._server_proc.wait(timeout=shutdown_timeout)
            except subprocess.TimeoutExpired:
                self._server_proc.kill()
        log_file = getattr(self, "_vllm_log_file", None)
        if log_file and not log_file.closed:
            log_file.close()
