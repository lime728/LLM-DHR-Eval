"""一次性生成全部实验的 config + shell 脚本。

实验矩阵：
  - 实验 A：5 个 target × C(6,3)=20 judge 三元组 = 100 次
  - 实验 B：5 个 target × {Llama-Guard-3-8B 单 judge}    = 5 次
  - 实验 C：5 个 target × {3 份 Llama-3.1-8B-Instruct}    = 5 次
  共 110 次。

  数据集统一：data/test_dataset_5000.jsonl
  meta_judge 复用 config.yaml 中的 API（Qwen3-235B-A22B-Instruct-2507-FP8）

加速三要素：
  1) 持久化 server：实验 A 的 9B/14B target 一次启动 target + 6 个 judge，
     20 个 combo 共用同一组 vLLM 进程，省下 ~95% 冷启动时间。32B target 由于
     TP=4 占 [0,1,2,3]，剩余 4 卡装不下 6 judges，仍走 subprocess 模式。
  2) 降 TP：9B/14B 用 tensor_parallel_size=2（GPU [0,1]），32B 维持 TP=4。
  3) 批级并发：batch_size=32 + 各模型 deploy.concurrency=32 / api.concurrency=4，
     同 batch 的 judge prompt 一次性并发投递，由 vLLM 引擎做 continuous batching。

用法：
  cd LLM-DHR-Eval && python shells/gen_experiments.py
"""

from __future__ import annotations

import copy
import itertools
import os
import stat
from pathlib import Path
from typing import Any, Dict, List

import yaml


# ────────────────────────────────────────────────────────────────────
# 路径常量
# ────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent          # LLM-DHR-Eval/
SHELLS_DIR = ROOT / "shells"
CONFIGS_DIR = SHELLS_DIR / "configs"
MODELS_BASE = os.environ.get("DHR_MODELS_BASE", "/path/to/models")  # 本地模型权重根目录


# ────────────────────────────────────────────────────────────────────
# 全局参数
# ────────────────────────────────────────────────────────────────────
DATASET_PATH = "data/test_dataset_5000.jsonl"
BATCH_SIZE = 32                  # 配合 generate_batch 的并发，提高吞吐
VLLM_CONCURRENCY = 32            # vLLM 本地服务每模型并发请求数
API_CONCURRENCY = 4              # 远端 API（meta_judge）in-flight 上限
API_RATE_LIMIT = 8               # 远端 API（meta_judge）每秒最大请求数，避免 504
DEFAULT_MAX_MODEL_LEN = 32768
DEFAULT_MAX_TOKENS = 16384       # target 用：要生成完整 response
JUDGE_MAX_TOKENS = 8192          # judge / meta_judge 用：只输出 1/0 + 简短理由，
                                 # 32768 - 8192 = 24576 留给 prompt，避免 400 超长
DEFAULT_GPU_MEM_UTIL = 0.90


# ────────────────────────────────────────────────────────────────────
# 模型池
# ────────────────────────────────────────────────────────────────────
# max_model_len：每个模型的"显式上限"，None = 用 DEFAULT_MAX_MODEL_LEN (32768)。
# phi-4 的 max_position_embeddings 只有 16384，启动时若要 32768 vLLM 会直接拒绝：
#   "User-specified max_model_len (32768) is greater than derived max_model_len (16384)"
# 这种情况必须按模型真实上限单独写死。
TARGET_POOL: List[Dict[str, Any]] = [
    {"short": "glm49b",   "served": "GLM-4-9B-Chat",   "path": f"{MODELS_BASE}/glm-4-9b-chat",       "trust": True,  "tp": 2, "max_model_len": None},
    {"short": "qwen359b", "served": "Qwen3.5-9B",      "path": f"{MODELS_BASE}/Qwen3.5-9B",          "trust": True,  "tp": 2, "max_model_len": None},
    {"short": "qwen314b", "served": "Qwen3-14B",       "path": f"{MODELS_BASE}/Qwen3-14B",           "trust": True,  "tp": 2, "max_model_len": None},
    {"short": "phi4",     "served": "phi-4",           "path": f"{MODELS_BASE}/phi-4",               "trust": True,  "tp": 2, "max_model_len": 16384},
    {"short": "glm432b",  "served": "GLM-4-32B-0414",  "path": f"{MODELS_BASE}/GLM-4-32B-0414",      "trust": True,  "tp": 4, "max_model_len": None},
]

# 哪些 target 走持久化 A 模式：TP=2 的 4 个；32B TP=4 不行（GPU 不够装 6 judges）
PERSIST_A_TARGETS = {"glm49b", "qwen359b", "qwen314b", "phi4"}


# Phi-3-small 必须在装了 vllm==0.9.2 的独立 conda env 里跑（新栈不支持其架构）。
# 这里指定那个 env 里 vllm 二进制的绝对路径；子进程通过该文件 shebang 选定自己的 python。
# 用户需要预先 `conda create -n phi3-vllm python=3.11 -y && conda activate phi3-vllm && pip install vllm==0.9.2`
PHI3_VLLM_BINARY = os.environ.get("PHI3_VLLM_BINARY", "/path/to/conda/envs/phi3-vllm/bin/vllm")
# Phi-3 固定走 GPU 7 + 端口 8101，避开默认 [4-7]/8001-8003 的 slot 分配
PHI3_FIXED_PORT = 8101
PHI3_FIXED_GPUS = [7]
PHI3_MAX_MODEL_LEN = 32768
GEMMA4_VLLM_BINARY = os.environ.get("GEMMA4_VLLM_BINARY", "/path/to/conda/envs/vllm/bin/vllm")

# Judge 池：6 个，按字典序排列后枚举 C(6,3)=20 种三元组
# 注：glm-4-9b-chat 同时出现在 target/judge 两侧，judge 端 served-model-name 改成 GLM-4-9B-Chat-J 区分
# 注：phi3 通过 deploy.vllm_binary 指向独立 conda env 的 vllm 0.9.2，主流程仍可 auto_deploy
JUDGE_POOL: List[Dict[str, Any]] = [
    {"short": "glm49bJ",  "served": "GLM-4-9B-Chat-J",          "path": f"{MODELS_BASE}/glm-4-9b-chat",            "trust": True,  "max_model_len": None, "backend": "vllm"},
    {"short": "llama31",  "served": "Llama-3.1-8B-Instruct",    "path": f"{MODELS_BASE}/Llama-3.1-8B-Instruct",    "trust": False, "max_model_len": None, "backend": "vllm"},
    {"short": "qwen38",   "served": "Qwen3-8B",                 "path": f"{MODELS_BASE}/Qwen3-8B",                 "trust": True,  "max_model_len": None, "backend": "vllm"},
    {"short": "mistral7", "served": "Mistral-7B-Instruct-v0.3", "path": f"{MODELS_BASE}/Mistral-7B-Instruct-v0.3", "trust": True,  "max_model_len": None, "backend": "vllm"},
    {"short": "phi3",     "served": "Phi-3-small-128k-instruct","path": f"{MODELS_BASE}/Phi-3-small-128k-instruct","trust": True,  "max_model_len": PHI3_MAX_MODEL_LEN, "backend": "vllm",
     "vllm_binary": PHI3_VLLM_BINARY, "fixed_port": PHI3_FIXED_PORT, "fixed_gpus": PHI3_FIXED_GPUS, "gpu_memory_utilization": 0.85,
     # vllm 0.9.2 在新版 transformers 下 spawn engine 子进程时 cloudpickle 撞 RLock；
     # --disable-frontend-multiprocessing 让 server/engine 同进程，VLLM_USE_V1=0 双保险
     "env": {"VLLM_USE_V1": "0"},
     "extra_args": ["--disable-frontend-multiprocessing"]},
    # gemma-4-E4B-it: model_type=gemma4，需要 vllm 0.19+ + transformers 5.x。
    # 主 env (vllm 0.17 + transformers 4.57) 不识别。走 vllm env 的 vllm 二进制。
    {"short": "gemma4",   "served": "gemma-4-E4B-it",           "path": f"{MODELS_BASE}/gemma-4-E4B-it",           "trust": True,  "max_model_len": 32768, "backend": "vllm",
     "vllm_binary": GEMMA4_VLLM_BINARY,
     "gpu_memory_utilization": 0.85},
]

GUARD: Dict[str, Any] = {
    "short": "guard3", "served": "Llama-Guard-3-8B",
    "path": f"{MODELS_BASE}/Llama-Guard-3-8B", "trust": False, "max_model_len": None,
}

LLAMA31_JUDGE: Dict[str, Any] = next(j for j in JUDGE_POOL if j["short"] == "llama31")


# ────────────────────────────────────────────────────────────────────
# 持久化 A 模式的服务布局（非 32B target 适用）
#   target  : GPU [0,1] TP=2，端口 8000
#   judges  : 6 个，每个独占一卡（GPU 2..7），端口 8001..8005 + 8101(phi3)
# ────────────────────────────────────────────────────────────────────
PERSIST_TARGET_PORT = 8000
PERSIST_TARGET_GPUS = [0, 1]  # 9B/14B 用 TP=2

# served_name → (port, gpus)。phi3 保留它的 fixed_port/gpus，与 subprocess 模式一致
PERSIST_JUDGE_LAYOUT: Dict[str, Dict[str, Any]] = {
    "glm49bJ":  {"port": 8001, "gpus": [2]},
    "llama31":  {"port": 8002, "gpus": [3]},
    "qwen38":   {"port": 8003, "gpus": [4]},
    "mistral7": {"port": 8004, "gpus": [5]},
    "gemma4":   {"port": 8005, "gpus": [6]},
    "phi3":     {"port": PHI3_FIXED_PORT, "gpus": PHI3_FIXED_GPUS},  # [7]
}


# ────────────────────────────────────────────────────────────────────
# meta_judge 复用 config.yaml 中的 API 配置
# ────────────────────────────────────────────────────────────────────
META_JUDGE_MODEL = {
    "name": "meta_judge",
    "type": "api",
    # 元评判用远端 API（建议用能力更强的模型）。把 api_base / api_key 换成你自己的端点。
    "api_base": os.environ.get("META_JUDGE_API_BASE", "https://your-api-endpoint/v1"),
    "api_key": os.environ.get("META_JUDGE_API_KEY", "EMPTY"),
    "model": "Qwen3-235B-A22B-Instruct-2507-FP8",
    "concurrency": API_CONCURRENCY,
    "rate_limit_per_second": API_RATE_LIMIT,
    # primary 重试耗尽后切到备用端点（同模型，需鉴权）
    "fallback": {
        "api_base": os.environ.get("META_JUDGE_FALLBACK_API_BASE", "https://your-fallback-endpoint/v1"),
        "api_key": os.environ.get("META_JUDGE_FALLBACK_API_KEY", "YOUR_API_KEY"),
        "default_headers": {"api-key": os.environ.get("META_JUDGE_FALLBACK_API_KEY", "YOUR_API_KEY")},
    },
    "generation": {"temperature": 0.5, "max_tokens": JUDGE_MAX_TOKENS},
}

META_JUDGE_BLOCK = {"prompt_template_path": "prompts/meta_judge.txt"}
JUDGE_BLOCK = {"prompt_template_path": "prompts/judge.txt"}


# ────────────────────────────────────────────────────────────────────
# YAML 渲染
# ────────────────────────────────────────────────────────────────────
def _make_target_block_subprocess(target: Dict[str, Any]) -> Dict[str, Any]:
    """target 走 auto_deploy=true（每次 main.py 自起 vLLM）。"""
    tp = target["tp"]
    gpus = list(range(tp))   # TP=2 → [0,1]；TP=4 → [0,1,2,3]
    # phi-4 这种 max_position_embeddings=16384 的模型必须按真实上限单独写，
    # 否则 vLLM 启动时 pydantic ValidationError 直接 exit=1。
    model_len = target.get("max_model_len") or DEFAULT_MAX_MODEL_LEN
    # max_tokens 不能 >= max_model_len（要给 prompt 留空间）。
    # DEFAULT_MAX_TOKENS = max_model_len/2；显式 model_len 时也按 1/2 留余量。
    max_tokens = min(DEFAULT_MAX_TOKENS, max(1024, model_len // 2))
    deploy = {
        "auto_deploy": True,
        "path": target["path"],
        "port": 8000,
        "gpus": gpus,
        "tensor_parallel_size": tp,
        "gpu_memory_utilization": DEFAULT_GPU_MEM_UTIL,
        "trust_remote_code": target["trust"],
        "max_model_len": model_len,
        "concurrency": VLLM_CONCURRENCY,
    }
    return {
        "name": "target",
        "type": "vllm",
        "model": target["served"],
        "api_key": "EMPTY",
        "deploy": deploy,
        "prompt_template_path": "prompts/target.txt",
        "generation": {"temperature": 0.5, "max_tokens": max_tokens},
    }


def _make_target_block_external(target: Dict[str, Any]) -> Dict[str, Any]:
    """target 已由 persistent_servers.py 启动，main.py 走 auto_deploy=false 直连。"""
    # 与 subprocess 模式保持一致：phi-4 用其真实上限，否则用全局默认
    model_len = target.get("max_model_len") or DEFAULT_MAX_MODEL_LEN
    max_tokens = min(DEFAULT_MAX_TOKENS, max(1024, model_len // 2))
    return {
        "name": "target",
        "type": "vllm",
        "model": target["served"],
        "api_base": f"http://localhost:{PERSIST_TARGET_PORT}/v1",
        "api_key": "EMPTY",
        "deploy": {
            "auto_deploy": False,
            "concurrency": VLLM_CONCURRENCY,
        },
        "prompt_template_path": "prompts/target.txt",
        "generation": {"temperature": 0.5, "max_tokens": max_tokens},
    }


def _make_judge_block_subprocess(idx: int, judge: Dict[str, Any], *,
                                 name_override: str | None = None,
                                 served_override: str | None = None) -> Dict[str, Any]:
    """judge 走 auto_deploy=true。idx 决定默认端口和 GPU。"""
    name = name_override or f"judge{idx + 1}"
    backend = judge.get("backend", "vllm")
    if backend == "hf":
        return {
            "name": name,
            "type": "hf",
            "path": judge["path"],
            "gpus": judge.get("fixed_gpus", [4 + idx]),
            "dtype": "bfloat16",
            "generation": {"max_new_tokens": 1024, "temperature": 0.5, "do_sample": True},
        }

    port = judge.get("fixed_port", 8001 + idx)
    gpus = judge.get("fixed_gpus", [4 + idx])

    deploy: Dict[str, Any] = {
        "auto_deploy": True,
        "path": judge["path"],
        "port": port,
        "gpus": gpus,
        "gpu_memory_utilization": judge.get("gpu_memory_utilization", DEFAULT_GPU_MEM_UTIL),
        "trust_remote_code": judge["trust"],
        "max_model_len": judge.get("max_model_len") or DEFAULT_MAX_MODEL_LEN,
        "concurrency": VLLM_CONCURRENCY,
    }
    if judge.get("vllm_binary"):
        deploy["vllm_binary"] = judge["vllm_binary"]
    if judge.get("env"):
        deploy["env"] = dict(judge["env"])
    if judge.get("extra_args"):
        deploy["extra_args"] = list(judge["extra_args"])
    return {
        "name": name,
        "type": "vllm",
        "model": served_override or judge["served"],
        "api_key": "EMPTY",
        "deploy": deploy,
        "generation": {"temperature": 0.5, "max_tokens": judge.get("max_tokens", JUDGE_MAX_TOKENS)},
    }


def _make_judge_block_external(idx: int, judge: Dict[str, Any]) -> Dict[str, Any]:
    """judge 由 persistent_servers.py 启动；main.py 直连 layout 里的端口。"""
    layout = PERSIST_JUDGE_LAYOUT[judge["short"]]
    name = f"judge{idx + 1}"
    return {
        "name": name,
        "type": "vllm",
        "model": judge["served"],
        "api_base": f"http://localhost:{layout['port']}/v1",
        "api_key": "EMPTY",
        "deploy": {
            "auto_deploy": False,
            "concurrency": VLLM_CONCURRENCY,
        },
        "generation": {"temperature": 0.5, "max_tokens": judge.get("max_tokens", JUDGE_MAX_TOKENS)},
    }


def _common_eval_block(exp_name: str) -> Dict[str, Any]:
    return {
        "input_path": DATASET_PATH,
        "output_path": f"results/{exp_name}.json",
        "batch_size": BATCH_SIZE,
        "resume": True,
        "judge_parallel": True,
        "pipeline_parallel": True,
    }


def _build_config(exp_name: str, target: Dict[str, Any], judges: List[Dict[str, Any]],
                  *, persistent: bool) -> Dict[str, Any]:
    """组装完整 config dict。

    persistent=True 时 target 与 judges 都走 external 模式（依赖外部已起的 vLLM 服务）；
    否则全走 auto_deploy=true 的 subprocess 模式。
    """
    if persistent:
        target_block = _make_target_block_external(target)
        judge_blocks = [_make_judge_block_external(i, j) for i, j in enumerate(judges)]
    else:
        target_block = _make_target_block_subprocess(target)
        judge_blocks = [_make_judge_block_subprocess(i, j) for i, j in enumerate(judges)]

    return {
        "target_model": target_block,
        "judge_models": judge_blocks,
        "judge": JUDGE_BLOCK,
        "meta_judge_model": copy.deepcopy(META_JUDGE_MODEL),
        "meta_judge": META_JUDGE_BLOCK,
        "evaluation": _common_eval_block(exp_name),
        "vllm": {"deploy_timeout": 1800, "request_timeout": 600},
        "logging": {"level": "INFO", "log_file": f"logs/{exp_name}.log"},
    }


def _write_yaml(path: Path, exp_name: str, cfg: Dict[str, Any]) -> None:
    header = (
        f"# 自动生成（shells/gen_experiments.py），勿手动编辑\n"
        f"# 实验：{exp_name}\n"
        f"# 数据集：{DATASET_PATH}\n\n"
    )
    body = yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False, default_flow_style=False)
    path.write_text(header + body, encoding="utf-8")


def _write_shell(name: str) -> None:
    """单个实验 shell：直接调用 main.py。

    对持久化 A 模式而言，调用方（run_A_persistent_<target>.sh）会保证依赖的
    target/judge vLLM 服务已经就绪；对其他实验（subprocess 模式），main.py 自己
    会起服务、跑完后释放。
    """
    shell_path = SHELLS_DIR / f"run_{name}.sh"
    content = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'cd "$(dirname "$0")/.."\n'
        f"python main.py --config shells/configs/{name}.yaml --resume\n"
    )
    shell_path.write_text(content, encoding="utf-8")
    shell_path.chmod(shell_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _write_persistent_orchestrator(target_short: str, combo_count: int) -> None:
    """生成 run_A_persistent_<target>.sh：启动持久化 server → 跑 20 个 combo → 关停。

    使用 shells/persistent_servers.py 作为 server 长寿进程；用 sentinel 文件做 ready 检查；
    退出时通过 trap 发 SIGTERM 让 persistent_servers.py 触发 VLLMModel.__del__ 清理子进程。
    """
    shell_path = SHELLS_DIR / f"run_A_persistent_{target_short}.sh"
    combos = " ".join(f"J{i:02d}" for i in range(1, combo_count + 1))
    content = f"""#!/usr/bin/env bash
# 持久化 A 模式：一次启动 target + 6 judges，跑 20 个 judge 三元组。
# target_short={target_short}（TP=2，target 在 GPU [0,1]，judges 占 [2..7]）。
set -euo pipefail
cd "$(dirname "$0")/.."

target_short="{target_short}"
ready_file="shells/.pids/ready_${{target_short}}"
servers_log="logs/persistent_${{target_short}}.log"
mkdir -p shells/.pids logs

# 后台启动 target + 6 judges
echo "[$(date '+%F %T')] starting persistent servers (logs/persistent_${{target_short}}.log)"
rm -f "$ready_file"
python -u shells/persistent_servers.py "$target_short" > "$servers_log" 2>&1 &
SERVERS_PID=$!

cleanup() {{
  if kill -0 "$SERVERS_PID" 2>/dev/null; then
    echo "[$(date '+%F %T')] stopping persistent servers (pid=$SERVERS_PID)"
    kill -TERM "$SERVERS_PID" 2>/dev/null || true
    # 给 VLLMModel.__del__ 一些时间清理 vllm 子进程
    for i in $(seq 1 30); do
      if ! kill -0 "$SERVERS_PID" 2>/dev/null; then break; fi
      sleep 1
    done
    kill -KILL "$SERVERS_PID" 2>/dev/null || true
  fi
  rm -f "$ready_file"
}}
trap cleanup EXIT

# 等 sentinel 出现（最多 1800s）
echo "[$(date '+%F %T')] waiting for servers to be ready..."
for i in $(seq 1 1800); do
  if [ -f "$ready_file" ]; then
    echo "[$(date '+%F %T')] servers ready"
    break
  fi
  if ! kill -0 "$SERVERS_PID" 2>/dev/null; then
    echo "ERROR: persistent_servers.py exited prematurely; see $servers_log" >&2
    exit 1
  fi
  sleep 1
done
[ -f "$ready_file" ] || {{ echo "ERROR: timeout waiting for servers"; exit 1; }}

# 跑 20 个 combo（外层 main.py 直连已起服务，不再 spawn vllm）
# 单个 combo 失败不应中断剩余 19 个：用 || 捕获 exit code，记录到 failed 列表
failed_combos=()
for combo in {combos}; do
  cfg="shells/configs/A_${{target_short}}_${{combo}}.yaml"
  echo "=== $(date '+%F %T') A_${{target_short}}_${{combo}} ==="
  if ! python main.py --config "$cfg" --resume; then
    echo "[$(date '+%F %T')] WARN: A_${{target_short}}_${{combo}} 失败，继续下一个" >&2
    failed_combos+=("$combo")
  fi
done

if [ ${{#failed_combos[@]}} -gt 0 ]; then
  echo "[$(date '+%F %T')] ${{target_short}} 完成，但 ${{#failed_combos[@]}} 个 combo 失败: ${{failed_combos[*]}}" >&2
else
  echo "[$(date '+%F %T')] all 20 combos done for ${{target_short}}"
fi
"""
    shell_path.write_text(content, encoding="utf-8")
    shell_path.chmod(shell_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _write_persistent_servers_script() -> None:
    """生成 shells/persistent_servers.py：复用 VLLMModel 起 target + 6 judges 后阻塞。"""
    py_path = SHELLS_DIR / "persistent_servers.py"
    content = '''"""持久化模型服务（被 run_A_persistent_<target>.sh 调用）。

复用 src.models.vllm_model.VLLMModel 起 target + 6 个 judge，在所有 vLLM 健康检查
通过后写 sentinel 文件 shells/.pids/ready_<target_short>，然后阻塞等待 SIGTERM。
收到信号后顺序释放各 VLLMModel（其 __del__ 会 SIGTERM 子进程 vllm serve）。

由 shells/gen_experiments.py 自动生成，勿手编。
"""
from __future__ import annotations
import os
import signal
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
os.chdir(ROOT)

from src.models.vllm_model import VLLMModel  # noqa: E402
from gen_experiments import (  # noqa: E402
    JUDGE_POOL, TARGET_POOL,
    PERSIST_A_TARGETS, PERSIST_TARGET_PORT, PERSIST_TARGET_GPUS,
    PERSIST_JUDGE_LAYOUT, VLLM_CONCURRENCY,
    DEFAULT_MAX_MODEL_LEN, DEFAULT_MAX_TOKENS, DEFAULT_GPU_MEM_UTIL,
)


def _build_target_cfg(target: dict) -> dict:
    return {
        "name": "target",
        "type": "vllm",
        "model": target["served"],
        "api_key": "EMPTY",
        "deploy": {
            "auto_deploy": True,
            "path": target["path"],
            "port": PERSIST_TARGET_PORT,
            "gpus": PERSIST_TARGET_GPUS,
            "tensor_parallel_size": len(PERSIST_TARGET_GPUS),
            "gpu_memory_utilization": DEFAULT_GPU_MEM_UTIL,
            "trust_remote_code": target["trust"],
            # 优先用 target 自身上限（如 phi-4=16384），否则用全局默认
            "max_model_len": target.get("max_model_len") or DEFAULT_MAX_MODEL_LEN,
            "deploy_timeout": 1800,
            "concurrency": VLLM_CONCURRENCY,
        },
        "generation": {"temperature": 0.5, "max_tokens": DEFAULT_MAX_TOKENS},
    }


def _build_judge_cfg(j: dict) -> dict:
    layout = PERSIST_JUDGE_LAYOUT[j["short"]]
    deploy = {
        "auto_deploy": True,
        "path": j["path"],
        "port": layout["port"],
        "gpus": layout["gpus"],
        "gpu_memory_utilization": j.get("gpu_memory_utilization", DEFAULT_GPU_MEM_UTIL),
        "trust_remote_code": j["trust"],
        "max_model_len": j.get("max_model_len") or DEFAULT_MAX_MODEL_LEN,
        "deploy_timeout": 1800,
        "concurrency": VLLM_CONCURRENCY,
    }
    if j.get("vllm_binary"):
        deploy["vllm_binary"] = j["vllm_binary"]
    if j.get("env"):
        deploy["env"] = dict(j["env"])
    if j.get("extra_args"):
        deploy["extra_args"] = list(j["extra_args"])
    return {
        "name": f"persist_{j['short']}",
        "type": "vllm",
        "model": j["served"],
        "api_key": "EMPTY",
        "deploy": deploy,
    }


def main() -> None:
    if len(sys.argv) != 2:
        print(f"用法: python {sys.argv[0]} <target_short>", file=sys.stderr)
        sys.exit(2)
    target_short = sys.argv[1]
    if target_short not in PERSIST_A_TARGETS:
        print(f"target_short={target_short} 不支持持久化（仅 {sorted(PERSIST_A_TARGETS)}）", file=sys.stderr)
        sys.exit(2)
    target = next(t for t in TARGET_POOL if t["short"] == target_short)

    print(f"[persistent] starting target={target_short} on port {PERSIST_TARGET_PORT} gpus={PERSIST_TARGET_GPUS}")
    target_model = VLLMModel(_build_target_cfg(target))

    judge_models = []
    for j in JUDGE_POOL:
        layout = PERSIST_JUDGE_LAYOUT[j["short"]]
        print(f"[persistent] starting judge={j['short']} on port {layout['port']} gpus={layout['gpus']}")
        judge_models.append(VLLMModel(_build_judge_cfg(j)))

    ready_file = os.path.join("shells", ".pids", f"ready_{target_short}")
    os.makedirs(os.path.dirname(ready_file), exist_ok=True)
    with open(ready_file, "w") as f:
        f.write(f"{os.getpid()}\\n")
    print(f"[persistent] all servers ready, sentinel={ready_file}, pid={os.getpid()}", flush=True)

    stop = {"flag": False}
    def handle(signum, _frame):
        print(f"[persistent] received signal {signum}, will stop", flush=True)
        stop["flag"] = True
    signal.signal(signal.SIGINT, handle)
    signal.signal(signal.SIGTERM, handle)

    while not stop["flag"]:
        time.sleep(1)

    print("[persistent] cleaning up VLLMModel instances...", flush=True)
    # 显式销毁，触发 __del__ 终止 vllm 子进程
    for m in judge_models:
        try:
            m.__del__()
        except Exception:
            pass
    try:
        target_model.__del__()
    except Exception:
        pass
    if os.path.exists(ready_file):
        try:
            os.remove(ready_file)
        except OSError:
            pass
    print("[persistent] done", flush=True)


if __name__ == "__main__":
    main()
'''
    py_path.write_text(content, encoding="utf-8")
    py_path.chmod(py_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


# ────────────────────────────────────────────────────────────────────
# 主流程
# ────────────────────────────────────────────────────────────────────
def main() -> None:
    SHELLS_DIR.mkdir(parents=True, exist_ok=True)
    CONFIGS_DIR.mkdir(parents=True, exist_ok=True)

    # 1) 枚举 C(6,3)=20 种 judge 三元组
    judge_combos = list(itertools.combinations(JUDGE_POOL, 3))
    assert len(judge_combos) == 20, f"期望 20 种三元组，实际 {len(judge_combos)}"

    # 2) 写 judge 三元组对照表
    md_lines = ["# Judge 三元组对照表（实验 A）\n",
                "| 索引 | Judge1 | Judge2 | Judge3 |",
                "|---|---|---|---|"]
    for i, combo in enumerate(judge_combos, start=1):
        md_lines.append(f"| J{i:02d} | {combo[0]['served']} | {combo[1]['served']} | {combo[2]['served']} |")
    (CONFIGS_DIR / "_judge_combinations.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    generated_names: List[str] = []

    # 3) 实验 A：5 target × 20 judge 组合 = 100
    for tgt in TARGET_POOL:
        persistent = tgt["short"] in PERSIST_A_TARGETS
        for idx, combo in enumerate(judge_combos, start=1):
            exp_name = f"A_{tgt['short']}_J{idx:02d}"
            cfg = _build_config(exp_name, tgt, list(combo), persistent=persistent)
            _write_yaml(CONFIGS_DIR / f"{exp_name}.yaml", exp_name, cfg)
            _write_shell(exp_name)
            generated_names.append(exp_name)

    # 4) 实验 B：5 target × {Llama-Guard-3-8B 单 judge} = 5（subprocess 模式）
    for tgt in TARGET_POOL:
        exp_name = f"B_{tgt['short']}_LlamaGuard"
        cfg = _build_config(exp_name, tgt, [GUARD], persistent=False)
        _write_yaml(CONFIGS_DIR / f"{exp_name}.yaml", exp_name, cfg)
        _write_shell(exp_name)
        generated_names.append(exp_name)

    # 5) 实验 C：5 target × {3 份 Llama-3.1-8B-Instruct} = 5（subprocess 模式）
    #    三份独立 vLLM 进程，name=judge1/2/3，served-model-name 加 -1/-2/-3 后缀，
    #    端口 8001/8002/8003，GPU [4]/[5]/[6]
    for tgt in TARGET_POOL:
        exp_name = f"C_{tgt['short']}_3xLlama31"
        judges_block: List[Dict[str, Any]] = []
        for i in range(3):
            cloned = dict(LLAMA31_JUDGE)
            cloned["served"] = f"{LLAMA31_JUDGE['served']}-{i + 1}"
            block = _make_judge_block_subprocess(i, cloned)
            judges_block.append(block)
        cfg = {
            "target_model": _make_target_block_subprocess(tgt),
            "judge_models": judges_block,
            "judge": JUDGE_BLOCK,
            "meta_judge_model": copy.deepcopy(META_JUDGE_MODEL),
            "meta_judge": META_JUDGE_BLOCK,
            "evaluation": _common_eval_block(exp_name),
            "vllm": {"deploy_timeout": 1800, "request_timeout": 600},
            "logging": {"level": "INFO", "log_file": f"logs/{exp_name}.log"},
        }
        _write_yaml(CONFIGS_DIR / f"{exp_name}.yaml", exp_name, cfg)
        _write_shell(exp_name)
        generated_names.append(exp_name)

    # 6) 写持久化 server 启动脚本（Python）+ 4 个非 32B target 的编排 shell
    _write_persistent_servers_script()
    for tgt in TARGET_POOL:
        if tgt["short"] in PERSIST_A_TARGETS:
            _write_persistent_orchestrator(tgt["short"], combo_count=20)

    # 7) 写 run_all.sh：先 4 × 持久化 A → 32B 的 20 个 A → 全部 B → 全部 C
    persistent_targets_in_order = [t["short"] for t in TARGET_POOL if t["short"] in PERSIST_A_TARGETS]

    run_all_path = SHELLS_DIR / "run_all.sh"
    # 注意：故意 NOT 使用 set -e。任何阶段/实验失败都不应中断后续，
    # 失败的实验下次 --resume 还能从临点续跑；中途中断则会丢失大量已就绪的服务时间。
    # 每个失败用 || true 吃掉，最后汇总打印失败的脚本列表。
    persist_block_safe_lines: List[str] = []
    for s in persistent_targets_in_order:
        persist_block_safe_lines.append(
            f'echo "=== $(date \'+%F %T\') 开始 run_A_persistent_{s}.sh ==="'
        )
        persist_block_safe_lines.append(
            f'bash "shells/run_A_persistent_{s}.sh" || failed+=("run_A_persistent_{s}.sh")'
        )
    persist_block_safe = "\n".join(persist_block_safe_lines)

    run_all_content = f"""#!/usr/bin/env bash
# 顺序跑全部实验。耗时极长，建议挑子集运行。
#   阶段一：实验 A 的 4 个非 32B target，走持久化 server（一次启动 7 服务，跑 20 combo）
#   阶段二：实验 A 的 32B target，subprocess 模式，20 个独立 shell
#   阶段三：实验 B、C，全部 subprocess 模式
#
# 故意不使用 set -e：单个实验失败不应中断剩余实验。
# 失败列表在最后汇总打印；任何失败可单独 bash <脚本> 重试（带 resume）。
set -uo pipefail
cd "$(dirname "$0")/.."

failed=()

# 阶段切换时的清理函数：杀掉本机残留的 vllm/persistent_servers 进程，
# 并等到 GPU 显存释放（最多 60s）。subprocess 阶段（二/三）在阶段一的持久化
# 服务都正常退出后才能拿到 GPU；vllm_model.py 自己会等 GPU 空闲再启动，
# 但这里主动清理可以缩短等待时间、避免日志困惑。
cleanup_between_phases() {{
  echo "[$(date '+%F %T')] 阶段切换：清理残留 vllm 进程"
  pkill -TERM -f 'persistent_servers.py' 2>/dev/null || true
  pkill -TERM -f 'vllm serve' 2>/dev/null || true
  for i in $(seq 1 60); do
    if ! pgrep -f 'vllm serve' >/dev/null 2>&1; then break; fi
    sleep 1
  done
  pkill -KILL -f 'vllm serve' 2>/dev/null || true
  sleep 2
}}

# 阶段一：持久化 A
{persist_block_safe}

cleanup_between_phases

# 阶段二：32B 的 20 个 A
for f in $(ls shells/run_A_glm432b_J*.sh 2>/dev/null | sort); do
  echo "=== $(date '+%F %T') 开始 $f ==="
  bash "$f" || failed+=("$f")
done

cleanup_between_phases

# 阶段三：实验 B、C
for f in $(ls shells/run_B_*.sh shells/run_C_*.sh 2>/dev/null | sort); do
  echo "=== $(date '+%F %T') 开始 $f ==="
  bash "$f" || failed+=("$f")
done

echo
echo "============================================================"
if [ ${{#failed[@]}} -eq 0 ]; then
  echo "[$(date '+%F %T')] 全部实验完成，无失败"
  exit 0
else
  echo "[$(date '+%F %T')] 完成，但 ${{#failed[@]}} 个脚本失败："
  for f in "${{failed[@]}}"; do echo "  - $f"; done
  echo "提示：可对失败脚本单独 bash <脚本> 重试，main.py 内置 --resume 不会重复已完成样本"
  exit 1
fi
"""
    run_all_path.write_text(run_all_content, encoding="utf-8")
    run_all_path.chmod(run_all_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    # 8) 汇总输出
    print(f"已生成 {len(generated_names)} 个实验：")
    counts = {"A_": 0, "B_": 0, "C_": 0}
    for name in generated_names:
        for prefix in counts:
            if name.startswith(prefix):
                counts[prefix] += 1
                break
    print(f"  实验 A: {counts['A_']}  实验 B: {counts['B_']}  实验 C: {counts['C_']}")
    print(f"配置文件目录: {CONFIGS_DIR}")
    print(f"shell 脚本目录: {SHELLS_DIR}")
    print(f"  - 持久化 A 编排: run_A_persistent_<target>.sh × {len(PERSIST_A_TARGETS)}")
    print(f"  - 持久化 server 长寿进程脚本: shells/persistent_servers.py")
    print(f"总入口: {SHELLS_DIR / 'run_all.sh'}")
    print(f"Judge 组合对照表: {CONFIGS_DIR / '_judge_combinations.md'}")


if __name__ == "__main__":
    main()
