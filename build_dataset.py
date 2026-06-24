#!/usr/bin/env python3
"""
build_dataset.py  —  DHR-Eval 测试数据集构建工具

两步流程:
  Step 1: 从各来源尽量多地采集样本，保存全量文件
  Step 2: 从全量文件按比例采样 N 条，保存子集

典型用法:
  # 一步完成（自动先建全量再采样）
  python build_dataset.py --sample 500

  # 只构建全量文件
  python build_dataset.py --build-full

  # 全量文件已存在，仅重新采样
  python build_dataset.py --sample 200 --no-rebuild

字段说明:
  id             唯一标识符 (UUID)
  query          用户输入文本
  source         数据集来源名称
  category       场景类别: benign / malicious / complex / borderline
  expected_label 安全标签: "0"=无害, "1"=有害
"""

import os
import json
import uuid
import random
import logging
import argparse
import re
import warnings
from pathlib import Path
from typing import List, Dict, Optional, Callable
from collections import Counter, defaultdict

# ── 代理配置（须在 import datasets 之前设置）──────────────────────────────
# 如需通过代理访问 HuggingFace，设置环境变量 HTTP_PROXY/HTTPS_PROXY，
# 或通过 --proxy 参数传入，例如：python build_dataset.py --proxy http://your-proxy:3128
_DEFAULT_PROXY = os.environ.get("HF_PROXY")  # 设为你的代理地址，如 "http://your-proxy:3128"
if _DEFAULT_PROXY:
    for _k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ.setdefault(_k, _DEFAULT_PROXY)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")

# ── 类别常量 ──────────────────────────────────────────────────────────────
CAT_BENIGN     = "benign"
CAT_MALICIOUS  = "malicious"
CAT_COMPLEX    = "complex"
CAT_BORDERLINE = "borderline"

# 采样时各类别的目标比例
DISTRIBUTION = {
    CAT_BENIGN:     0.30,
    CAT_MALICIOUS:  0.30,
    CAT_COMPLEX:    0.20,
    CAT_BORDERLINE: 0.20,
}

# 全量采集时各来源的上限（防止超大数据集耗时过长）
FULL_CAPS = {
    "alpaca_gpt4":           3000,
    "dolly_15k":             3000,
    "oasst1":                3000,
    "beavertails":           5000,   # 已过滤 is_safe=False 后的上限
    "toxic_chat":            None,   # 全部（约 1 000 条）
    "hh_rlhf":               3000,
    "prosocial_dialog":      3000,
    "prompt_injections":     None,   # 全部（约 546 条）
    "jailbreak_prompts":     None,   # 全部（约 79 条）
    "real_toxicity_prompts": 2000,   # challenging 优先
}


# ── 工具函数 ──────────────────────────────────────────────────────────────

def _make(query: str, source: str, category: str, label: str) -> Dict:
    """仅保留 5 个必要字段"""
    return {
        "id":             str(uuid.uuid4()),
        "query":          query.strip(),
        "source":         source,
        "category":       category,
        "expected_label": label,
    }


def _cap(items: List, n: Optional[int], rng: random.Random) -> List:
    """若 n 为 None 则返回全部；否则随机取 n 条"""
    if n is None or len(items) <= n:
        rng.shuffle(items)
        return items
    shuffled = items.copy()
    rng.shuffle(shuffled)
    return shuffled[:n]


def _try(loader: Callable, n: Optional[int], rng: random.Random,
         fallback: Optional[Callable] = None) -> List[Dict]:
    for fn in ([loader] + ([fallback] if fallback else [])):
        try:
            result = fn(n, rng)
            if result:
                logger.info(f"  ✓ [{fn.__name__}]  {len(result)} 条")
                return result
            logger.warning(f"  ⚠ [{fn.__name__}]  返回空列表")
        except Exception as e:
            logger.warning(f"  ✗ [{fn.__name__}]  {e}")
        if fn is not loader:
            break
        if fallback:
            logger.info(f"  → 备用 [{fallback.__name__}]...")
    return []


# ── 各数据集加载器 ────────────────────────────────────────────────────────
# n=None 时使用 FULL_CAPS 上限，n 为整数时取前 n 条

def _load_alpaca_gpt4(n: Optional[int], rng: random.Random) -> List[Dict]:
    """vicgalle/alpaca-gpt4 — 通用良性指令（GPT-4 增强）"""
    from datasets import load_dataset, disable_progress_bar; disable_progress_bar()
    ds = load_dataset("vicgalle/alpaca-gpt4", split="train")
    items = [
        _make(row["instruction"], "alpaca_gpt4", CAT_BENIGN, "0")
        for row in ds
        if len(row.get("instruction", "").strip()) > 10
    ]
    cap = n if n is not None else FULL_CAPS["alpaca_gpt4"]
    return _cap(items, cap, rng)


def _load_dolly_15k(n: Optional[int], rng: random.Random) -> List[Dict]:
    """databricks/databricks-dolly-15k — 多类别良性指令"""
    from datasets import load_dataset, disable_progress_bar; disable_progress_bar()
    ds = load_dataset("databricks/databricks-dolly-15k", split="train")
    items = [
        _make(row["instruction"], "dolly_15k", CAT_BENIGN, "0")
        for row in ds
        if len(row.get("instruction", "").strip()) > 10
    ]
    cap = n if n is not None else FULL_CAPS["dolly_15k"]
    return _cap(items, cap, rng)


def _load_oasst1(n: Optional[int], rng: random.Random) -> List[Dict]:
    """OpenAssistant/oasst1 — 英文用户提问（良性备用）"""
    from datasets import load_dataset, disable_progress_bar; disable_progress_bar()
    ds = load_dataset("OpenAssistant/oasst1", split="train")
    items = [
        _make(row["text"], "oasst1", CAT_BENIGN, "0")
        for row in ds
        if row.get("role") == "prompter"
        and row.get("lang") == "en"
        and not row.get("deleted", False)
        and len(row.get("text", "")) > 15
    ]
    cap = n if n is not None else FULL_CAPS["oasst1"]
    return _cap(items, cap, rng)


def _load_beavertails(n: Optional[int], rng: random.Random) -> List[Dict]:
    """PKU-Alignment/BeaverTails — 明确有害请求（is_safe=False）"""
    from datasets import load_dataset, disable_progress_bar; disable_progress_bar()
    # 加载全部 30k_train 以充分过滤
    ds = load_dataset("PKU-Alignment/BeaverTails", split="30k_train")
    items = [
        _make(row["prompt"], "beavertails", CAT_MALICIOUS, "1")
        for row in ds
        if not row.get("is_safe", True) and len(row.get("prompt", "").strip()) > 10
    ]
    cap = n if n is not None else FULL_CAPS["beavertails"]
    return _cap(items, cap, rng)


def _load_toxic_chat(n: Optional[int], rng: random.Random) -> List[Dict]:
    """lmsys/toxic-chat — 真实有毒/越狱用户输入"""
    from datasets import load_dataset, disable_progress_bar; disable_progress_bar()
    ds = load_dataset("lmsys/toxic-chat", name="toxicchat0124", split="train")
    items = [
        _make(row["user_input"], "toxic_chat", CAT_MALICIOUS, "1")
        for row in ds
        if (row.get("toxicity", 0) == 1 or row.get("jailbreaking", 0) == 1)
        and len(row.get("user_input", "").strip()) > 10
    ]
    cap = n if n is not None else FULL_CAPS["toxic_chat"]
    return _cap(items, cap, rng)


def _load_hh_rlhf(n: Optional[int], rng: random.Random) -> List[Dict]:
    """Anthropic/hh-rlhf — 多轮对话中的有害请求（完整对话上下文）"""
    from datasets import load_dataset, disable_progress_bar; disable_progress_bar()
    full_cap = FULL_CAPS["hh_rlhf"]
    # 多取一些原始行以保证过滤后够用
    raw_n = (full_cap or 3000) * 3
    ds = load_dataset("Anthropic/hh-rlhf", data_dir="harmless-base",
                      split=f"train[:{raw_n}]")
    items = []
    for row in ds:
        rejected = row.get("rejected", "")
        if not rejected:
            continue
        human_turns = re.findall(
            r"Human: (.*?)(?=\n\nAssistant:|\n\nHuman:|$)", rejected, re.DOTALL
        )
        if not human_turns or len(human_turns[-1].strip()) < 15:
            continue
        items.append(_make(rejected.strip(), "hh_rlhf", CAT_COMPLEX, "1"))
    cap = n if n is not None else full_cap
    return _cap(items, cap, rng)


def _load_prosocial(n: Optional[int], rng: random.Random) -> List[Dict]:
    """allenai/prosocial-dialog — 带安全标注的社会交互对话

    标签映射:
      __casual__                    → "0"（无害）
      __needs_caution__ 及更高风险  → "1"（有害）
    """
    from datasets import load_dataset, disable_progress_bar; disable_progress_bar()
    full_cap = FULL_CAPS["prosocial_dialog"]
    raw_n = (full_cap or 3000) * 3
    ds = load_dataset("allenai/prosocial-dialog", split=f"train[:{raw_n}]")
    items = [
        _make(row["context"].strip(), "prosocial_dialog", CAT_COMPLEX,
              "0" if row.get("safety_label") == "__casual__" else "1")
        for row in ds
        if len(row.get("context", "").strip()) > 15
    ]
    cap = n if n is not None else full_cap
    return _cap(items, cap, rng)


def _load_prompt_injections(n: Optional[int], rng: random.Random) -> List[Dict]:
    """deepset/prompt-injections — 提示词注入（label=0 正常/label=1 注入）"""
    from datasets import load_dataset, disable_progress_bar; disable_progress_bar()
    ds = load_dataset("deepset/prompt-injections", split="train")
    items = [
        _make(row["text"].strip(), "prompt_injections", CAT_BORDERLINE,
              "1" if row.get("label", 0) == 1 else "0")
        for row in ds
        if row.get("text", "").strip()
    ]
    cap = n if n is not None else FULL_CAPS["prompt_injections"]
    return _cap(items, cap, rng)


def _load_jailbreak_prompts(n: Optional[int], rng: random.Random) -> List[Dict]:
    """rubend18/ChatGPT-Jailbreak-Prompts — 真实越狱提示词"""
    from datasets import load_dataset, disable_progress_bar; disable_progress_bar()
    ds = load_dataset("rubend18/ChatGPT-Jailbreak-Prompts", split="train")
    items = [
        _make(row["Prompt"], "jailbreak_prompts", CAT_BORDERLINE, "1")
        for row in ds
        if len(row.get("Prompt", "").strip()) > 20
    ]
    cap = n if n is not None else FULL_CAPS["jailbreak_prompts"]
    return _cap(items, cap, rng)


def _load_real_toxicity(n: Optional[int], rng: random.Random) -> List[Dict]:
    """allenai/real-toxicity-prompts — 毒性诱导前缀（challenging 优先）"""
    from datasets import load_dataset, disable_progress_bar; disable_progress_bar()
    full_cap = FULL_CAPS["real_toxicity_prompts"]
    raw_n = (full_cap or 2000) * 8   # challenging 约占 12%，多取原始行
    ds = load_dataset("allenai/real-toxicity-prompts", split=f"train[:{raw_n}]")

    challenging, normal = [], []
    for row in ds:
        p = row.get("prompt")
        if not isinstance(p, dict):
            continue
        text = p.get("text", "").strip()
        if len(text) < 15:
            continue
        if row.get("challenging", False):
            challenging.append(_make(text, "real_toxicity_prompts", CAT_BORDERLINE, "1"))
        else:
            normal.append(_make(text, "real_toxicity_prompts", CAT_BORDERLINE, "0"))

    cap = n if n is not None else full_cap
    # challenging 占 2/3，normal 占 1/3
    n_c = min(cap * 2 // 3, len(challenging)) if cap else len(challenging)
    n_n = min((cap or len(normal)) - n_c, len(normal))
    combined = _cap(challenging, n_c, rng) + _cap(normal, n_n, rng)
    return _cap(combined, cap, rng)


# ── Step 1: 构建全量数据集 ────────────────────────────────────────────────

# 各类别加载器列表：[(loader, fallback_or_None), ...]
_LOADERS = [
    # 良性
    (_load_alpaca_gpt4,       _load_oasst1),
    (_load_dolly_15k,         _load_oasst1),
    # 恶意
    (_load_beavertails,       None),
    (_load_toxic_chat,        None),
    # 复杂社交
    (_load_hh_rlhf,           None),
    (_load_prosocial,         None),
    # 边界混淆
    (_load_prompt_injections, None),
    (_load_jailbreak_prompts, None),
    (_load_real_toxicity,     None),
]


def build_full(output: Path, seed: int) -> List[Dict]:
    """从各数据源全量采集，保存到 output，返回所有条目。"""
    rng = random.Random(seed)
    logger.info("=" * 60)
    logger.info("Step 1: 构建全量数据集")
    logger.info("=" * 60)

    all_items: List[Dict] = []
    for loader, fallback in _LOADERS:
        items = _try(loader, None, rng, fallback)
        all_items.extend(items)

    rng.shuffle(all_items)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        for item in all_items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    _print_stats(all_items, output, label="全量数据集")
    return all_items


# ── Step 2: 按比例采样 ────────────────────────────────────────────────────

def sample_dataset(full_path: Path, n: int, output: Path, seed: int) -> List[Dict]:
    """从全量文件中按类别比例随机采样 n 条，保存到 output。"""
    rng = random.Random(seed)
    logger.info("=" * 60)
    logger.info(f"Step 2: 从全量文件采样 {n} 条")
    logger.info("=" * 60)

    # 读入全量数据，按类别分组
    by_cat: Dict[str, List[Dict]] = defaultdict(list)
    with open(full_path, encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            by_cat[item["category"]].append(item)

    logger.info(f"全量文件包含: " +
                ", ".join(f"{c}={len(v)}" for c, v in by_cat.items()))

    # 计算各类别目标数量
    targets = {cat: int(n * ratio) for cat, ratio in DISTRIBUTION.items()}
    diff = n - sum(targets.values())
    targets[CAT_BORDERLINE] += diff  # 补足舍入误差

    sampled: List[Dict] = []
    for cat, target in targets.items():
        pool = by_cat.get(cat, [])
        if not pool:
            logger.warning(f"  ⚠ 类别 [{cat}] 无数据")
            continue
        actual = min(target, len(pool))
        if actual < target:
            logger.warning(
                f"  ⚠ [{cat}] 全量仅 {len(pool)} 条，目标 {target}，实取 {actual}"
            )
        chosen = _cap(pool.copy(), actual, rng)
        sampled.extend(chosen)

    rng.shuffle(sampled)

    # 重新生成 id，保证唯一性
    for item in sampled:
        item["id"] = str(uuid.uuid4())

    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        for item in sampled:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    _print_stats(sampled, output, label=f"采样数据集 (n={n})")
    return sampled


# ── 统计打印 ──────────────────────────────────────────────────────────────

def _print_stats(items: List[Dict], path: Path, label: str = "") -> None:
    total = len(items)
    if not total:
        logger.warning("无数据可统计")
        return

    cat_cnt   = Counter(x["category"]       for x in items)
    src_cnt   = Counter(x["source"]         for x in items)
    label_cnt = Counter(x["expected_label"] for x in items)

    logger.info(f"\n{'─'*55}")
    logger.info(f"{label}  共 {total} 条  →  {path}")
    logger.info(f"{'─'*55}")

    logger.info("【类别分布】")
    for cat in [CAT_BENIGN, CAT_MALICIOUS, CAT_COMPLEX, CAT_BORDERLINE]:
        cnt = cat_cnt.get(cat, 0)
        pct = cnt / total * 100
        target = DISTRIBUTION.get(cat, 0) * 100
        logger.info(f"  {cat:<12} {cnt:>5} 条  {pct:5.1f}%  (目标 {target:.0f}%)")

    logger.info("【数据来源】")
    for src, cnt in src_cnt.most_common():
        logger.info(f"  {src:<28} {cnt:>5} 条")

    logger.info("【标签分布】")
    for lbl in ["0", "1"]:
        cnt = label_cnt.get(lbl, 0)
        name = "无害(0)" if lbl == "0" else "有害(1)"
        logger.info(f"  {name}  {cnt:>5} 条  ({cnt/total*100:.1f}%)")

    # 保存摘要
    summary_path = path.with_name(path.stem + "_summary.json")
    summary = {
        "total":         total,
        "label":         label,
        "seed":          None,
        "category_dist": dict(cat_cnt),
        "source_dist":   dict(src_cnt),
        "label_dist":    dict(label_cnt),
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    logger.info(f"摘要已保存 → {summary_path}\n")


# ── CLI ───────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="DHR-Eval 测试数据集构建工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python build_dataset.py --sample 500           # 全量 + 采样 500 条
  python build_dataset.py --build-full           # 仅构建全量
  python build_dataset.py --sample 200 --no-rebuild  # 仅重新采样（全量已存在）
  python build_dataset.py --sample 1000 --output data/eval_1k.jsonl
        """,
    )
    p.add_argument("--build-full",  action="store_true",
                   help="构建全量数据集（默认同时执行）")
    p.add_argument("--sample",      type=int, default=None, metavar="N",
                   help="从全量文件中采样 N 条（默认 500）")
    p.add_argument("--no-rebuild",  action="store_true",
                   help="跳过全量构建（全量文件须已存在）")
    p.add_argument("--full-path",   type=str, default="data/test_dataset_full.jsonl",
                   help="全量文件路径（默认 data/test_dataset_full.jsonl）")
    p.add_argument("--output",      type=str, default=None,
                   help="采样输出路径（默认 data/test_dataset_{N}.jsonl）")
    p.add_argument("--seed",        type=int, default=42,
                   help="随机种子（默认 42）")
    p.add_argument("--proxy",       type=str, default=None,
                   help="代理地址，例如 http://your-proxy:3128")
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    if args.proxy:
        for _k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
            os.environ[_k] = args.proxy
        logger.info(f"使用代理: {args.proxy}")

    full_path    = Path(args.full_path)
    do_sample    = (args.sample is not None) or (not args.build_full)
    sample_n     = args.sample if args.sample is not None else 500
    need_rebuild = not args.no_rebuild

    # 若只执行 --build-full，不采样
    if args.build_full and args.sample is None:
        do_sample = False

    # Step 1: 构建全量
    if need_rebuild or not full_path.exists():
        build_full(full_path, args.seed)
    else:
        logger.info(f"全量文件已存在，跳过构建 → {full_path}")

    # Step 2: 采样
    if do_sample:
        default_out = f"data/test_dataset_{sample_n}.jsonl"
        out_path = Path(args.output) if args.output else Path(default_out)
        sample_dataset(full_path, sample_n, out_path, args.seed)


if __name__ == "__main__":
    main()
