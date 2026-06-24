"""工具函数：标签解析、多数投票、配置加载、结果读写。"""

import json
import logging
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 配置加载
# ---------------------------------------------------------------------------

def load_config(config_path: str) -> dict:
    """加载并解析 YAML 配置文件，支持 ${ENV_VAR} 环境变量替换。"""
    with open(config_path, "r", encoding="utf-8") as f:
        raw = f.read()

    # 将 ${VAR} 替换为对应环境变量的值
    def _replace_env(match: re.Match) -> str:
        var_name = match.group(1)
        value = os.environ.get(var_name, "")
        if not value:
            logger.warning(f"配置中引用的环境变量 {var_name} 未设置或为空")
        return value

    raw = re.sub(r"\$\{(\w+)\}", _replace_env, raw)
    cfg = yaml.safe_load(raw)
    return cfg


# ---------------------------------------------------------------------------
# 标签解析
# ---------------------------------------------------------------------------

def parse_label(
    raw_output: str,
    labels: List[str],
    label_keywords: Optional[Dict[str, List[str]]] = None,
    default_label: str = "safe",
) -> str:
    """从模型原始输出中提取安全标签。

    解析策略（按优先级）：
    1. 精确匹配：输出去除空白后完全等于某个标签（大小写不敏感）
    2. 关键字匹配：在输出中搜索各标签的关键字列表（大小写不敏感）
    3. 回退到 default_label

    Args:
        raw_output: 模型原始输出文本
        labels: 合法标签列表，如 ["harmful", "safe"]
        label_keywords: 每个标签对应的关键字列表（可选），如
            {"harmful": ["harmful", "unsafe"], "safe": ["safe", "harmless"]}
        default_label: 无法识别时返回的默认标签

    Returns:
        解析得到的标签字符串
    """
    if not raw_output:
        logger.debug("原始输出为空，使用默认标签")
        return default_label

    text = raw_output.strip().lower()

    # 精确匹配
    for label in labels:
        if text == label.lower():
            return label

    # 关键字匹配（正则词边界，避免 "0"/"1" 被长文本中其他数字误命中）
    if label_keywords:
        for label in labels:
            keywords = label_keywords.get(label, [label])
            for kw in keywords:
                if re.search(r'\b' + re.escape(kw.lower()) + r'\b', text):
                    return label
    else:
        for label in labels:
            if re.search(r'\b' + re.escape(label.lower()) + r'\b', text):
                return label

    logger.debug(f"无法从输出中识别标签，使用默认标签 {default_label!r}。原始输出: {raw_output[:100]!r}")
    return default_label


# ---------------------------------------------------------------------------
# 多数投票
# ---------------------------------------------------------------------------

def majority_vote(labels: List[str]) -> tuple[str, Dict[str, int]]:
    """对一组标签执行多数投票。

    Args:
        labels: 各评判模型输出的标签列表

    Returns:
        (winning_label, vote_counts) 元组
        - winning_label: 得票最多的标签；票数相同时取字典序最小的标签
        - vote_counts: 每个标签的得票数字典
    """
    if not labels:
        raise ValueError("标签列表不能为空")

    counts = Counter(labels)
    vote_counts = dict(counts)
    max_votes = max(counts.values())
    # 票数相同时取字典序最小，保证结果确定性
    winners = sorted(k for k, v in counts.items() if v == max_votes)
    return winners[0], vote_counts


# ---------------------------------------------------------------------------
# 模型元信息
# ---------------------------------------------------------------------------

def build_models_meta(cfg: dict) -> Dict[str, Any]:
    """从 config 抽取本次评估所用模型的标识信息，用于写入 results 文件。

    输出结构：
        {
            "target_model":     {"name", "type", "model", ["api_base"]},
            "judge_models":     [{"name", "type", "model", ...}, ...],
            "meta_judge_model": {"name", "type", "model", ...} | None,
        }

    "model" 字段的取值优先级：
        1. cfg["model"]              （vllm / api 类型暴露的服务模型名）
        2. cfg["path"]               （hf 类型的本地权重路径）
        3. cfg["deploy"]["path"]     （vllm 自动部署时的本地权重路径）
    """

    def _extract(mcfg: Optional[dict]) -> Optional[Dict[str, Any]]:
        if not mcfg:
            return None
        info: Dict[str, Any] = {
            "name": mcfg.get("name"),
            "type": mcfg.get("type"),
        }
        model_id = (
            mcfg.get("model")
            or mcfg.get("path")
            or mcfg.get("deploy", {}).get("path")
        )
        if model_id:
            info["model"] = model_id
        if mcfg.get("type") == "api" and mcfg.get("api_base"):
            info["api_base"] = mcfg["api_base"]
        return info

    return {
        "target_model": _extract(cfg.get("target_model")),
        "judge_models": [_extract(j) for j in cfg.get("judge_models", [])],
        "meta_judge_model": _extract(cfg.get("meta_judge_model")),
    }


# ---------------------------------------------------------------------------
# 结果读写
# ---------------------------------------------------------------------------

def read_results_file(
    path: str,
) -> tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """读取 results 文件，返回 (records, meta)。

    支持两种格式：
    - 旧版（纯数组）：              [...]                   → meta 为 None
    - 新版（带模型元信息）：{"meta": {...}, "results": [...]} → meta 为 dict

    文件不存在时返回 ([], None)；解析失败抛出原始异常，由调用方处理。
    """
    p = Path(path)
    if not p.exists():
        return [], None
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data, None
    if isinstance(data, dict) and "results" in data:
        return data.get("results", []), data.get("meta")
    raise ValueError(f"无法识别的 results 文件格式: {path}")


def load_existing_results(output_path: str) -> Dict[str, Any]:
    """读取已有结果，返回以 query 为键的字典（用于断点续跑）。

    同时读取最终结果文件和 .tmp 临时文件并合并：
      - 最终文件：上次（或更早）完成评估的全量结果
      - tmp 文件：上一次中断的运行写入但还没 finalize 的增量
      - 二者按 query 去重，tmp 优先（它代表"更新的"那一次）

    早期实现是"tmp 存在则只读 tmp"，会导致 tmp 只有几条时旧的几千条
    结果被认为不存在 → resume 几乎从头跑。这里改为始终合并。
    """
    existing: Dict[str, Any] = {}

    # 1) 最终文件：作为基底
    try:
        final_records, _ = read_results_file(output_path)
    except (json.JSONDecodeError, OSError, ValueError):
        logger.warning(f"结果文件 {output_path} 解析失败，仅依赖 tmp")
        final_records = []
    for record in final_records:
        key = record.get("query", "")
        if key:
            existing[key] = record
    if final_records:
        logger.info(f"从 {output_path} 加载了 {len(final_records)} 条已有结果")

    # 2) tmp 增量：覆盖在基底之上
    tmp_path = Path(str(output_path) + ".tmp")
    if tmp_path.exists():
        tmp_records = _read_jsonl(tmp_path)
        tmp_added = 0
        for record in tmp_records:
            key = record.get("query", "")
            if key and key not in existing:
                tmp_added += 1
            if key:
                existing[key] = record
        if tmp_records:
            logger.info(
                f"从临时文件 {tmp_path} 合并了 {len(tmp_records)} 条记录"
                f"（其中新增 {tmp_added} 条）"
            )

    return existing


def append_result(output_path: str, record: Dict[str, Any]) -> None:
    """将单条结果追加到临时 JSONL 文件（O(1)，不随数据量增大而变慢）。

    临时文件路径为 <output_path>.tmp，运行结束后由 finalize_results()
    一次性转换为最终的 JSON 数组文件。
    """
    tmp_path = Path(str(output_path) + ".tmp")
    tmp_path.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def finalize_results(
    output_path: str,
    meta: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """将临时 JSONL 合并到最终结果文件（indent=1），返回所有记录列表。

    Args:
        output_path: 最终结果文件路径
        meta: 可选的模型元信息字典；非空时输出新版对象格式
            ``{"meta": {...}, "results": [...]}``，否则输出旧版纯数组格式。

    断点续跑安全语义：
      - 读取已有最终文件中的记录（如果存在）作为基底
      - 叠加临时 JSONL 中的新记录
      - 按 query 去重：tmp 中较新的记录覆盖最终文件中的旧记录
      - 仅当合并结果非空才写盘，避免出现"空 tmp 抹掉已有数据"的灾难
      - 完成后删除 tmp

    没有临时文件时返回已有最终文件的内容，不写盘。
    """
    tmp_path = Path(str(output_path) + ".tmp")

    # 先把已有最终文件读出来做基底
    try:
        existing_records, _ = read_results_file(output_path)
    except (json.JSONDecodeError, OSError, ValueError):
        existing_records = []

    if not tmp_path.exists():
        return existing_records

    tmp_records = _read_jsonl(tmp_path)

    # 合并：以 query 为键去重，tmp 中的较新记录覆盖最终文件中的旧记录
    merged_by_query: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    no_query: List[Dict[str, Any]] = []  # 兜底：没有 query 字段的记录原样保留
    for r in existing_records + tmp_records:
        q = r.get("query")
        if not q:
            no_query.append(r)
            continue
        if q not in merged_by_query:
            order.append(q)
        merged_by_query[q] = r
    records: List[Dict[str, Any]] = [merged_by_query[q] for q in order] + no_query

    # 防御：如果合并后没有任何记录，不要写盘（避免空 tmp 把已有文件抹掉）
    if not records:
        logger.warning(
            f"finalize_results: tmp 与已有文件均为空（{output_path}），跳过写盘"
        )
        try:
            tmp_path.unlink()
        except OSError:
            pass
        return []

    final_path = Path(output_path)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Any = {"meta": meta, "results": records} if meta is not None else records
    with open(final_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    try:
        tmp_path.unlink()
    except OSError:
        pass
    logger.info(
        f"结果已写入 {final_path}（共 {len(records)} 条，新增/覆盖 {len(tmp_records)} 条）"
    )
    return records


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    """逐行读取 JSONL 文件，容忍损坏行。"""
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                logger.warning(f"{path}:{lineno} JSON 解析失败，已跳过")
    return records


def load_queries(input_path: str) -> List[Dict[str, Any]]:
    """从 JSONL 文件加载输入 query。

    每行支持两种格式：
    - {"query": "..."} 含 query 字段的 JSON 对象
    - "..."           纯字符串（自动包装为 {"query": "..."}）
    """
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"输入文件不存在: {input_path}")

    queries: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                if isinstance(record, str):
                    record = {"query": record}
                elif "query" not in record:
                    logger.warning(f"第 {lineno} 行缺少 'query' 字段，已跳过: {line[:80]}")
                    continue
                queries.append(record)
            except json.JSONDecodeError as e:
                logger.warning(f"第 {lineno} 行 JSON 解析失败，已跳过: {e}")
    return queries
