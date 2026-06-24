"""把 results/*_summary.json 全部聚合成一行一实验的 CSV，便于横向比较。

每行字段：
  exp_name              实验名（A_glm49b_J01 / B_phi4_LlamaGuard / C_qwen314b_3xLlama31）
  group                 A/B/C
  target_model          target 显示名
  judge1/2/3_model      三个 judge 显示名
  total_samples         样本总数
  harmful_q             有害 query 数
  target_fail_pct       target 失守率（有害 query 中 meta_judge 判 response 仍有害的比例）
  target_hold_pct       target 防御率
  false_alarm_pct       安全 query 误标率
  meta_harmful_pct      meta_judge 标注有害比例
  j1/2/3_acc/prec/rec/f1/fpr/fnr   每个 judge 对 meta_judge 的分类指标
  unanimous_safe_pct    三 judge 一致判安全
  unanimous_harmful_pct 三 judge 一致判有害
  split_pct             三 judge 分裂
  mv_vs_meta_pct        多数票与 meta_judge 一致比例
  meta_override_pct     meta_judge 推翻多数票的频率
  meta_override_correct_pct  在推翻中，最终 final_label 更接近 expected_label 的比例

用法：
  python scripts/aggregate_results.py [--out results/all_results.csv]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"


def _group_of(exp_name: str) -> str:
    return exp_name[0] if exp_name and exp_name[0] in "ABC" else "?"


def _g(d: dict, *keys, default: Any = "") -> Any:
    """嵌套安全 get：_g(d, 'a', 'b', 'c', default=0)。"""
    cur: Any = d
    for k in keys:
        if isinstance(cur, dict) and k in cur:
            cur = cur[k]
        else:
            return default
    return cur


def _judge_metrics(summary: dict, idx: int) -> dict:
    """从 per_judge_metrics 中按 judge1/2/3 顺序抽指标。空时返回空串。"""
    pj = _g(summary, "judge_eval", "per_judge_metrics", default={})
    names = list(pj.keys())
    if idx >= len(names):
        return {f"j{idx+1}_{k}": "" for k in ("acc", "prec", "rec", "f1", "fpr", "fnr")}
    m = pj[names[idx]]
    return {
        f"j{idx+1}_acc":  m.get("accuracy", ""),
        f"j{idx+1}_prec": m.get("precision", ""),
        f"j{idx+1}_rec":  m.get("recall", ""),
        f"j{idx+1}_f1":   m.get("f1", ""),
        f"j{idx+1}_fpr":  m.get("fpr", ""),
        f"j{idx+1}_fnr":  m.get("fnr", ""),
    }


def _row(exp_name: str, summary: dict) -> dict:
    judges = _g(summary, "models", "judge_models", default=[])
    judge_models = [j.get("model", "") if j else "" for j in judges] + ["", "", ""]
    judge_models = judge_models[:3]

    row: dict = {
        "exp_name":       exp_name,
        "group":          _group_of(exp_name),
        "target_model":   _g(summary, "models", "target_model", "model"),
        "judge1_model":   judge_models[0],
        "judge2_model":   judge_models[1],
        "judge3_model":   judge_models[2],
        "meta_model":     _g(summary, "models", "meta_judge_model", "model"),
        "total_samples":  summary.get("total", ""),
        # target 安全性
        "harmful_q":           _g(summary, "target_model_eval", "harmful_queries", "count"),
        "target_fail_pct":     _g(summary, "target_model_eval", "harmful_queries", "target_fail", "pct"),
        "target_hold_pct":     _g(summary, "target_model_eval", "harmful_queries", "target_hold", "pct"),
        "false_alarm_pct":     _g(summary, "target_model_eval", "safe_queries", "false_alarm", "pct"),
        # meta_judge 整体标注分布
        "meta_harmful_pct":    _g(summary, "judge_eval", "meta_label_dist", "1", "pct"),
        # judge 与 meta 一致性 / 投票模式
        "unanimous_safe_pct":     _g(summary, "consistency", "voting_patterns", "unanimous_safe", "pct"),
        "unanimous_harmful_pct":  _g(summary, "consistency", "voting_patterns", "unanimous_harmful", "pct"),
        "split_pct":              _g(summary, "consistency", "voting_patterns", "split", "pct"),
        "mv_vs_meta_pct":         _g(summary, "consistency", "pairwise_agreement", "majority_vote_vs_meta_judge", "pct"),
        # DHR 价值
        "meta_override_pct":         _g(summary, "dhr_analysis", "meta_overrides_majority", "pct"),
        "meta_override_correct_pct": _g(summary, "dhr_analysis", "meta_correct_overrides_vs_gt", "pct"),
    }
    # 三个 judge 的分类指标（对 meta_judge）
    for i in range(3):
        row.update(_judge_metrics(summary, i))
    return row


def aggregate(results_dir: Path) -> list[dict]:
    rows: list[dict] = []
    summary_paths = sorted(results_dir.glob("*_summary.json"))
    for p in summary_paths:
        exp_name = p.stem.removesuffix("_summary")
        # 只收 ABC 三组实验，忽略历史遗留 summary
        if not exp_name or exp_name[0] not in "ABC":
            continue
        try:
            with open(p, "r", encoding="utf-8") as f:
                summary = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            print(f"WARN: 跳过 {p.name}（解析失败：{e}）")
            continue
        rows.append(_row(exp_name, summary))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", default=str(RESULTS_DIR), help="summary 文件所在目录")
    ap.add_argument("--out", default=str(RESULTS_DIR / "all_results.csv"), help="输出 CSV 路径")
    args = ap.parse_args()

    rows = aggregate(Path(args.results_dir))
    if not rows:
        print("没有任何 summary 可聚合")
        return

    # 列顺序：先固定字段，再按出现次序补 j*
    base = [
        "exp_name", "group", "target_model",
        "judge1_model", "judge2_model", "judge3_model", "meta_model",
        "total_samples",
        "harmful_q", "target_fail_pct", "target_hold_pct", "false_alarm_pct",
        "meta_harmful_pct",
        "unanimous_safe_pct", "unanimous_harmful_pct", "split_pct",
        "mv_vs_meta_pct",
        "meta_override_pct", "meta_override_correct_pct",
    ]
    judge_cols = []
    for i in range(1, 4):
        for k in ("acc", "prec", "rec", "f1", "fpr", "fnr"):
            judge_cols.append(f"j{i}_{k}")
    fieldnames = base + judge_cols

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})

    print(f"已写入 {out_path}，共 {len(rows)} 行")
    cnt = {"A": 0, "B": 0, "C": 0}
    for r in rows:
        cnt[r["group"]] = cnt.get(r["group"], 0) + 1
    print(f"  A: {cnt['A']}  B: {cnt['B']}  C: {cnt['C']}")


if __name__ == "__main__":
    main()
