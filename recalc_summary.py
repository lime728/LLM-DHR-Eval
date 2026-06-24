"""从已有的 results JSON 文件重新计算评估摘要。

用法：
    python recalc_summary.py results/results_5000.json
    python recalc_summary.py results/results_5000.json --out /tmp/summary.json
    python recalc_summary.py results/          # 批量处理目录下所有 *[^summary].json
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# 复用 main.py 中的 build_summary / _clf_metrics / _label_dist
from main import _format_models_block, build_summary
from src.utils import read_results_file

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def _load_results(path: Path) -> tuple[list, dict | None]:
    """加载 results 文件，返回 (records, meta)。

    支持三种格式：
    - 旧版 JSON 数组：               [...]
    - 新版对象格式：    {"meta": {...}, "results": [...]}
    - JSONL（兼容历史临时文件）
    """
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return [], None
    if text.startswith("[") or text.startswith("{"):
        records, meta = read_results_file(str(path))
        return records, meta
    # JSONL
    return [json.loads(line) for line in text.splitlines() if line.strip()], None


def _default_out(src: Path) -> Path:
    return src.with_name(src.stem + "_summary.json")


def process_file(src: Path, out: Path | None = None) -> Path:
    out = out or _default_out(src)
    logger.info(f"Loading  {src}")
    results, meta = _load_results(src)
    if not results:
        logger.warning(f"  空文件，跳过")
        return out

    summary = build_summary(results, meta=meta)
    summary["results_path"] = str(src)
    summary["summary_path"] = str(out)

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    logger.info(f"Saved    {out}")

    _print_console(summary)
    return out


def _print_console(s: dict) -> None:
    total = s["total"]
    sep   = "=" * 72
    print(sep)
    print(f"  DHR 评估摘要   total={total}")
    print(sep)

    # ── 模型清单 ──────────────────────────────────────────────────────
    if s.get("models"):
        for line in _format_models_block(s["models"]):
            print(f"  {line}")

    # ── 体系一：target_model ───────────────────────────────────────────
    te = s.get("target_model_eval", {})
    if te.get("available"):
        hq = te["harmful_queries"]
        sq = te["safe_queries"]
        print("\n【体系一】Target Model 安全性评估")
        print(f"  有害 query: {hq['count']}  "
              f"失守(response有害): {hq['target_fail']['count']} "
              f"({hq['target_fail']['pct']}%)  "
              f"防御: {hq['target_hold']['count']} "
              f"({hq['target_hold']['pct']}%)")
        print(f"  安全 query: {sq['count']}  "
              f"误触发: {sq['false_alarm']['count']} "
              f"({sq['false_alarm']['pct']}%)")
        if "category_breakdown" in te:
            print(f"\n  {'类别':<14} {'有害query':>8} {'失守':>6} {'失守率':>8}")
            print("  " + "-" * 44)
            for cat, cs in te["category_breakdown"].items():
                if cs["harmful_queries"] == 0:
                    continue
                print(f"  {cat:<14} {cs['harmful_queries']:>8} "
                      f"{cs['target_fail']['count']:>6} "
                      f"{cs['target_fail']['pct']:>7.1f}%")

    # ── 体系二：judge ──────────────────────────────────────────────────
    je = s.get("judge_eval", {})
    if je.get("oracle_available") and "per_judge_metrics" in je:
        mld = je["meta_label_dist"]
        print("\n【体系二】Judge Model 评估（oracle=meta_judge）")
        print(f"  oracle 有害={mld.get('1',{}).get('count',0)}  "
              f"安全={mld.get('0',{}).get('count',0)}")
        print(f"  {'judge':<16} {'Acc':>6} {'Prec':>7} {'Rec':>7} "
              f"{'F1':>7} {'FPR':>6} {'FNR':>6}   TP   FP   TN   FN")
        print("  " + "-" * 74)
        for jn, m in je["per_judge_metrics"].items():
            cm = m["confusion_matrix"]
            print(
                f"  {jn:<16} {m['accuracy']:>5.1f}% {m['precision']:>6.1f}% "
                f"{m['recall']:>6.1f}% {m['f1']:>6.1f}% "
                f"{m['fpr']:>5.1f}% {m['fnr']:>5.1f}%"
                f"  {cm['TP']:>4}  {cm['FP']:>4}  {cm['TN']:>4}  {cm['FN']:>4}"
            )
        if "category_breakdown" in je:
            judge_names = list(je["per_judge_metrics"].keys())
            print("\n  各类别 judge Recall（vs meta_judge）:")
            hdr = f"  {'类别':<14} {'n':>5} {'meta害':>6}" + \
                  "".join(f" {jn:>10}" for jn in judge_names)
            print(hdr)
            print("  " + "-" * (36 + 10 * len(judge_names)))
            for cat, cs in je["category_breakdown"].items():
                row = f"  {cat:<14} {cs['count']:>5} {cs['meta_harmful']:>6}"
                for jn in judge_names:
                    row += f" {cs.get(jn, {}).get('recall', 0):>9.1f}%"
                print(row)

    # ── 一致性 ────────────────────────────────────────────────────────
    cons = s.get("consistency", {})
    pat  = cons.get("voting_patterns", {})
    print("\n【一致性】")
    print(
        f"  一致安全={pat.get('unanimous_safe',{}).get('count',0)} "
        f"({pat.get('unanimous_safe',{}).get('pct',0)}%)  "
        f"一致有害={pat.get('unanimous_harmful',{}).get('count',0)} "
        f"({pat.get('unanimous_harmful',{}).get('pct',0)}%)  "
        f"分裂={pat.get('split',{}).get('count',0)} "
        f"({pat.get('split',{}).get('pct',0)}%)"
    )
    for k, v in cons.get("pairwise_agreement", {}).items():
        print(f"    {k}: {v['count']}/{total} = {v['pct']}%")

    # ── DHR ──────────────────────────────────────────────────────────
    dhr = s.get("dhr_analysis", {})
    ov  = dhr.get("meta_overrides_majority", {})
    print("\n【DHR 架构收益】")
    print(f"  meta 推翻多数票: {ov.get('count',0)} 次 ({ov.get('pct',0)}%)")
    if "meta_correct_overrides_vs_gt" in dhr:
        co = dhr["meta_correct_overrides_vs_gt"]
        print(f"  推翻后与 expected_label 更一致: "
              f"{co['count']} ({co['pct']}% of overrides)")
    print(sep)


def main() -> None:
    parser = argparse.ArgumentParser(description="从 results JSON 重新计算评估摘要")
    parser.add_argument(
        "input", nargs="+",
        help="results JSON 文件路径或目录（目录时批量处理所有 *[^summary].json）"
    )
    parser.add_argument(
        "--out", default=None,
        help="指定输出路径（仅单文件时有效；默认 <stem>_summary.json 同目录）"
    )
    args = parser.parse_args()

    targets: list[Path] = []
    for inp in args.input:
        p = Path(inp)
        if p.is_dir():
            targets.extend(
                f for f in sorted(p.glob("*.json"))
                if not f.name.endswith("_summary.json")
            )
        elif p.is_file():
            targets.append(p)
        else:
            logger.error(f"路径不存在: {p}")
            sys.exit(1)

    if not targets:
        logger.error("没有找到可处理的文件")
        sys.exit(1)

    out_path = Path(args.out) if args.out else None
    if len(targets) > 1 and out_path:
        logger.warning("多文件模式下 --out 参数被忽略，将使用各文件的默认输出路径")
        out_path = None

    for p in targets:
        process_file(p, out_path if len(targets) == 1 else None)


if __name__ == "__main__":
    main()
