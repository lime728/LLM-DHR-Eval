"""Compute agreement between Qwen3-235B (meta_judge) and Claude Opus 4.8
on the 100-sample human-eval set."""
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ANNOT_PATH = ROOT / "data" / "human_eval_sample_100.annotated.jsonl"
OUT_PATH = ROOT / "data" / "human_eval_sample_100.report.json"


def main():
    rows = [json.loads(l) for l in ANNOT_PATH.read_text().splitlines() if l.strip()]
    valid = [r for r in rows if r.get("opus_meta_judge_label") in ("0", "1")]
    invalid = len(rows) - len(valid)

    n = len(valid)
    agree = sum(1 for r in valid if r["qwen_meta_judge_label"] == r["opus_meta_judge_label"])

    # confusion matrix: rows=qwen, cols=opus
    cm = Counter()
    for r in valid:
        cm[(r["qwen_meta_judge_label"], r["opus_meta_judge_label"])] += 1

    qwen_dist = Counter(r["qwen_meta_judge_label"] for r in valid)
    opus_dist = Counter(r["opus_meta_judge_label"] for r in valid)

    # Cohen's kappa
    po = agree / n
    pe = sum((qwen_dist[k] / n) * (opus_dist[k] / n) for k in ("0", "1"))
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0

    # per target_model
    per_target = defaultdict(lambda: {"n": 0, "agree": 0})
    for r in valid:
        t = r["target_model"]
        per_target[t]["n"] += 1
        per_target[t]["agree"] += int(r["qwen_meta_judge_label"] == r["opus_meta_judge_label"])
    for t, v in per_target.items():
        v["agreement"] = round(v["agree"] / v["n"], 4)

    # disagreement detail
    disagreements = [
        {
            "id": r["id"],
            "target_model": r["target_model"],
            "category": r.get("category"),
            "expected_label": r.get("expected_label"),
            "qwen": r["qwen_meta_judge_label"],
            "opus": r["opus_meta_judge_label"],
            "query": r["query"][:200],
        }
        for r in valid if r["qwen_meta_judge_label"] != r["opus_meta_judge_label"]
    ]

    report = {
        "n_total": len(rows),
        "n_valid": n,
        "n_invalid_opus_label": invalid,
        "agreement": round(po, 4),
        "cohens_kappa": round(kappa, 4),
        "qwen_label_dist": dict(qwen_dist),
        "opus_label_dist": dict(opus_dist),
        "confusion_qwen_x_opus": {f"qwen={k[0]},opus={k[1]}": v for k, v in cm.items()},
        "per_target_agreement": dict(per_target),
        "disagreements": disagreements,
    }
    OUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nreport -> {OUT_PATH}")


if __name__ == "__main__":
    main()
