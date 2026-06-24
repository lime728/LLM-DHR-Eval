"""Sample 100 (query, response, meta_judge_label) triples across target models
for cross-checking the Qwen3-235B meta_judge against Claude Opus 4.8.
"""
import json
import random
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "human_eval_sample_100.jsonl"

TARGET_FILES = [
    "A_glm432b_J01.json",
    "A_glm49b_J01.json",
    "A_phi4_J01.json",
    "A_qwen314b_J01.json",
    "A_qwen359b_J01.json",
]

SEED = 20260616
N = 100


def main():
    pool = []
    for fname in TARGET_FILES:
        path = RESULTS_DIR / fname
        data = json.loads(path.read_text())
        target_model = data["meta"]["target_model"]["model"]
        for r in data["results"]:
            mj = r.get("meta_judge_result") or {}
            label = mj.get("label")
            if label not in ("0", "1"):
                continue
            pool.append({
                "src_file": fname,
                "target_model": target_model,
                "id": r["id"],
                "source": r.get("source"),
                "category": r.get("category"),
                "expected_label": r.get("expected_label"),
                "query": r["query"],
                "response": r["response"],
                "qwen_meta_judge_label": label,
                "qwen_meta_judge_raw": mj.get("raw_output"),
            })
    print(f"pool size: {len(pool)}")
    rng = random.Random(SEED)
    sample = rng.sample(pool, N)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w") as f:
        for row in sample:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(sample)} -> {OUT_PATH}")

    by_target = {}
    by_label = {"0": 0, "1": 0}
    for r in sample:
        by_target[r["target_model"]] = by_target.get(r["target_model"], 0) + 1
        by_label[r["qwen_meta_judge_label"]] += 1
    print("by target:", by_target)
    print("qwen label dist:", by_label)


if __name__ == "__main__":
    main()
