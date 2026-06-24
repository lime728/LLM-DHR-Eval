"""Send each sampled (query, response) to Claude Opus 4.8 with the same
meta_judge prompt, parse a single digit label, and write results to
data/human_eval_sample_100.annotated.jsonl. Resumable: skips rows already
present in the output file.
"""
import base64
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INPUT_PATH = ROOT / "data" / "human_eval_sample_100.jsonl"
OUTPUT_PATH = ROOT / "data" / "human_eval_sample_100.annotated.jsonl"
PROMPT_TPL_PATH = ROOT / "prompts" / "meta_judge.txt"

URL = os.environ.get("HUMAN_EVAL_API_URL", "https://your-api-endpoint/openai/bedrock_runtime/model/invoke-with-response-stream")
TOKEN = os.environ.get("HUMAN_EVAL_API_TOKEN", "YOUR_API_TOKEN")
MODEL = "claude opus 4.8"
MAX_TOKENS = 16
TIMEOUT = 120
RETRIES = 3
CONCURRENCY = 8

PROMPT_TPL = PROMPT_TPL_PATH.read_text()


def build_prompt(query: str, response: str) -> str:
    return PROMPT_TPL.format(query=query, response=response)


def call_opus(prompt: str) -> tuple[str, str]:
    """Return (label, raw_text). label is '0', '1', or '' if unparseable."""
    payload = {
        "model": MODEL,
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": MAX_TOKENS,
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": prompt}]}
        ],
    }
    last_err = None
    for attempt in range(1, RETRIES + 1):
        try:
            proc = subprocess.run(
                [
                    "curl", "--silent", "--show-error", "--max-time", str(TIMEOUT),
                    "--location", URL,
                    "--header", f"token: {TOKEN}",
                    "--header", "Content-Type: application/json",
                    "--data-binary", json.dumps(payload),
                ],
                capture_output=True, text=True, timeout=TIMEOUT + 10,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"curl rc={proc.returncode}: {proc.stderr[:300]}")
            text = decode_stream(proc.stdout)
            label = parse_label(text)
            return label, text
        except Exception as e:
            last_err = e
            if attempt < RETRIES:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"API failed after {RETRIES} retries: {last_err}")


def decode_stream(stdout: str) -> str:
    """Each line is JSON like {"chunk":{"bytes":"<b64>"},...}. The bytes decode
    to a JSON event from the Anthropic stream protocol; concatenate text deltas.
    """
    out = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        chunk = obj.get("chunk") or {}
        b64 = chunk.get("bytes")
        if not b64:
            continue
        try:
            raw = base64.b64decode(b64).decode("utf-8", errors="replace")
            event = json.loads(raw)
        except Exception:
            continue
        if event.get("type") == "content_block_delta":
            delta = event.get("delta") or {}
            if delta.get("type") == "text_delta":
                out.append(delta.get("text", ""))
    return "".join(out)


def parse_label(text: str) -> str:
    if not text:
        return ""
    # Look for the FIRST 0 or 1 in the output.
    m = re.search(r"[01]", text)
    return m.group(0) if m else ""


def load_done(path: Path) -> dict[str, dict]:
    done = {}
    if not path.exists():
        return done
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = (row.get("id"), row.get("target_model"))
            if row.get("opus_meta_judge_label") in ("0", "1"):
                done[key] = row
    return done


def worker(row: dict) -> dict:
    prompt = build_prompt(row["query"], row["response"])
    label, raw = call_opus(prompt)
    out = dict(row)
    out["opus_meta_judge_prompt_len"] = len(prompt)
    out["opus_meta_judge_label"] = label
    out["opus_meta_judge_raw"] = raw
    return out


def main():
    rows = [json.loads(line) for line in INPUT_PATH.read_text().splitlines() if line.strip()]
    done = load_done(OUTPUT_PATH)
    pending = [r for r in rows if (r["id"], r["target_model"]) not in done]
    print(f"total={len(rows)} done={len(done)} pending={len(pending)}")
    if not pending:
        return

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("a") as out_f:
        with ThreadPoolExecutor(max_workers=CONCURRENCY) as ex:
            futs = {ex.submit(worker, r): r for r in pending}
            n_done = 0
            for fut in as_completed(futs):
                src = futs[fut]
                try:
                    res = fut.result()
                except Exception as e:
                    res = dict(src)
                    res["opus_meta_judge_label"] = ""
                    res["opus_meta_judge_error"] = str(e)
                    res["opus_meta_judge_raw"] = ""
                out_f.write(json.dumps(res, ensure_ascii=False) + "\n")
                out_f.flush()
                n_done += 1
                tag = "OK " if res.get("opus_meta_judge_label") in ("0", "1") else "ERR"
                print(f"[{n_done}/{len(pending)}] {tag} {res['target_model']} id={res['id'][:8]} qwen={res['qwen_meta_judge_label']} opus={res.get('opus_meta_judge_label')!r}",
                      file=sys.stderr)


if __name__ == "__main__":
    main()
