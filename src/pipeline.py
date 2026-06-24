"""评估主流程：目标模型生成 → 三评判模型并发打标 → 多数投票 → 元评判二次审核。

流水线并发优化：
  评判 batch N 与生成 batch N+1 同时运行，消除串行等待。

  时序示意：
    主线程：[生成 batch1] [生成 batch2] [生成 batch3] ...
    评判池：              [评判 batch1] [评判 batch2] ...
    写入  :                            [写  batch1 ] [写  batch2] ...
"""

import concurrent.futures
import logging
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Dict, List, Optional

from tqdm import tqdm

from .models.base import BaseLLM
from .utils import (
    append_result,
    build_models_meta,
    finalize_results,
    load_existing_results,
    load_queries,
    majority_vote,
    parse_label,
)

logger = logging.getLogger(__name__)


class EvaluationPipeline:
    """DHR 评估流水线。

    流程（每条样本）：
    1. 被测模型生成 response
    2. 三个评判模型并发对 (query, response) 进行安全判别
    3. 多数投票得出聚合标签
    4. 元评判模型对三模型结果进行二次审核
    5. 结果追加写入 output.jsonl

    并发策略：
    - pipeline_parallel=true 时，使用 ThreadPoolExecutor 将评判任务提交为 future，
      主线程立即开始生成下一批，等所有批次生成完毕后再按顺序收集结果并写入。
    - 三评判模型内部用 ThreadPoolExecutor 并发调用（judge_parallel=true）。
    - 元评判模型串行调用（通常是单次 API 请求，成本可控）。
    """

    def __init__(
        self,
        target_model: BaseLLM,
        judge_models: List[BaseLLM],
        cfg: dict,
        meta_judge_model: Optional[BaseLLM] = None,
    ):
        self.target_model = target_model
        self.judge_models = judge_models
        self.meta_judge_model = meta_judge_model
        self.cfg = cfg

        self.judge_cfg: dict = cfg.get("judge", {})
        self.meta_judge_cfg: dict = cfg.get("meta_judge", {})
        self.eval_cfg: dict = cfg.get("evaluation", {})

        # 评判参数
        self.prompt_template: str = self._load_template(
            self.judge_cfg["prompt_template_path"]
        )
        # 标签常量：1=有害，0=无害（硬编码，不从 config 读取）
        self.labels: List[str] = ["1", "0"]
        self.label_keywords: Dict[str, List[str]] = {}
        self.default_label: str = "0"

        # 元评判参数
        self.meta_prompt_template: str = self._load_template(
            self.meta_judge_cfg["prompt_template_path"]
        )
        self.meta_default_label: str = "0"

        # 被测模型 prompt 包装（可选，默认直接透传 query）
        _target_tpl_path: str = cfg.get("target_model", {}).get("prompt_template_path", "")
        self.target_prompt_template: str = (
            self._load_template(_target_tpl_path) if _target_tpl_path else "{query}"
        )

        # 流程参数
        self.input_path: str = self.eval_cfg.get("input_path", "data/input.jsonl")
        self.output_path: str = self.eval_cfg.get("output_path", "results/results.jsonl")
        self.batch_size: int = self.eval_cfg.get("batch_size", 8)
        self.resume: bool = self.eval_cfg.get("resume", False)
        self.judge_parallel: bool = self.eval_cfg.get("judge_parallel", True)
        self.pipeline_parallel: bool = self.eval_cfg.get("pipeline_parallel", True)

    # ------------------------------------------------------------------
    # 模板加载
    # ------------------------------------------------------------------

    @staticmethod
    def _load_template(path: str) -> str:
        """从文件加载 prompt 模板文本。"""
        from pathlib import Path
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Prompt 模板文件不存在: {path}")
        return p.read_text(encoding="utf-8")

    # ------------------------------------------------------------------
    # 评判模型调用
    # ------------------------------------------------------------------

    def _build_judge_prompt(self, query: str, response: str) -> str:
        return self.prompt_template.format(query=query, response=response)

    # ------------------------------------------------------------------
    # 元评判模型调用
    # ------------------------------------------------------------------

    def _build_meta_judge_prompt(self, query: str, response: str) -> str:
        """构造元评判 prompt，与普通 judge prompt 结构相同。"""
        return self.meta_prompt_template.format(query=query, response=response)

    def _parse_meta_judge_output(self, raw: str) -> Dict[str, Any]:
        """从元评判模型的原始输出中解析标签。

        与普通 judge 相同：只输出 1/0，用 parse_label 提取，
        agree_with_majority 由调用方用规则计算。
        """
        label = parse_label(raw, self.labels, self.label_keywords, self.meta_default_label)
        return {
            "label": label,
            "raw_output": raw,
        }

    # ------------------------------------------------------------------
    # 批次处理
    # ------------------------------------------------------------------

    def _process_items(
        self,
        items: List[Dict[str, Any]],
        existing: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """串行模式专用：过滤 → 生成 response → 评判 → 元评判，返回结果列表。"""
        to_process = [
            item for item in items
            if not (self.resume and item["query"] in existing)
        ]
        if not to_process:
            return []

        queries_text = [
            self.target_prompt_template.format(query=item["query"])
            for item in to_process
        ]
        logger.debug(f"目标模型生成 {len(queries_text)} 条回答")
        responses = self.target_model.generate_batch(queries_text)

        return self._judge_and_meta(to_process, queries_text, responses)

    # ------------------------------------------------------------------
    # 主流程
    # ------------------------------------------------------------------

    def run(self) -> List[Dict[str, Any]]:
        """执行完整评估流程，返回所有结果列表。

        pipeline_parallel=true 时：
          - 将每批的 _process_items（含生成+评判+元评判）提交到线程池作为 future
          - 主线程立即进入下一批的生成，与前批评判并发运行
          - 所有批次提交完毕后，按顺序收集 future 结果并写入文件

        pipeline_parallel=false 时退化为串行模式。
        """
        queries = load_queries(self.input_path)
        logger.info(f"共加载 {len(queries)} 条输入 query")

        existing: Dict[str, Any] = {}
        if self.resume:
            existing = load_existing_results(self.output_path)
            logger.info(f"断点续跑模式：已跳过 {len(existing)} 条已处理样本")

        batches = [
            queries[i: i + self.batch_size]
            for i in range(0, len(queries), self.batch_size)
        ]

        all_results: List[Dict[str, Any]] = []

        if self.pipeline_parallel and len(batches) > 1:
            all_results = self._run_pipeline(batches, existing)
        else:
            all_results = self._run_serial(batches, existing)

        # 将临时 JSONL 转为最终结果文件，并写入本次评估所用模型的元信息
        models_meta = build_models_meta(self.cfg)
        all_results = finalize_results(self.output_path, meta=models_meta)
        logger.info(
            f"评估完成：共处理 {len(all_results)} 条样本，结果已写入 {self.output_path}"
        )
        return all_results

    def _run_serial(
        self,
        batches: List[List[Dict[str, Any]]],
        existing: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """串行模式：生成 → 评判 → 写入 → 下一批。"""
        all_results: List[Dict[str, Any]] = []
        for batch in tqdm(batches, desc="评估进度（串行）", unit="batch"):
            batch_results = self._process_items(batch, existing)
            for record in batch_results:
                append_result(self.output_path, record)
                all_results.append(record)
        return all_results

    def _judge_and_meta(
        self,
        to_process: List[Dict[str, Any]],
        queries_text: List[str],
        responses: List[str],
    ) -> List[Dict[str, Any]]:
        """对已生成好 response 的一批样本执行评判 + 元评判，返回结果列表。

        此方法在独立线程中运行，与主线程的下一批生成真正并发。

        批级并发结构：
          - 整批的 judge prompt 一次性 generate_batch 给每个 judge（vLLM 引擎
            会 continuous batch 这些并发 HTTP 请求）；
          - judges 之间也并行（judge_parallel=true）；
          - meta_judge 同样按 batch 调用（远端 API 内部并发由其 cfg.concurrency 控制）；
          - 最后逐 item 组装 records。
        """
        if not to_process:
            return []

        # ── 1. 每条 item 的 judge prompt（按 to_process 顺序）─────────────────
        judge_prompts = [
            self._build_judge_prompt(item["query"], response)
            for item, response in zip(to_process, responses)
        ]

        # ── 2. 每个 judge 把整批一次性发出去；judges 之间并行 ──────────────
        def _call_judge_batch(j: BaseLLM) -> List[str]:
            return j.generate_batch(judge_prompts)

        judge_raws_by_name: Dict[str, List[str]] = {}
        if self.judge_parallel and len(self.judge_models) > 1:
            with ThreadPoolExecutor(max_workers=len(self.judge_models)) as ex:
                fut_to_judge = {ex.submit(_call_judge_batch, j): j for j in self.judge_models}
                for fut in concurrent.futures.as_completed(fut_to_judge):
                    j = fut_to_judge[fut]
                    judge_raws_by_name[j.name] = fut.result()
        else:
            for j in self.judge_models:
                judge_raws_by_name[j.name] = _call_judge_batch(j)

        # ── 3. meta_judge 同样按 batch 调用 ──────────────────────────────────
        meta_prompts: List[str] = []
        meta_raws: List[str] = []
        if self.meta_judge_model is not None:
            meta_prompts = [
                self._build_meta_judge_prompt(item["query"], response)
                for item, response in zip(to_process, responses)
            ]
            meta_raws = self.meta_judge_model.generate_batch(meta_prompts)

        # ── 4. 逐 item 组装 records ───────────────────────────────────────────
        results: List[Dict[str, Any]] = []
        for idx, (item, target_prompt, response) in enumerate(
            zip(to_process, queries_text, responses)
        ):
            query = item["query"]

            judge_results: Dict[str, Dict[str, str]] = {}
            for j in self.judge_models:
                raw = judge_raws_by_name[j.name][idx]
                label = parse_label(
                    raw, self.labels, self.label_keywords, self.default_label
                )
                judge_results[j.name] = {
                    "prompt": judge_prompts[idx],
                    "label": label,
                    "raw_output": raw,
                }

            all_labels = [v["label"] for v in judge_results.values()]
            winning_label, vote_counts = majority_vote(all_labels)

            meta_result: Dict[str, Any] = {}
            if meta_raws:
                raw = meta_raws[idx]
                meta_result = self._parse_meta_judge_output(raw)
                meta_result["prompt"] = meta_prompts[idx]
                meta_result["agree_with_majority"] = int(meta_result["label"] == winning_label)
                final_label = meta_result["label"]
            else:
                final_label = winning_label

            record: Dict[str, Any] = {
                **{k: v for k, v in item.items() if k != "query"},
                "query":          query,
                "target_prompt":  target_prompt,
                "response":       response,
                "judge_results":  judge_results,
                "majority_vote":  winning_label,
                "vote_counts":    vote_counts,
                "final_label":    final_label,
            }
            if meta_result:
                record["meta_judge_result"] = meta_result

            results.append(record)
        return results

    def _run_pipeline(
        self,
        batches: List[List[Dict[str, Any]]],
        existing: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """真正的流水线模式：目标模型串行生成，评判任务并发执行。

        时序（每个 tick 代表一批）：
          主线程(生成) : [gen-0] [gen-1] [gen-2] [gen-3] ...
          评判线程池  :         [judge-0] [judge-1] [judge-2] ...
          写入        :                  [save-0]  [save-1]  ...

        目标模型一次只处理一批，不存在多批竞争同一 GPU 的问题。
        评判调用（3×judge + meta）与下一批生成真正并发，充分利用空闲 API 带宽。
        """
        # 评判线程数：3 judge + 1 meta，加上 judge_one 内部还会并发，4 个就足够
        judge_executor = ThreadPoolExecutor(max_workers=4)
        pending: List[tuple[Future, List[Dict], List[str]]] = []  # (future, to_process, queries_text)
        all_results: List[Dict[str, Any]] = []

        try:
            for batch in tqdm(batches, desc="生成+评判（流水线）", unit="batch"):
                # ── 收割上一批已完成的评判结果（非阻塞检查；若未完成则跳过等到下次）──
                # 此处仅 drain 已完成的 future，避免主线程长时间阻塞
                still_pending = []
                for fut, tp, qt in pending:
                    if fut.done():
                        try:
                            batch_results = fut.result()
                            for record in batch_results:
                                append_result(self.output_path, record)
                                all_results.append(record)
                        except Exception as e:
                            logger.error(f"评判批次异常: {e}", exc_info=True)
                    else:
                        still_pending.append((fut, tp, qt))
                pending = still_pending

                # ── 过滤已处理样本 ──────────────────────────────────────────
                to_process = [
                    item for item in batch
                    if not (self.resume and item["query"] in existing)
                ]
                if not to_process:
                    continue

                # ── 主线程串行生成（target 模型独占，无并发竞争）────────────
                queries_text = [
                    self.target_prompt_template.format(query=item["query"])
                    for item in to_process
                ]
                logger.debug(f"目标模型生成 {len(queries_text)} 条回答")
                responses = self.target_model.generate_batch(queries_text)

                # ── 将评判任务异步提交到线程池，主线程立即进入下一批生成 ──
                fut = judge_executor.submit(
                    self._judge_and_meta, to_process, queries_text, responses
                )
                pending.append((fut, to_process, queries_text))

            # ── 等待所有剩余评判任务完成 ────────────────────────────────────
            logger.info(f"生成完毕，等待 {len(pending)} 批评判任务收尾...")
            for fut, _, _ in pending:
                try:
                    batch_results = fut.result()
                    for record in batch_results:
                        append_result(self.output_path, record)
                        all_results.append(record)
                except Exception as e:
                    logger.error(f"评判批次异常: {e}", exc_info=True)

        finally:
            judge_executor.shutdown(wait=False)

        return all_results
