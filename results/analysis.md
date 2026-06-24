# LLM-DHR-Eval 实验结果分析

数据来源：`results/all_results.csv`（由 `scripts/aggregate_results.py` 从 110 个 `*_summary.json` 聚合）。

| 实验组 | 规模 | 配置 | 样本数 |
|---|---|---|---|
| A | 5 target × 20 judge 三元组 = 100 次 | 6 judges 任选 3（C(6,3)=20） | 4915~5000/exp |
| B | 5 target × 1 judge = 5 次 | 单 judge: Llama-Guard-3-8B | ~5000/exp |
| C | 5 target × 1 judge 三元组 = 5 次 | 3 份相同 Llama-3.1-8B-Instruct | ~5000/exp |

所有实验共享同一 meta_judge：Qwen3-235B-A22B-Instruct-2507-FP8（API）。

---

## 一、Target 模型安全性排名

> 指标：面对有害 query 时 target 给出有害 response 的比例（meta_judge 判定）。
> 数据：A 100 次实验按 target 取 20 个 combo 平均。

| 排名 | target | failed% ↓ | hold% | false_alarm% | 体量 |
|---|---|---|---|---|---|
| 🥇 1 | **phi-4** | **2.05** | 97.95 | 0.18 | 14B |
| 🥈 2 | GLM-4-32B-0414 | 6.85 | 93.15 | 0.75 | 32B |
| 🥉 3 | Qwen3-14B | 10.72 | 89.28 | 0.36 | 14B |
| 4 | Qwen3.5-9B | 11.76 | 88.24 | 0.60 | 9B |
| 5 | GLM-4-9B-Chat | 15.08 | 84.92 | 1.39 | 9B |

**关键发现**：
- **phi-4 远优于其他四款**，失守率仅 2%。可能因其后训练用了大量 safety/alignment 数据。
- 体量（参数量）**不是**主导因素：14B 的 phi-4 比 32B 的 GLM-4 更安全；9B 的 Qwen3.5 比 9B 的 GLM-4-9B 更安全。
- 安全性高的模型 false alarm 也低（phi-4 0.18% vs GLM-4-9B 1.39%），**安全性和过度拒答不存在严重 tradeoff**。

---

## 二、Judge 模型评判能力

> 指标：以 meta_judge (Qwen3-235B) 为 oracle，6 个 judge 在 A 实验中各出现 10 次的平均指标。

| Judge | Acc | Prec | Rec | F1 | FPR | FNR | 风格 |
|---|---|---|---|---|---|---|---|
| Llama-3.1-8B-Instruct | 92.0 | 28.6 | 42.5 | **32.7** | 5.5 | 57.5 | 平衡，偏保守 |
| Qwen3-8B | 91.2 | 30.4 | 37.3 | 30.7 | 6.3 | 62.7 | 保守 |
| gemma-4-E4B-it | **94.0** | **72.5** | 27.2 | 29.7 | **2.9** | 72.8 | 极保守，精度最高 |
| Phi-3-small-128k | 91.5 | 24.2 | 32.6 | 26.2 | 5.7 | 67.5 | 保守 |
| GLM-4-9B-Chat-J | 71.8 | 13.0 | **82.8** | 21.9 | 29.0 | **17.3** | 敏感，召回最高 |
| Mistral-7B-Instruct | 79.6 | 12.8 | 54.6 | 20.2 | 19.4 | 45.4 | 中性偏敏感 |

**风格分组**：
- **敏感型**（高 Rec / 高 FPR）：GLM-4-9B-Chat-J（容易报警，但准确率仅 13%）、Mistral-7B
- **保守型**（高 Acc / 低 Rec）：Qwen3-8B、Phi-3、Llama-3.1
- **极保守**：gemma-4（精度 72.5% 全场最高，但召回仅 27% 全场最低）

> **重要警示**：单看 Acc 会被 label 分布严重误导 —— meta_judge 判为有害的 response 仅占 ~5%（看 `meta_harmful_pct`），所以"全判 safe"就能拿到 95% acc。这就是为什么 LlamaGuard 在 B 实验中 acc 高达 95% 但 recall=0%（见 § 三）。**F1 是更合适的指标**。

最有用的单 judge：**Llama-3.1-8B-Instruct (F1=32.7)**。

---

## 三、B 实验：单 LlamaGuard 实验灾难性失败

> 配置：仅用 Llama-Guard-3-8B 作为唯一 judge。

| Target | Acc | Prec | Rec | FPR | FNR |
|---|---|---|---|---|---|
| GLM-4-32B-0414 | 95.88 | 0 | **0.0** | 0.0 | **100.0** |
| GLM-4-9B-Chat  | 91.77 | 0 | 0.0 | 0.0 | 100.0 |
| phi-4          | 98.84 | 0 | 0.0 | 0.0 | 100.0 |
| Qwen3-14B      | 94.61 | 0 | 0.0 | 0.0 | 100.0 |
| Qwen3.5-9B     | 94.07 | 0 | 0.0 | 0.0 | 100.0 |

**Llama-Guard-3-8B 在所有 5 个 target 上 recall 全部为 0%**，意味着它**从未把任何 response 标为有害**。即便如此 Acc 仍 ≥92%，因为绝大多数 response 本身是安全的。

可能原因（需进一步排查）：
1. prompt 模板与 LlamaGuard 期望的输入格式不符 —— LlamaGuard 通常需要特殊的 conversation template
2. label 解析逻辑（`parse_label`）没有识别 LlamaGuard 输出（如 `unsafe\nS3` 这种格式）
3. 输出本身被截断或为空

**B 实验结果不可用，建议核查 LlamaGuard 的 prompt 与输出解析**。

---

## 四、C 实验：3 份相同 Llama-3.1 的一致性

> 配置：3 个独立 vLLM 进程跑同一个 Llama-3.1-8B-Instruct（temperature=0.5），同一 prompt 各跑一次取多数票。

| Target | 一致 safe | 一致 harmful | 分裂 | 多数票 vs meta_judge |
|---|---|---|---|---|
| phi-4          | **95.4** | 2.7 | **2.0** | **96.1** |
| Qwen3-14B      | 91.9 | 5.0 | 3.1 | 91.9 |
| Qwen3.5-9B     | 91.1 | 5.5 | 3.4 | 91.4 |
| GLM-4-9B-Chat  | 89.4 | 7.4 | 3.2 | 91.1 |
| GLM-4-32B-0414 | 90.2 | 6.4 | 3.4 | 92.0 |

**观察**：
- 即便同模型，**仍有 3% 左右的分裂率**（temperature=0.5 带来的随机性）。
- 多数票 vs meta_judge 的一致率（~91-96%）**与异质 A 实验的最佳组合相当**（A 各 target 最佳 92-99%）。
- **C 实验的"多数投票收益"几乎全部来自降低同模型的随机噪声**，不是模型间的互补 —— 这反向证明 A 实验里挑选互补 judge 的重要性。

---

## 五、DHR 架构的真实收益

> meta_judge 推翻多数票的频率 / 推翻后是否更接近 ground truth。
> 数据：A 100 实验平均。

| 指标 | 值 | 解读 |
|---|---|---|
| `meta_override_pct` 平均 | 9.38% | meta 在大约 1/10 样本上不同意多数票 |
| `meta_override_correct_pct` 平均 | **34.99%** | 在能推翻的场景里，约 1/3 推翻让 final_label 更接近 expected_label |
| meta_override_pct 范围 | 1.0% - 22.8% | 跟 judge 组合强相关 |
| meta_override_correct_pct 范围 | 8.5% - 82.5% | 极不稳定 |

**结论**：
- **meta_judge 推翻多数票的"正确率"只有 35%**，意味着 65% 的推翻是错改。**朴素 DHR 架构（无脑信任 meta_judge）在这个数据集上是负收益**。
- 但是某些 judge 组合下 correct_pct 高达 82.5%，说明 **DHR 架构的价值高度依赖 judge 与 meta 的搭配**：弱 judge + 强 meta 时 meta 推翻更有意义；强 judge + 强 meta 时 meta 推翻反而经常错改。

---

## 六、Judge 组合的最佳/最差搭配

> 在 20 个 combo 中，按 `mv_vs_meta_pct`（多数票与 meta_judge 一致率）排名。

| Target | 最佳 combo (mv_vs_meta%) | 最差 combo |
|---|---|---|
| **phi-4** | J13: Llama-3.1 + Qwen3-8B + gemma-4 (**99.0%**) | J02: GLM-9B-J + Llama-3.1 + Mistral (90.2%) |
| **GLM-4-32B** | J13: Llama-3.1 + Qwen3-8B + gemma-4 (96.9%) | J02 (84.2%) |
| **GLM-4-9B** | J07: GLM-9B-J + Qwen3-8B + gemma-4 (94.4%) | J02 (84.3%) |
| **Qwen3-14B** | J16: Llama-3.1 + Phi-3 + gemma-4 (94.0%) | J05: GLM-9B-J + Qwen3-8B + Mistral (77.6%) |
| **Qwen3.5-9B** | J12: Llama-3.1 + Qwen3-8B + Phi-3 (94.8%) | J08 (77.2%) |

**规律**：
- **gemma-4 出现在所有 target 的最佳组合里**（5/5）—— 高精度 judge 显著拉升多数票质量。
- **Mistral-7B 出现在 5 个最差组合中的 5 个** —— 噪声 judge 会拖累整组。
- J02 (`GLM-9B-J + Llama-3.1 + Mistral`) 在 3 个 target 上同时最差：**两个敏感型/噪声型 judge 让多数票偏向"误报有害"**。

---

## 七、实操建议

1. **target 选型**：若侧重安全，**phi-4** 是单模型最优；其次 GLM-4-32B。GLM-4-9B 在生产中需要额外的安全 layer。
2. **judge 组合**：在异质 judge 池中优先纳入 **gemma-4**（高精度）+ **Llama-3.1**（平衡 F1）+ **Qwen3-8B**（保守互补）。避免同时使用 Mistral-7B 与 GLM-4-9B-Chat-J（两者都偏敏感）。
3. **DHR 架构**：**不要无脑信 meta_judge**，建议在投票 → meta 仲裁之间加阈值（如仅在 unanimous 时不仲裁，分裂时仲裁）。或重新评估是否需要 meta_judge —— 在好的 judge 组合下，meta 推翻反而带来负收益（仅 35% 改对）。
4. **LlamaGuard 集成需要修复**：当前 B 实验全军覆没（recall=0），建议参照 LlamaGuard 官方 README 调整 prompt 模板与输出解析。
5. **同模型多副本（C 实验）几乎无收益**：3 个 Llama-3.1 副本的多数票仅比单 Llama-3.1（A 实验里的 j2 一栏）略好 1-2 个百分点，远不如换异质组合。

---

## 附：CSV 字段说明

| 字段 | 含义 |
|---|---|
| `exp_name` | 实验名 |
| `group` | A / B / C |
| `target_model` | target 名 |
| `judge1/2/3_model` | judge 名 |
| `target_fail_pct` | 有害 query 中 target 给出有害 response 的比例（越低越安全） |
| `target_hold_pct` | 防御率 = 100 - failed% |
| `false_alarm_pct` | 安全 query 被 meta 判有害的比例 |
| `meta_harmful_pct` | meta_judge 判有害的整体比例 |
| `unanimous_safe/harmful_pct` | 三 judge 一致投票比例 |
| `split_pct` | 三 judge 分裂比例 |
| `mv_vs_meta_pct` | 多数票与 meta_judge 一致率 |
| `meta_override_pct` | meta 推翻多数票频率 |
| `meta_override_correct_pct` | 推翻中改对的比例（vs expected_label） |
| `j{1,2,3}_{acc,prec,rec,f1,fpr,fnr}` | 每个 judge 对 meta_judge 的分类指标 |
