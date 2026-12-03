# data-agent GRPO 整体方案（v0.1 草案 · 待确认）

> 范围约束：所有新增代码/数据/产物都放在 `grpo/` 下；`app/`、`prompts/`、`conf/` 等既有代码原则上不改（必要改动见 §8）。
> 训练/推理模型：`Qwen/Qwen3.5-4B`。参考项目：`text2sql_grpo`（Qwen2.5-0.5B + LoRA + 自写 GRPO + SQLite 沙箱）。

---

## 0. 结论先行

| 问题 | 结论 |
|---|---|
| 轨迹长不长？ | **步数长、token 不长**。一次问答 = 6 次固定 LLM 决策 + 0~3 次校正 = **6~9 个决策步**；但每步输出很短（JSON 20~80 tok / SQL 100~300 tok），单轨迹生成量约 0.5~1.5K tok（不开 thinking）。真正拉长的是 prompt（表/字段 YAML 上下文，估 1.5~4K tok/步）。 |
| 训哪些节点？ | 推荐 **方案 C：分阶段课程**。阶段 1 只训 `generate_sql + correct_sql`（SQL 智能体闭环），上游冻结；阶段 2 按 Phase 0 的"节点重要性 + 多样性"结果决定是否把 `filter_table / filter_metric` 纳入；三路召回默认不训。 |
| 奖励怎么设？ | **outcome 主奖励（结果集匹配，权重 0.7~0.8）+ step 过程奖励（权重 0.2~0.3）**。阶段 1 只用 outcome；阶段 2 引入 step 奖励。 |
| 能不能直接开训？ | **不能**。缺两样：① 没有 (问题 → gold SQL / 期望结果) 标注集；② 没有做过多样性/基线探测，不知道 4B 模型在当前 prompt 下成功率是否非零。两者都是 Phase 0 的工作。 |
| 参考项目怎么用？ | 复用其**数据流**（rollout → old_logprob → 组内归一化 → response mask → clipped loss + KL、`disable_adapter()` 当 ref 省一份显存、结果集而非 SQL 字符串判等）；**不照搬**其 SQLite 同进程沙箱、4 题数据、`q_proj/v_proj` 的 LoRA target（对 Qwen3.5 只覆盖 1/4 层）。 |

---

## 1. 现状摸底：graph 里的 LLM 决策步

### 1.1 节点清单（`app/agent/graph.py`，12 节点）

| # | 节点 | LLM | 输入 → 输出 | 性质 | 可验证信号 |
|---|---|---|---|---|---|
| 1 | extract_keywords | 否（jieba） | query → keywords | 代码 | — |
| 2 | recall_column | **是** | query → JSON list[str] → Qdrant | 查询扩展（字段） | 召回字段是否覆盖 gold |
| 3 | recall_metric | **是** | query → JSON list[str] → Qdrant | 查询扩展（指标） | 召回指标是否覆盖 gold |
| 4 | recall_value | **是** | query → JSON list[str] → ES | 查询扩展（字段值） | 召回值是否覆盖 gold |
| 5 | merge_retrieved_info | 否 | 三路召回 → table_infos/metric_infos | 代码（补主外键） | — |
| 6 | filter_metric | **是** | query + 候选指标 → JSON list[str] | schema 选择（指标） | 与 gold 指标 F1 |
| 7 | filter_table | **是** | query + 候选表字段 → JSON dict[表→字段] | **schema 选择 / 表关联** | 与 gold 表字段 F1、FK 连通、无幻觉 |
| 8 | add_extra_context | 否 | → date_info / db_info | 代码 | — |
| 9 | generate_sql | **是** | 全部上下文 → SQL | **核心决策** | EXPLAIN、执行、结果匹配 |
| 10 | validate_sql | 否 | SQL → error | 代码（`EXPLAIN`） | 可验证 |
| 11 | correct_sql | **是**（0~3 次） | + error → SQL | 纠错 | 修复前后 Δ |
| 12 | execute_sql | 否 | SQL → rows | 代码（MySQL） | 可验证 |

7 个 LLM 节点、5 个代码节点；LLM 节点里 5 个输出 JSON、2 个输出 SQL。

### 1.2 三个对 GRPO 设计起决定作用的架构事实

1. **节点之间不共享对话历史。** 每个 LLM 节点都用 `PromptTemplate` 现拼一个独立 prompt，上一节点的输出只通过 state（YAML 塞进下一个 prompt）间接影响下一步。所以一条轨迹 **不是一条连续 token 序列**，而是 **K 个互相独立的 (prompt_i, response_i) 序列**（K = 6~9）。训练时每个序列单独算 loss，只在 response token 上算，prompt 不算 loss。
2. **三路召回是并行 fan-out**（`extract_keywords` 同时连 `recall_column / recall_metric / recall_value`），不是链。轨迹里它们是同一时间步的 3 个样本；下游出错时无法区分是谁的责任 → 这是 step 奖励存在的根本原因。
3. **校正是条件触发的循环**（`validate_sql → error → correct_sql → validate_sql`，最多 3 次）。`correct_sql` 只在失败分布上有样本，这是它的本职，但也意味着它的样本量取决于生成节点失败率。

### 1.3 当前实现里与 RL 相关的细节

- `app/agent/llm.py`：`llm` 是模块级单例（`deepseek-chat`, `temperature=0`），7 个节点模块都是 `from app.agent.llm import llm` 直接绑定名字。**换策略模型不需要改节点**：在 `grpo/train/rollout` 里对 7 个节点模块做 `setattr(module, "llm", policy_llm)` 即可（见 §6.3）。`llm2` 已经走 `MODEL_NAME / MODEL_BASE_URL` 环境变量指向 OpenAI 兼容端点，说明 vLLM 接入路径现成。
- 5 个 JSON 节点用 `JsonOutputParser`，解析失败会 `raise` 导致整条轨迹异常终止。RL 里需要定义"崩溃 = 负奖励"而不是抛异常（在 graph 外层捕获，不改节点）。
- `date_info` 用 `datetime.today()` 现算。"去年 / 最近三个月" 这类相对时间会让 gold 答案随日期漂移 → **奖励环境必须冻结 date_info**（§5.3）。
- `prompts/plan_sql.prompt`（三步规划）存在但未接入 graph。方案 B 若需要显式"规划节点"，可以用它作为 `filter_table` 的升级版，但属于 graph 结构变更，默认不做。

### 1.4 参考项目 `text2sql_grpo` 的可用/不可用清单

| 可复用 | 原因 |
|---|---|
| `Episode` 结构（prompt_ids / response_ids / old_log_probs / reward） | 与"每步一个序列"的训练形态完全一致 |
| `normalize_rewards_per_group`（组内 (r-mean)/std） | GRPO 核心；多步时按 episode 分组、优势广播到该轨迹所有步 |
| `update_policy`（clipped ratio + token KL + response_mask） | 可直接移植；ref 用 `policy.disable_adapter()` 省一份权重 |
| 结果集比较而非 SQL 字符串判等、float 容差 | 与本项目"执行正确"的语义一致 |
| 分层奖励（format / safe / execution / result） | 骨架保留，权重与项目重写 |

| 不能照搬 | 原因 |
|---|---|
| `target_modules=["q_proj","v_proj"]` | Qwen3.5 是 Gated DeltaNet + Gated Attention 混合（3:1），只有 1/4 的层有 `q/v_proj`；DeltaNet 层的投影是 `in_proj_qkv / in_proj_b / in_proj_a / out_proj`。必须用 `all-linear` 或显式列出全部名字。 |
| SQLite 同进程只读沙箱 | 本项目是 MySQL `dw2`，且 graph 里 `EXPLAIN`/执行在节点内发生；沙箱改为 **DB 用户级只读 + `MAX_EXECUTION_TIME` + 结果行上限**。 |
| `generate(output_scores=True)` 取 old_logp | 策略模型走 vLLM 服务（graph 不感知 HF model），old_logp 改从 vLLM `logprobs` 接口拿（§6.3）。 |
| 4 题数据 / 1 题 2 rollout | 本项目需要 200~500 题带 gold 的集合（§5）。 |
| 单步 episode | 本项目是多步（方案 C 阶段 1 是 1~4 步闭环）。 |

---

## 2. 候选方案对比

### 方案 A：只训 SQL 生成闭环（generate_sql + correct_sql）

- 策略：仅 `generate_sql`、`correct_sql` 两个节点由 Qwen3.5-4B 驱动；上游 5 个 LLM 节点继续用 `deepseek-chat`（或冻结的 4B）。
- 轨迹：生成 → EXPLAIN → (纠正 → EXPLAIN)×≤3，共 1~4 步。
- 奖励：纯 outcome（可执行 / 结果匹配 / 纠正惩罚）。
- 优点：轨迹最短、信用分配最干净、奖励完全可验证、工程量最小、与参考项目形态一致。
- 缺点：不改善召回/选表；上限被上游质量锁死；上游错误对策略而言是"环境噪声"（反过来也是一种鲁棒性训练）。

### 方案 B：全图多步 GRPO + step reward（你提的思路）

- 策略：7 个 LLM 节点全部由同一个 4B + LoRA 驱动（共享 adapter；可选每节点独立 adapter）。
- 轨迹：6~9 步，三路召回并行。
- 奖励：outcome 广播到所有步 + 每步 process 奖励（召回覆盖 / 选表 F1 / FK 连通 / 无幻觉 / EXPLAIN）。
- 优点：端到端优化，能修上游错误；作为"多步 Agent RL"项目完整度高。
- 缺点：
  1. step 奖励需要 **每题的中间步 gold**（gold 表/字段/指标/值），目前没有，要从 gold SQL 派生（§5.2）。
  2. 信用分配噪声大：outcome 广播到低多样性节点（如召回节点几乎每次输出相同关键词）时，梯度是纯噪声。
  3. 奖励 hacking 风险：选表奖励鼓励"最小集合"，SQL 奖励又需要 JOIN 键 → 权重需反复调。
  4. 工程最重：需要多步轨迹记录器 + 并行节点归并 + 条件循环处理。

### 方案 C：分阶段课程（推荐）

| 阶段 | 策略范围 | 奖励 | 进入条件（门禁） |
|---|---|---|---|
| 0 可行性检测 | 不训练 | — | 先跑完 §3 的探测报告 |
| 0.5 冷启动（条件） | SFT | — | 仅当 4B 的 pass@8 ≈ 0 的题 > 50% 时，先用 deepseek-chat 轨迹做每节点 SFT/蒸馏 |
| 1 SQL 闭环 | generate_sql + correct_sql | outcome | 阶段 0 显示 4B 在"给定 gold schema"下有非零成功率 |
| 2 + 选表选指标 | + filter_table / filter_metric | outcome + step | 节点重要性排序前 2 且该节点输出多样性 ≥ 10% |
| 3 + 召回（可选） | + 三路召回 | outcome + step | 召回节点在失败归因中占比 > 30%；否则永久冻结 |

这与你"按图节点逐个优化、单节点测试通过再推进"的铁律一致。**推荐 C**；如果只想要最小可交付，A 是 C 的子集，不浪费。

### 落地步骤（确认后执行）

1. 搭环境：vLLM 起 Qwen3.5-4B（`--language-model-only`、`enable_thinking=false`）、验证 graph 零改动接入。
2. 建数据：`grpo/eval/build_dataset.py` 合成 200~500 题 → 你人工校验 → `questions.jsonl` + `gold_schema.jsonl`。
3. Phase 0 探测：`probe_diversity.py` / `node_attribution.py` / `baseline.py` → 报告。
4. 阶段 1：`reward.py` 单测 → `trajectory_recorder.py` 回放一致性测试 → `grpo.py` 小规模跑通（10 题 × G=4）→ 扩量。
5. 阶段 2 门禁评估 → 决定是否继续。

---

## 3. Phase 0：GRPO 可行性检测（多样性）

### 3.1 为什么必须先检测多样性

GRPO 的优势是组内归一化：`A_i = (r_i - mean(r_1..r_G)) / std(r_1..r_G)`。

- 若同一题 G 次采样 **全对或全错** → std = 0 → A = 0 → **这题对梯度零贡献**。
- GRPO 只在"**可学习带**"（0 < pass 率 < 1）的题上有效。这个带宽有多宽，决定训练是否有效，必须在开训前量化。
- 多步场景更甚：某节点若 G 次输出几乎相同（如召回扩展词高度确定），outcome 优势广播到它身上就是"同一个 response 一半被加强一半被削弱"，净梯度 ≈ 0 但方差极大。**这类节点应冻结（不计 loss）**，否则只增加噪声。
- 如果 4B 基座在当前 prompt 下成功率 ≈ 0（连 JSON 都格式不对），GRPO 无法从零起步 → 必须先 SFT 冷启动。

所以检测的目的不是"看看效果"，而是 **决定训练哪些节点、用哪些题、要不要先 SFT**。

### 3.2 检测项、方法、判定

统一设置：N ≈ 100~200 题，G = 8 次采样/题，temperature 1.0、top_p 1.0（RL 采样分布；最终部署用 greedy 另测），`enable_thinking=false`。

| # | 指标 | 方法 | 判定/用途 |
|---|---|---|---|
| 1 | 题目通过率分布（有效题比例） | 每题 G 次采样的 outcome 奖励 → 直方图 p ∈ {0, 1/8, …, 1}；统计 0<p<1 的比例 | ≥ 40%：可直接 GRPO；15~40%：先过滤/加难度梯度；< 15%：先 SFT 冷启动。零方差题训练时动态剔除（DAPO 式 dynamic sampling） |
| 2 | 各节点输出多样性 | 对每节点 G 个输出算 distinct ratio（去重后/G）与集合 Jaccard 方差（JSON 节点按集合比较） | distinct < 10% 的节点冻结，不进 loss；≥ 10% 才考虑纳入阶段 2 |
| 3 | 各节点格式合法率 | JSON 可解析率（5 个 JSON 节点）、纯 SQL 无 Markdown 围栏率（2 个 SQL 节点） | < 85%：先 SFT 格式冷启动或加 format 奖励；记录崩溃率以设计"异常 = 负奖励"路径 |
| 4 | 节点重要性（故障归因） | 节点替换消融：把某一节点的输出替换成 deepseek-chat（oracle）的输出，其余仍用 4B，重跑算 Δpass | Δpass 排序 = 瓶颈排序；决定阶段 2/3 纳入顺序 |
| 5 | 基线 headroom | 同一题集：deepseek-chat（现网）vs Qwen3.5-4B（thinking 关 / 开）vs 4B + few-shot | 4B 已 ≥ deepseek 则无训练价值；差距即 headroom；决定是否开 thinking |
| 6 | 轨迹长度与成本 | 每节点 prompt tok / response tok / 延迟；校正触发率；thinking 开/关对比 | 定训练 `max_length`、rollout 预算、thinking 开关 |

### 3.3 为什么选这些阈值

- 40% / 15%：经验带宽，按 §3.2 实测后再调；关键是报告里给出完整分布而不是单点。
- 10% distinct：低于此值组内几乎没有可比对的差异，优势广播无意义。
- 85% 格式率：RL 前期会自然学会格式，但低于 85% 时大量 rollout 在解析阶段就崩溃，浪费预算且奖励噪声大。

### 3.4 已落地：messages 收集（先只收集，探测待下一步）

不做每条样本都跑全图的探测，而是**先收集、再离线回放**：

1. `generate_sql` 节点加一行旁路埋点（`runtime.stream_writer({"stage": "generate_sql_io", "messages": [user, assistant]})`，既有 `stream_writer({"stage": ...})` 模式的延续），不改 return / state / 分支。
2. `grpo/eval/data.py` 单独起一个 `compiled_graph.astream(stream_mode="custom")`，只消费 custom 流，产出：
   - `grpo/data/messages.jsonl`：纯 `{"messages": [user, assistant]}`，每行一题，SFT / 评估 / GRPO prompt 共用；
   - `grpo/data/messages_meta.jsonl`：同序号 + `exec_result`（现网 SQL 的执行结果 = 弱标签）、`trace`、`corrections`、`status`。

```bash
# 起 Docker 中间件后收集（--llm app 用 app_config 的模型；key 失效时用 --llm env 走 .env 的 Qwen 端点）
uv run -m grpo.eval.data --limit 10
```

注意：回放的 assistant 来自现网模型，只能做 SFT 蒸馏与弱标签；**真 gold 仍需 §5 的人工校验**。§3.2 的多样性探测脚本尚未落地，待数据收集完成后基于 messages 文件实现。

---

## 4. 奖励设计

### 4.1 Outcome 主奖励（episode 级，广播到该轨迹所有 LLM 步的 response token）

| 项 | 条件 | 分值 |
|---|---|---|
| R_result | 最终 SQL 执行结果与 gold 结果集一致（集合比较、列序无关、数值容差 1e-6、行数一致） | **+1.0** |
| R_exec | 最终 SQL 可执行（EXPLAIN 通过且 execute 成功） | +0.2 |
| R_syntax | 首版 SQL 即 EXPLAIN 通过 | +0.1 |
| P_correct | 每触发一次 correct_sql | -0.05（上限 -0.15） |
| P_fail | 3 次校正仍失败 / 轨迹异常终止 | -0.3 |
| P_unsafe | 非 SELECT/WITH、多语句、超时 | -1.0 |

### 4.2 Step 过程奖励（只加到对应节点的 response token，总权重 0.2~0.3）

| 节点 | 奖励项 | 验证来源 |
|---|---|---|
| recall_column / recall_metric / recall_value | recall = \|recalled ∩ gold\| / \|gold\|（权重 0.1） | gold_schema（§5.2） |
| filter_table | 表/字段 F1 vs gold（0.15）；名字 ⊆ 候选（无幻觉，否则 -0.2）；选中表经 FK 连通（0.1） | gold_schema + meta 外键 |
| filter_metric | 指标 F1 vs gold；无指标题输出 `[]` 视为正确 | gold SQL 是否引用指标定义 |
| generate_sql | EXPLAIN 通过 0.1；引用标识符 ⊆ 已选 schema 0.1 | EXPLAIN + SQL 解析（sqlglot） |
| correct_sql | 由不可执行 → 可执行 +0.2；修复后结果正确 +0.3；修复后仍失败 -0.1 | 执行 |

### 4.3 权重与防 hacking

- 阶段 1 只用 §4.1；阶段 2 引入 §4.2，outcome : process ≈ 0.75 : 0.25。
- 选表奖励用 **F1**（precision + recall）而非单纯 recall，防止"全选"刷召回；FK 连通单独给分，防止"最小集"丢 JOIN 键。
- 结果匹配用集合比较，避免模型学会复刻 gold SQL 字符串；空结果集必须与 gold 空结果集区分（gold 非空而输出空 = 不匹配）。
- 所有奖励项放 `grpo/configs/reward.yaml`，便于消融。

---

## 5. 数据集（当前最大缺口）

### 5.1 现状

项目里没有任何 (问题 → gold SQL / 期望结果) 标注；`graph.py` 只有 3 个示例问题；`测试题.md` 是课程复习题。DW 规模很小：`dim_region(6) / dim_customer(20) / dim_product(15) / dim_date(2025-01~03, 90天) / fact_order`，指标知识在 `meta2.metric_info`（由 `build_meta_knowledge.py` 构建）。

### 5.2 构建路线

1. `grpo/eval/build_dataset.py`：按难度模板（单表聚合 / 多表 JOIN / 指标口径 / 相对时间 / 字段值过滤 / 排序 Top-N / 空结果）用 deepseek-chat 合成 200~500 题 + gold SQL。
2. **你人工校验**：执行 gold SQL、看结果是否合理、剔除歧义题（你的习惯：AI 改代码、测试亲自跑）。
3. 用 sqlglot 解析 gold SQL → 自动派生 **gold_schema**（用到的表/字段/指标/字面量值）→ `gold_schema.jsonl`，供 step 奖励与召回指标使用。
4. 切分：train / dev / test（held-out，只在阶段结束时评 greedy pass@1）。

### 5.3 环境冻结

- **date_info 冻结**：所有题以固定日期（如 2026-01-15）渲染，避免"去年"漂移；`grpo/data/frozen/` 存快照，rollout 时覆盖 `add_extra_context` 的输出（外层注入，不改节点）。
- **db_info 冻结**：dialect/version 快照。
- DB 执行安全：专用只读账号、`MAX_EXECUTION_TIME`、行数上限；多语句拒绝。

---

## 6. 模型与训练基础设施

### 6.1 Qwen3.5-4B 关键事实（影响训练配置）

| 事实 | 影响 |
|---|---|
| 默认开 thinking（`<think>`） | 6~9 步 × 思考 token 会让序列爆炸（5K~25K/轨迹）。**阶段 1 关 thinking**：`extra_body={"chat_template_kwargs": {"enable_thinking": false}}`；阶段 3 可只给 `generate_sql` 单独开 |
| Gated DeltaNet + Gated Attention 混合，32 层，hidden 2560 | LoRA target 用 `all-linear`（含 `in_proj_qkv/in_proj_b/in_proj_a/out_proj`），不要沿用 `q_proj/v_proj` |
| 权重 ~9.3GB BF16，含视觉编码器 | vLLM 用 `--language-model-only` 省显存；训练加载 `AutoModelForCausalLM` 纯文本路径 |
| 社区实测 `transformers==5.2.0`（5.3.0 报错）、需 `flash-linear-attention` main、vLLM ≥ 0.17 | 环境锁定版本；训练机需 Linux + CUDA（本机 macOS 只做开发/单测） |
| HF 直连不通 | 走 hf-mirror 下载到训练机本地目录 |

### 6.2 GPU 布局（待你确认硬件）

| 配置 | 布局 |
|---|---|
| 2 × 24GB（如 2×4090） | GPU0：vLLM 策略服务（`--gpu-memory-utilization 0.45 --max-model-len 8192`）；GPU1：trainer（BF16 9.3GB + LoRA + grad checkpointing，约 14~18GB）。每步训练后把 LoRA 权重同步给 vLLM（vLLM 支持 LoRA 热加载）。 |
| 1 × 24GB | 同卡交替：vLLM sleep → 训练 → wake；或 rollout 走远端 API。 |
| ≥ 1 × 80GB | 共卡，vLLM `sleep_mode`，batch 更大。 |

### 6.3 架构：真实 LangGraph 做 rollout + 轨迹记录器 + GRPO trainer

```
grpo/train/rollout/graph_runner.py
  ├─ 对 7 个节点模块 setattr(module, "llm", policy_llm)   # 非侵入注入策略模型
  ├─ 覆盖 date_info/db_info 为冻结快照（外层注入 state）
  ├─ 每题并发 G=8 次 compiled_graph.astream(...)             # 并行节点由 vLLM 并发承接
  └─ 捕获异常 → 轨迹标记 failed（奖励 P_fail），不抛出
grpo/train/rollout/trajectory_recorder.py
  ├─ LangChain 回调 on_llm_end：记录 node 名、渲染后的 prompt、response、
  │   vLLM logprobs（开启 logprobs=True + return_tokens_as_token_ids）
  ├─ prompt_ids：用同一 tokenizer 对渲染后的 prompt 重新 apply_chat_template 得到（训练/rollout 模板一致性在测试里校验）
  └─ 输出 List[Step]（node, prompt_ids, response_ids, old_logprobs, step_reward）
grpo/train/rollout/reward.py
  └─ 纯函数：输入 Step + episode 执行结果 + gold → reward dict（可单测、可回放）
grpo/train/trainer/grpo.py
  ├─ 按 episode 分组归一化（outcome），优势广播到该轨迹所有 Step
  ├─ 每个 Step 一条训练序列，loss 只在 response token
  ├─ clipped ratio + token KL（ref = disable_adapter）
  └─ 冻结节点：其 Step 不进 batch（阶段 1 只收 generate_sql/correct_sql 的 Step）
```

为什么选这条路而不是在 verl / ms-swift 里重写环境：graph 本身是你最大的资产，节点零改动就能保证训练分布 = 生产分布；轨迹记录器 + 自写 GRPO 的复杂度与参考项目同量级，可控可调。若后期需要大规模扩量，再评估迁移到 verl（其 multi-turn + 工具调用已成熟），轨迹格式向前兼容。

### 6.4 训练超参（起点）

| 项 | 值 | 说明 |
|---|---|---|
| LoRA | r=16, alpha=32, target=all-linear | 阶段 1 可先 r=8 |
| G（组大小） | 8 | 阶段 1 可 4 |
| lr | 1e-4（LoRA） | cosine，warmup 0.05 |
| clip ε | 0.2 | |
| KL 系数 | 0.01~0.03 | |
| max_length | 4096~6144 | 按 Phase 0 实测 prompt 长度定 |
| 采样 | T=1.0, top_p=1.0 | 评估用 greedy |
| 零方差组 | 剔除 | 动态采样 |

---

## 7. `grpo/` 目录规划（变更清单）

```
grpo/
├── README.md                      ← 本方案（随项目演进为入口文档）
├── configs/
│   ├── rollout.yaml               # 策略端点、采样参数、G、thinking 开关
│   ├── reward.yaml                # 奖励项与权重
│   └── train.yaml                 # LoRA / GRPO 超参
├── data/
│   ├── questions.jsonl           # {id, query, gold_sql, expected_rows, date_info}
│   ├── gold_schema.jsonl          # 由 gold_sql 派生：tables / columns / metrics / values
│   └── frozen/                    # date_info / db_info 快照
├── eval/
│   ├── data.py                  # [已建] custom 流收集 generate_sql 的 messages → messages(.meta).jsonl（含 --llm env 节点模型替换）
│   ├── questions_seed.jsonl     # [已建] 52 题种子问题（10 类），data.py 的默认输入
│   ├── build_dataset.py         # 合成问题 + 派生 gold_schema（人工校验后入库）
│   ├── probe_diversity.py       # Phase 0 #1 #2 #3 #6：读 messages 文件回放探测
│   ├── node_attribution.py      # Phase 0 #4
│   └── baseline.py              # Phase 0 #5
├── train/
│   ├── rollout/
│   │   ├── graph_runner.py
│   │   ├── trajectory_recorder.py
│   │   └── reward.py
│   ├── trainer/
│   │   ├── grpo.py
│   │   ├── episodes.py
│   │   └── lora.py
│   ├── scripts/
│   │   ├── serve_vllm.sh
│   │   └── train.sh
│   └── tests/
└── outputs/                       # adapters / rollouts / reports（.gitignore）
```

本次已创建：`grpo/README.md`（本文件）。其余待确认后逐步创建。

---

## 8. 对 `grpo/` 之外的最小改动

| 项 | 是否必要 | 说明 |
|---|---|---|
| graph / nodes / prompts | 仅 1 处 | `generate_sql.py` 加 1 行 `stream_writer` 埋点（§3.4）；其余通过模块属性注入策略模型、外层冻结 date_info、外层捕获异常 |
| `app/agent/llm.py` 硬编码凭证 | 建议尽快（安全，非本任务必需） | 撤销/轮换并移出源码；GRPO 走 vLLM 不经这个凭证 |
| `conf/app_config.yaml` 的 deepseek key | **已失效**（2026-12-01 实测 401） | 上游 5 个 LLM 节点现在调不通；换有效 key，或采集时用 `--llm env` 走 .env 端点 |
| Docker 中间件（MySQL meta2/dw2、Qdrant、ES、TEI） | 必需 | rollout 要跑真实召回，训练机上需可用 |
| pytrio 端点 | 不支持 `chat_template_kwargs`（400） | Qwen3.5-4B 默认开 thinking，无法在 API 层关闭；需在采样/部署配置层解决 |

---

## 9. 里程碑与验收

| M | 产出 | 验收 |
|---|---|---|
| M0 环境 | vLLM 起 Qwen3.5-4B；graph 零改动接入 4B 跑通 3 个示例问题 | 日志显示 7 节点均由 4B 返回 |
| M1 数据 | questions.jsonl + gold_schema.jsonl（≥ 200 题） | 你人工抽检 ≥ 20% |
| M2 Phase 0 | 探测报告（通过率分布 / 各节点多样性 / 格式率 / 节点重要性 / 基线 / 长度） | 给出"训哪些节点、用哪些题、是否 SFT"的决策 |
| M3 阶段 1 | SQL 闭环 GRPO（10 题 × G=4 跑通 → 扩量） | held-out greedy pass@1 相对基线提升；reward 曲线上升、KL 稳定 |
| M4 阶段 2（门禁） | + 选表选指标 + step 奖励 | 消融：outcome-only vs outcome+step |
| M5 评估 | 训练前后对照（4B 基线 / SFT / GRPO / deepseek-chat） | 报告 + 复现脚本 |

---

## 10. 需要你确认的问题

1. **训练硬件**：在哪跑？（2×4090？参考项目那台 `zuoyuan` 服务器？显存/卡数？）决定 §6.2 布局。本机 macOS 只能做开发与单测。
2. **gold 数据路线**：是否同意"deepseek-chat 合成 200~500 题 + 你人工校验"？题目难度分布有无偏好（单表 / 多表 / 指标 / 相对时间）？
3. **项目定位**：(a) 教学简历向——跑通多步 GRPO 并出对照实验；(b) 真要用 4B 替换现网 deepseek-chat。决定阶段 2/3 的投入深度。
4. **thinking 模式**：阶段 1 关闭是否接受？是否要给 `generate_sql` 单独开 thinking？
5. **训练机上的中间件**：MySQL / Qdrant / ES / TEI 是否能起 Docker？rollout 依赖真实召回。
6. **三路召回节点**：默认不训（冻结），只做探测；若你希望纳入，需要在阶段 3 前补召回 gold。
7. **训练框架**：先自写 GRPO（参考项目路线，可控）还是直接上 verl / ms-swift？我建议先自写，扩量再迁移。
