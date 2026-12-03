# GRPO 训练问题集合

> 记录 GRPO（Text2SQL-Agent）训练与采样过程中遇到的问题、现象与解决方式，便于回溯。
> 采样数据：`outputs/rollouts_20261203_093453.jsonl`（52 组 × 8 条，共 408 条 rollout）。

---

## 问题 1：训练中 reward 塌陷，degenerate 比例飙到 100%

**现象**

```
Step 24 | reward: 1.397 | degenerate: 0%   | datums: 32
Step 25 | reward: 0.100 | degenerate: 100% | datums: 0
Step 26 | reward: 0.081 | degenerate: 75%  | datums: 8
Step 27 | reward: 0.100 | degenerate: 100% | datums: 0
Step 28 | reward: 0.100 | degenerate: 100% | datums: 0
Step 29 | reward: 0.100 | degenerate: 100% | datums: 0
Step 30 | reward: 0.100 | degenerate: 100% | datums: 0
Step 31 | reward: 0.100 | degenerate: 100% | datums: 0
Step 32 | reward: 0.100 | degenerate: 100% | datums: 0
```

- Step 24 正常（reward 1.397，无退化），Step 25 起 reward 直接掉到 0.100、degenerate 100%、有效 datums 归零，之后持续不恢复。

**根因**

MySQL 服务炸了，评分阶段拿不到奖励（explain/execution/correctness 全部失败），只剩 format 分 0.1。奖励缺失导致 advantage 全 0、无训练信号，样本被判为 degenerate，datums 为 0。

**解决**

重启 MySQL 服务，恢复评分链路后奖励恢复正常。

> 经验：reward 骤降到 0.100 且 degenerate 100% 是"评分基础设施挂了"的典型信号（0.1 = 只有 format 分），优先排查 DB / 评分依赖，而非模型或训练逻辑。

---

## 问题 2：奖励二分现象明显，reward 集中在两端

**现象**

reward 只落在 6 个离散值上，且高度集中在两端（0.1 与 2.0）：

| reward | 条数 | 占比 | 含义 |
|--------|------|------|------|
| 0.1（只有 format 分） | 137 | 33.6% | 未过 explain/执行，或执行失败 |
| 0.4 | 3 | 0.7% | format + nonempty |
| 0.9（缺 correctness） | 57 | 14.0% | 执行成功但结果不对 |
| 1.0 | 67 | 16.4% | 正确（部分子项） |
| 1.9 | 12 | 2.9% | 接近满分 |
| 2.0（满分，含 correctness） | 132 | 32.4% | 完全正确 |

**关键指标**

- 全局均值 1.0294，全局 std 0.789，范围 0.1 ~ 2.0。
- 组内 std：min 0.0 / max 0.950 / 均值 0.487；组内极差均值 1.30。
- **7 / 51 组 std==0**（8 条全 0.1 或全 2.0），这些组 advantage 全 0、无训练信号，`step6` 会跳过，约 14% 的组不产生梯度。

**reward 分布直方图**

![reward 分布](outputs/reward_hist.svg)

**分析结论**

1. reward 判别力主要来自「是否拿到 correctness 分（+1.0）」这个二元开关，而非连续精细梯度——这是离散加权奖励的固有特性。
2. **不应除以 std**：GRPO 官方实现是组内减均值（`advantage = reward - mean(group)`），不除标准差。组内 std 均值 0.487 且 7 组为 0，除 std 会除零（需 eps 兜底）且人为拉平「满分 vs 0.1」的强信号。
3. 减均值已天然消除组间难度差（有的组全对、有的组全错，组均值 0.1~2.0），无需额外处理。

**待解决 / 后续方向**

- 14% 的组（7/51）整组同分被跳过：考虑提高 `group_size` 降低「整组同分」概率，或对同分组重新采样。
- 二分分布下 correctness（+1.0）权重过大，可评估是否拆分 correctness 为多级梯度（如部分列正确给部分分），让 reward 更有区分度。

---

## 问题 3：模型生成 SQL 类型错误，MySQL 每行刷一条 warning（未考虑 warning ≠ error）

**现象**

训练采样日志被刷屏：

```
Truncated incorrect DOUBLE value: '2025Q1'
Truncated incorrect DOUBLE value: '2025Q1'
...（重复数百条）

Incorrect datetime value: '2025'
Incorrect datetime value: '2025'
...（重复数百条）
```

**根因**

1. 模型生成的 SQL 里出现类型错误写法，例如：
   - `cast(concat(dd.year, dd.quarter) as double)` → 把字符串 `'2025Q1'` 强转数字，触发 `Truncated incorrect DOUBLE value`；
   - 把 `'2025'`（年份字符串）直接塞进 datetime 字段比较，触发 `Incorrect datetime value: '2025'`。
2. **这些都是 MySQL 的 warning，不是 error**。SQL 依然「执行成功」（`execute_ok=True`），所以：
   - `reward.py` 里的 `execution` 分照常拿到（0.5 分）；
   - `try/except` 根本抓不到（warning 不抛异常）；
   - MySQL 对表里**每一行**数据刷一条 warning，表有多少行就刷多少条，日志被刷爆。

**三个典型例子（都能 EXPLAIN 通过、能执行，但刷 warning）**

**例 1：字符串强转数字比较（`Truncated incorrect DOUBLE value`）**

```sql
SELECT dc.member_level, SUM(f.order_amount) AS gmv
FROM fact_order f
JOIN dim_customer dc ON dc.customer_id = f.customer_id
JOIN dim_date dd ON dd.date_id = f.date_id
WHERE dd.quarter = 'Q1'
  AND CAST(f.date_id AS DOUBLE) = CAST(CONCAT(dd.year, dd.quarter) AS DOUBLE)
GROUP BY dc.member_level
ORDER BY dc.member_level;
```

问题：`CONCAT('2025','Q1')` = `'2025Q1'` 被 `CAST(... AS DOUBLE)` 强转数字，MySQL 无法转换，**每一行**都刷一条 `Truncated incorrect DOUBLE value: '2025Q1'`。正确写法应是字符串直接比较 `f.date_id = CONCAT(dd.year, dd.quarter)`，而不是 cast 成 double 硬比。

**例 2：年份字符串塞进 datetime 字段（`Incorrect datetime value`）**

```sql
SELECT COUNT(*) AS order_cnt
FROM fact_order f
WHERE f.date_id = '2025';
```

问题：`'2025'` 是年份字符串，塞进 datetime 类型的 `date_id` 字段，MySQL 无法把它解析成合法 datetime（至少需要 `YYYY-MM-DD`），每一行都刷 `Incorrect datetime value: '2025'`。正确写法应是范围查询 `f.date_id >= '2025-01-01' AND f.date_id < '2026-01-01'` 或用 `YEAR(f.date_id) = 2025`。

**例 3：隐式类型转换比较（datetime 字段与字符串用 `=` 比较）**

```sql
SELECT f.order_id, f.order_amount
FROM fact_order f
WHERE f.order_date = 20250315;
```

问题：`order_date` 是 datetime，`20250315` 是整数，MySQL 会做**隐式类型转换**，把 datetime 转成数字（`20250315000000`）再比较，永远不等，且每一行都可能刷类型转换 warning。正确写法应是字符串字面量加引号 `f.order_date = '2025-03-15'`。

**共同点**：这三类 SQL 都能通过 `EXPLAIN`（语法合法）、都能执行（`execute_ok=True`），只是每行刷 warning。因此 `reward.py` 的 `execution` 分照拿，模型被训练成「生成能执行但类型乱来的 SQL」。

**关键教训**

**评分时没有考虑到「warning ≠ error，SQL 依然执行成功」的情况。** 类型错误但语法合法的 SQL 被当成了「可执行」的满分 SQL，模型因此能稳定拿到 execution 分。

**这进一步坐实了 reward hacking（奖励黑客）**：

- 模型大量生成「类型乱来但能执行」的 SQL（`'2025'` 塞 datetime、`'2025Q1'` cast double）；
- 这些 SQL 能执行 → 拿 `execution=0.5` 分；
- GRPO 于是奖励「能执行但类型乱来」的 SQL，模型越来越爱生成这种写法；
- 最终正确率崩盘（见问题 4）。

**解决方向**

1. **降 execution 权重**：`GRPO_REWARD_EXECUTION` 从 0.5 降到 0.1 甚至 0.05，让「能执行」退化为很小的 shaping，不再是主要得分来源。
2. **correctness 绝对主导**：`GRPO_REWARD_CORRECTNESS=1.0`，其余 format/explain/execution/nonempty 合计 ≤ 0.3，让「结果对不对」成为唯一主要信号。
3. **（治标）抑制 warning 刷屏**：在 `reward.py` 执行 SQL 处设置 `sql_mode`（如 `NO_ZERO_DATE`、`STRICT_TRANS_TABLES`）或关闭 warning 输出，让日志干净，便于排查。
4. **（治本）查 schema 注释**：确认训练数据里有没有明确告诉模型 `date_id` / `year` / `quarter` 字段的真实类型。若注释缺失，模型只能靠 `cast` 硬猜，这是类型错误的源头。

---

## 问题 4：训练越久正确率越低 —— reward hacking 的实锤（checkpoint 对比）

**现象**

用同一套评估题（49 题 × 8 采样）分别跑三个权重，正确率随训练步数**先升后崩**：

| 评估节点 | 文件 | pass@1 | pass@8 | 逐样本正确率 |
|---|---|---|---|---|
| 训练前 baseline（基座模型） | `outputs/test-messages_20261203_135442.txt` | 38.78% | 59.18% | 36.73% |
| checkpoint 45 步 | `outputs/Text2sql-Agent-Grpo-ckpt-45.txt` | 44.90% | 48.98% | 46.17% |
| checkpoint 60 步 | `outputs/Text2sql-Agent-Grpo-ckpt-60.txt` | 28.57% | 30.61% | 29.85% |

**根因分析**

这是典型的**奖励黑客（reward hacking）曲线**：

1. **前期小幅上升**：45 步时 pass@1 从 38.78% 升到 44.90%，模型确实在「能拿分的题」上进步了。
2. **后期崩盘**：继续训到 60 步，pass@1 暴跌到 28.57%、pass@8 从 59.18% 崩到 30.61%，**比训练前 baseline 还低**，灾难性遗忘 + 奖励信号失效叠加。
3. **为什么越训越差**：reward 权重配比错误（execution=0.5 太高、correctness=1.0 不主导），模型在后期学会了「生成能执行但答非所问/类型乱来的 SQL」来稳定拿 execution 分（见问题 3 的 warning 刷屏），而不是「生成正确的 SQL」。随着训练推进，这种 reward hacking 行为被强化，正确率持续下滑。

**证据链（与问题 3 闭环）**

1. reward 里 execution 权重高 → 模型只要能执行就拿高分；
2. 「类型错误但语法合法」的 SQL 能执行 → 拿 execution 分（warning 不是 error，问题 3）；
3. 模型反复生成 `cast(... as double)`、`'2025'` 塞 datetime 这类写法 → 刷 warning 但持续得分；
4. 结果：越训越爱钻空子，正确率从 44.90% 崩到 28.57%。

**解决方向（与问题 3 一致，是同一根因的两个表现）**

1. 降 execution 权重、correctness 主导（见问题 3）。
2. 用 checkpoint 定期评估（每 20% 已实现）监控正确率曲线，一旦发现「越训越差」立即停训回滚到 best 权重——本次 45 步其实是更优权重，60 步已崩。

> 结论：**这组 checkpoint 对比是 reward hacking 的直接证据**。45 步是当前最优 checkpoint，应回滚到 45 步权重，而不是继续训到 60 步甚至更多。

---

## 附：本次采样数据明细

- 采样文件：`outputs/rollouts_20261203_093453.jsonl`
- 组数：52（缺 group 38），group_size=8，共 408 条 rollout
- reward_config：format 0.1 / explain 0.3 / execution 0.5 / nonempty 0.1 / correctness 1.0
- 统计脚本：`python3 -c "..."`（按需重跑，见会话记录）

## 附：checkpoint 评估对比明细

- 评估题集：49 题 × 8 采样（`test-messages` 系列，含 1 题无 gold 排除在分母外）
- baseline 权重：基座模型（未训练），pass@1=38.78%
- 45 步权重：`Text2sql-Agent-Grpo-ckpt-45`，pass@1=44.90%（当前最优）
- 60 步权重：`Text2sql-Agent-Grpo-ckpt-60`，pass@1=28.57%（已崩）
- 注意：`eval_20261203_093335` / `eval_20261203_105942` 用的是另一套 51 题 × 4/8 采样的题集，与 49 题那套**不可直接对比**（题面、采样数均不同）。
