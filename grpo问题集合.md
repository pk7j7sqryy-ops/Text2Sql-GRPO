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

## 附：本次采样数据明细

- 采样文件：`outputs/rollouts_20261203_093453.jsonl`
- 组数：52（缺 group 38），group_size=8，共 408 条 rollout
- reward_config：format 0.1 / explain 0.3 / execution 0.5 / nonempty 0.1 / correctness 1.0
- 统计脚本：`python3 -c "..."`（按需重跑，见会话记录）
