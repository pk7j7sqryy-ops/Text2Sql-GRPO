"""GRPO（Group Relative Policy Optimization）离线训练数据与评测工具包。

包内模块各司其职：
- ``data.py``（``grpo.eval.data``）：跑完整 agent graph，旁路采集 generate_sql 节点的
  对话样本，产出训练样本 ``test-messages.jsonl``。
- ``llm-request.py``：对每个 prompt 独立采样 N 条 SQL 并逐条算奖励，产出 ``rollouts.jsonl``。
- ``reward.py``：SQL 可解释奖励 + 只读安全门 + 与 gold（expected_rows）的正确性判定。
- ``eval.py``：对 ``rollouts.jsonl`` 统计 pass@1 / pass@N / 逐样本正确率。
- ``train.py``：GRPO 训练入口（当前为占位，尚未实现）。
"""
