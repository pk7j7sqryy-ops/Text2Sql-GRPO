"""GRPO 训练样本采集子包。

``data.py`` 跑完整 agent graph、采集 generate_sql 节点对话样本，产出训练样本
``test-messages.jsonl``。运行需在项目根目录启动 Docker 中间件（MySQL/ES/Qdrant/Embedding）。
"""
