"""运行 DataAgent 并收集 generate_sql 节点的对话样本。

脚本从问题 JSONL 逐条读取 query，调用完整 agent graph，通过
``stream_mode="custom"`` 旁路捕获 generate_sql 节点产生的 user/assistant messages，
不修改 agent 的 state、返回值或图分支。运行前需在项目根目录启动 Docker 中间件，
并确保应用配置及所需环境变量可用。

输入：
    ``--questions`` 指定 UTF-8 编码的 JSONL 文件，每行是一个问题对象，至少包含
    ``id`` 和 ``query``；可选 ``category``、``difficulty``、``expected_rows``。
    ``--limit`` 可限制处理前 N 条，``--concurrency`` 设置并发数，
    ``--llm`` 选择应用配置中的模型或使用 .env 的模型端点。

输出（UTF-8 JSONL，每行一条记录）：
    ``--out``（默认 ``grpo/data/test-messages.jsonl``）每条记录对齐训练样本格式：
    ``id`` / ``category`` / ``query`` / ``messages``（user+assistant）/
    ``expected_rows``（gold 结果，问题文件里给才透传，否则 null）/
    ``status`` / ``error`` / ``captured_at`` / ``elapsed_s`` / ``model`` / ``difficulty``。
    ``difficulty`` 在问题文件未显式提供时按 ``category`` 自动映射（easy/medium/hard）。

示例（项目根目录）：
    ``uv run -m grpo.eval.data --questions grpo/eval/questions_seed.jsonl --limit 10``
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parents[2]
IO_STAGE = "generate_sql_io"  # 节点埋点 stage 名

from app.core.log import logger  # noqa: E402  统一用项目 logger（带 request_id patch）


# ---- 难度分级：category -> easy/medium/hard ----
# 按业务定义的三档：
#   🟢 easy    group_by / filter_value / count_distinct（单维度汇总、单条件过滤、去重计数）
#   🟡 medium  topn / relative_time / metric（分组排序 limit、时间维度关联、指标口径）
#   🔴 hard    join_multi / ratio（多表 JOIN、占比/子查询/窗口函数）
# 遗留类别 single_agg / empty_result 归入 easy。
_DIFFICULTY_MAP = {
    # easy
    "group_by": "easy",
    "filter_value": "easy",
    "count_distinct": "easy",
    "single_agg": "easy",
    "empty_result": "easy",
    # medium
    "topn": "medium",
    "relative_time": "medium",
    "metric": "medium",
    # hard
    "join_multi": "hard",
    "ratio": "hard",
}


def map_difficulty(category: str | None) -> str | None:
    """按 category 映射难度；未知类别返回 None（不臆造）。"""
    if not category:
        return None
    return _DIFFICULTY_MAP.get(category)


def load_questions(path: Path) -> list[dict]:
    """逐行读取 UTF-8 JSONL 问题文件，返回问题对象列表（跳过空行）。"""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ---- 可选：非侵入替换 graph 里 7 个 LLM 节点的模型（--llm env）----
# 节点模块都是 `from app.agent.llm import llm` 直接绑定名字，所以先导入 app.agent.graph
# （触发节点模块加载），再对每个模块 setattr；不改编译好的图，不改 conf/。
LLM_NODE_MODULES = (
    "app.agent.nodes.recall_column",
    "app.agent.nodes.recall_metric",
    "app.agent.nodes.recall_value",
    "app.agent.nodes.filter_metric",
    "app.agent.nodes.filter_table",
    "app.agent.nodes.generate_sql",
    "app.agent.nodes.correct_sql",
)


def inject_env_llm(temperature: float = 0.0) -> list[str]:
    """把 7 个 LLM 节点的 llm 换成 .env 的 MODEL_NAME / MODEL_API_KEY / MODEL_BASE_URL，返回被替换的节点名。"""
    from importlib import import_module

    from langchain.chat_models import init_chat_model

    missing = [k for k in ("MODEL_NAME", "MODEL_API_KEY", "MODEL_BASE_URL") if not os.getenv(k)]
    if missing:
        raise SystemExit(f"缺少环境变量: {missing}，检查 .env")
    import app.agent.graph  # noqa: F401  确保节点模块已加载

    model = init_chat_model(
        model=os.getenv("MODEL_NAME"),
        model_provider="openai",
        api_key=os.getenv("MODEL_API_KEY"),
        base_url=os.getenv("MODEL_BASE_URL"),
        temperature=temperature,
    )
    replaced = []
    for name in LLM_NODE_MODULES:
        setattr(import_module(name), "llm", model)
        replaced.append(name.rsplit(".", 1)[-1])
    return replaced


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


async def run_one(
    item: dict,
    dw_session_factory,
    meta_session_factory,
    es_client,
    qdrant_client,
    embedding_client,
) -> dict:
    """跑完整 graph，只消费 custom 流；拿 generate_sql 的 messages，顺带记执行结果与节点轨迹。"""
    from app.agent.context import DataAgentContext
    from app.agent.graph import compiled_graph
    from app.agent.state import DataAgentState
    from app.repositories.es.value_es_repository import ValueESRepository
    from app.repositories.mysql.dw_mysql_repository import DWMysqlRepository
    from app.repositories.mysql.meta_mysql_repository import MetaMysqlRepository
    from app.repositories.qdrant.column_qdrant_repository import ColumnQdrantRepository
    from app.repositories.qdrant.metric_qdrant_repository import MetricQdrantRepository

    started = time.time()
    category = item.get("category")
    record: dict[str, Any] = {
        "id": item["id"],
        "category": category,
        "query": item["query"],
        "messages": None,
        "expected_rows": item.get("expected_rows"),
        "status": "error",
        "error": None,
        "captured_at": datetime.now().isoformat(timespec="seconds"),
        "difficulty": item.get("difficulty") or map_difficulty(category),
    }

    try:
        async with dw_session_factory() as dw_session, meta_session_factory() as meta_session:
            context = DataAgentContext(
                dw_mysql_repo=DWMysqlRepository(dw_session),
                meta_mysql_repo=MetaMysqlRepository(meta_session),
                value_es_repo=ValueESRepository(es_client),
                column_qdrant_repo=ColumnQdrantRepository(qdrant_client),
                metric_qdrant_repo=MetricQdrantRepository(qdrant_client),
                embedding_client=embedding_client,
            )
            async for chunk in compiled_graph.astream(
                DataAgentState(query=item["query"], fail_count=0),
                context=context,
                stream_mode="custom",
            ):
                if not isinstance(chunk, dict):
                    continue
                if chunk.get("stage") == IO_STAGE:
                    record["messages"] = chunk["messages"]
        record["status"] = "ok" if record["messages"] else "error"
    except Exception as e:  # noqa: BLE001  收集脚本：记录失败原因，已拿到的 messages 仍然保留
        record["error"] = str(e)[:500]
        record["status"] = "messages_only" if record["messages"] else "error"
        logger.error("[{}] 收集中断: {}", item["id"], record["error"])

    record["elapsed_s"] = round(time.time() - started, 2)
    return record


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", type=Path, default=ROOT / "grpo/eval/questions_seed_validation.jsonl")
    parser.add_argument("--out", type=Path, default=ROOT / "grpo/data/validation-messages.jsonl", help="训练样本格式输出")
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 题")
    parser.add_argument("--concurrency", type=int, default=2, help="同时跑几道题（每题独立 session）")
    parser.add_argument("--llm", choices=["app", "env"], default="app", help="app=conf/app_config.yaml 的模型；env=.env 的 MODEL_* 端点（非侵入替换 7 个节点）")
    args = parser.parse_args()

    items = load_questions(args.questions)
    if args.limit:
        items = items[: args.limit]

    from app.clients.embedding_client_manager import embedding_client_manager
    from app.clients.es_client_manager import es_client_manager
    from app.clients.mysql_client_manager import dw_mysql_client_manager, meta_mysql_client_manager
    from app.clients.qdrant_client_manager import qdrant_client_manager
    from app.conf.app_config import app_config

    model_name = app_config.llm.model_name
    if args.llm == "env":
        replaced = inject_env_llm()
        model_name = os.getenv("MODEL_NAME") or model_name
        logger.info("已用 .env 端点替换 {} 个 LLM 节点", len(replaced))
    logger.info("开始收集 messages: {} 题, 并发 {}, 模型 {}", len(items), args.concurrency, model_name)

    embedding_client_manager.init_client()
    dw_mysql_client_manager.init_client()
    meta_mysql_client_manager.init_client()
    es_client_manager.init_client()
    qdrant_client_manager.init_client()
    assert dw_mysql_client_manager.session_factory and meta_mysql_client_manager.session_factory

    sem = asyncio.Semaphore(args.concurrency)

    async def guarded(item: dict) -> dict:
        async with sem:
            return await run_one(
                item,
                dw_mysql_client_manager.session_factory,
                meta_mysql_client_manager.session_factory,
                es_client_manager.client,
                qdrant_client_manager.client,
                embedding_client_manager,
            )

    try:
        records = await asyncio.gather(*(guarded(it) for it in items))
    finally:
        await dw_mysql_client_manager.close()
        await meta_mysql_client_manager.close()
        await es_client_manager.close()
        await qdrant_client_manager.close()

    for r in records:
        r["model"] = model_name
    write_jsonl(args.out, records)

    ok = sum(1 for r in records if r["status"] == "ok")
    msg_only = sum(1 for r in records if r["status"] == "messages_only")
    logger.info(
        "收集完成: ok={} messages_only={} error={} 模型={} 输出={}",
        ok, msg_only, len(records) - ok - msg_only, model_name, args.out,
    )


if __name__ == "__main__":
    asyncio.run(main())
