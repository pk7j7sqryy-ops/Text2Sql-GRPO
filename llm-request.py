"""对每个收集到的 user prompt 独立采样 N 条 SQL，并逐条计算奖励。

项目根目录运行：
    uv run python grpo/llm-request.py
    uv run python grpo/llm-request.py --limit 2 --group-size 4

配置从 grpo/.env 读取；输入 test-messages.jsonl 每行取 messages[0].content。
LLM 输出之间不共享历史；每条 SQL 在独立 MySQL session 中执行 EXPLAIN + 只读查询。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker

ROOT = Path(__file__).resolve().parents[1]
GRPO_DIR = ROOT / "grpo"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env", override=False)
load_dotenv(GRPO_DIR / ".env", override=False)


def env(name: str, default: str) -> str:
    """读环境变量，缺失时回退默认值（字符串）。"""
    return os.getenv(name, default)


def env_int(name: str, default: int) -> int:
    """读环境变量并转 int；缺失或非法时回退默认值。"""
    try:
        return int(env(name, str(default)))
    except ValueError:
        return default


def env_float(name: str, default: float) -> float:
    """读环境变量并转 float；缺失或非法时回退默认值。"""
    try:
        return float(env(name, str(default)))
    except ValueError:
        return default


def model_path() -> str:
    """优先使用训练权重路径；未配置时回退到基座模型名。"""
    return env("MODEL_PATH", "").strip() or env("MODEL_NAME", "").strip()


def load_inputs(path: Path, limit: int | None) -> list[dict[str, Any]]:
    """逐行读取输入 JSONL，返回前 ``limit`` 条；``limit=None`` 表示全部。"""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows[:limit] if limit else rows


def build_llm() -> ChatOpenAI:
    """按 grpo/.env 的 MODEL_* / GRPO_* 配置构造 ChatOpenAI 采样客户端。

    MODEL_PATH 可指向训练后的 PyTRIO sampler 权重；为空时回退到 MODEL_NAME。
    缺模型路径、MODEL_API_KEY 或 MODEL_BASE_URL 时直接退出（SystemExit）。
    """
    model = model_path()
    print('使用的模型权重为=',model)
    api_key = env("MODEL_API_KEY", "")
    base_url = env("MODEL_BASE_URL", "")
    if not all((model, api_key, base_url)):
        raise SystemExit("grpo/.env 缺少 MODEL_PATH（或 MODEL_NAME）/ MODEL_API_KEY / MODEL_BASE_URL")
    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=env_float("GRPO_TEMPERATURE", 0.8),
        top_p=env_float("GRPO_TOP_P", 0.95),
        max_tokens=env_int("GRPO_MAX_TOKENS", 512),
        max_retries=env_int("GRPO_LLM_MAX_RETRIES", 3),
        # seed=env_int("SAMPLING_SEED", 42),
        timeout=env_float("GRPO_LLM_TIMEOUT_S", 60),
        extra_body={"enable_thinking": False},
    )


def build_session_factory():
    """构造 MySQL 异步引擎与 session 工厂（用于 SQL 执行/EXPLAIN）。"""
    from app.conf.app_config import app_config

    db = app_config.db_dw
    database_url = env("GRPO_DB_URL", "").strip() or (
        f"mysql+asyncmy://{db.user}:{db.password}@{db.host}:{db.port}/{db.database}?charset=utf8mb4"
    )
    engine = create_async_engine(
        database_url,
        pool_size=env_int("GRPO_DB_POOL_SIZE", 5),
        max_overflow=env_int("GRPO_DB_MAX_OVERFLOW", 2),
        pool_pre_ping=True,
    )
    return engine, async_sessionmaker(engine, expire_on_commit=False, autoflush=False)


async def sample_one(llm: ChatOpenAI, prompt: str, semaphore: asyncio.Semaphore) -> str:
    """单次采样：在信号量内请求模型，返回文本内容（多模态块只保留 text）。"""
    async with semaphore:
        response = await llm.ainvoke([{"role": "user", "content": prompt}])
    content = response.content
    if isinstance(content, str):
        return content
    # Some OpenAI-compatible endpoints return multimodal content blocks; retain text blocks only.
    if isinstance(content, list):
        return "\n".join(str(block.get("text", "")) for block in content if isinstance(block, dict))
    return str(content)


async def evaluate_sample(
    llm: ChatOpenAI,
    prompt: str,
    sample_index: int,
    session_factory,
    semaphore: asyncio.Semaphore,
    reward_config,
    expected_rows: Any = None,
) -> dict[str, Any]:
    from grpo.reward import evaluate_sql

    started = time.perf_counter()
    record: dict[str, Any] = {
        "sample_index": sample_index,
        "assistant": None,
        "reward": None,
        "reward_detail": None,
        "error": None,
    }
    try:
        output = await sample_one(llm, prompt, semaphore)
        record["assistant"] = output
        async with session_factory() as session:
            detail = await evaluate_sql(
                output,
                session,
                reward_config,
                expected_rows=expected_rows,
                include_result_preview=True,
            )
        record["reward"] = detail.total
        record["reward_detail"] = detail.to_dict()
    except Exception as exc:  # isolate rollout failure; preserve other N-1 samples
        record["error"] = f"{type(exc).__name__}: {exc}"[:500]
    record["elapsed_s"] = round(time.perf_counter() - started, 2)
    return record


async def process_prompt(
    item_index: int,
    row: dict[str, Any],
    group_size: int,
    llm: ChatOpenAI,
    session_factory,
    semaphore: asyncio.Semaphore,
    reward_config,
) -> dict[str, Any]:
    messages = row.get("messages") or []
    user = next((msg for msg in messages if msg.get("role") == "user"), None)
    if not user or not isinstance(user.get("content"), str) or not user["content"].strip():
        return {
            "prompt_index": item_index,
            "prompt": None,
            "samples": [],
            "error": "缺少 messages 中的非空 user.content",
        }
    prompt = user["content"]
    expected_rows = row.get("expected_rows")
    tasks = [
        evaluate_sample(llm, prompt, i, session_factory, semaphore, reward_config, expected_rows)
        for i in range(group_size)
    ]
    samples = await asyncio.gather(*tasks)
    scores = [sample["reward"] for sample in samples if sample["reward"] is not None]
    return {
        "prompt_index": item_index,
        "prompt": prompt,
        "group_size": group_size,
        "expected_rows": expected_rows,
        "samples": samples,
        "score_spread": {
            "count": len(scores),
            "min": min(scores) if scores else None,
            "max": max(scores) if scores else None,
            "range": round(max(scores) - min(scores), 4) if scores else None,
            "unique_scores": sorted(set(scores)),
            "has_spread": len(set(scores)) > 1,
        },
        "error": None,
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """把字典列表逐行写入 JSONL（UTF-8，ensure_ascii=False）；自动创建父目录。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


async def main() -> None:
    from grpo.reward import RewardConfig

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(env("GRPO_INPUT", str(GRPO_DIR / "data/test-messages.jsonl"))),
        help="输入 JSONL 文件路径，读取待采样的 messages；默认 grpo/data/test-messages.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="输出结果文件路径；默认 grpo/outputs/rollouts_<时间戳>.jsonl（自动带时间前缀）",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=env_int("GRPO_LIMIT", 0) or None,
        help="最多处理输入文件前 N 条；默认处理全部",
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=env_int("GRPO_GROUP_SIZE", 4),
        help="每条 prompt 请求模型采样的次数；默认 4 次",
    )
    parser.add_argument(
        "--sample-concurrency",
        type=int,
        default=env_int("GRPO_SAMPLE_CONCURRENCY", 2),
        help="同时进行的模型采样请求上限；默认 2",
    )
    parser.add_argument(
        "--prompt-concurrency",
        type=int,
        default=env_int("GRPO_PROMPT_CONCURRENCY", 1),
        help="同时处理的 prompt 条数上限；每条会生成 group-size 个采样任务，默认 1",
    )
    args = parser.parse_args()
    if args.group_size < 1 or args.sample_concurrency < 1 or args.prompt_concurrency < 1:
        raise SystemExit("group-size/concurrency 参数必须 >= 1")

    # 输出路径：未显式指定时，默认 rollouts_<时间戳>.jsonl，避免多次运行互相覆盖。
    if args.output is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_output = env("GRPO_OUTPUT", str(GRPO_DIR / "outputs/rollouts.jsonl"))
        out_path = Path(default_output)
        out_path = out_path.with_name(f"{out_path.stem}_{ts}{out_path.suffix}")
        args.output = out_path

    rows = load_inputs(args.input, args.limit)
    llm = build_llm()
    engine, session_factory = build_session_factory()
    reward_config = RewardConfig(
        format_score=env_float("GRPO_REWARD_FORMAT", 0.1),
        explain_score=env_float("GRPO_REWARD_EXPLAIN", 0.2),
        execution_score=env_float("GRPO_REWARD_EXECUTION", 0.2),
        nonempty_score=env_float("GRPO_REWARD_NONEMPTY", 0.1),
        correctness_score=env_float("GRPO_REWARD_CORRECTNESS", 1.0),
        timeout_s=env_float("GRPO_SQL_TIMEOUT_S", 10),
        max_result_rows=env_int("GRPO_MAX_RESULT_ROWS", 1000),
    )
    semaphore = asyncio.Semaphore(args.sample_concurrency)
    prompt_semaphore = asyncio.Semaphore(args.prompt_concurrency)

    async def guarded(index: int, row: dict[str, Any]) -> dict[str, Any]:
        async with prompt_semaphore:
            result = await process_prompt(
                index,
                row,
                args.group_size,
                llm,
                session_factory,
                semaphore,
                reward_config,
            )
        # 实时进度：每完成一条 prompt 就打印，避免整个采样过程静默无输出。
        spread = result.get("score_spread", {})
        err = result.get("error")
        if err:
            print(f"  [{index + 1}/{len(rows)}] prompt[{index}] 失败: {err}", flush=True)
        else:
            print(
                f"  [{index + 1}/{len(rows)}] prompt[{index}] 完成 "
                f"scores={spread.get('unique_scores')} range={spread.get('range')}",
                flush=True,
            )
        return result

    started = time.perf_counter()
    try:
        results = await asyncio.gather(*(guarded(i, row) for i, row in enumerate(rows)))
    finally:
        await engine.dispose()

    output = {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "model": model_path() or "unknown",
        "input": str(args.input),
        "group_size": args.group_size,
        "reward_config": {
            "format": reward_config.format_score,
            "explain": reward_config.explain_score,
            "execution": reward_config.execution_score,
            "nonempty": reward_config.nonempty_score,
            "correctness": reward_config.correctness_score,
            "timeout_s": reward_config.timeout_s,
            "max_result_rows": reward_config.max_result_rows,
        },
        "elapsed_s": round(time.perf_counter() - started, 2),
        "prompts": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    spread_count = sum(1 for result in results if result.get("score_spread", {}).get("has_spread"))
    valid = sum(1 for result in results if result.get("score_spread", {}).get("count", 0))
    print(f"完成: prompts={len(results)} group_size={args.group_size} 有分差={spread_count}/{valid} 输出={args.output}")


if __name__ == "__main__":
    asyncio.run(main())
