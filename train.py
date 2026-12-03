"""PyTRIO 同步版 on-policy GRPO 训练入口（Text-to-SQL）。

职责：消费 ``grpo/data/test-messages.jsonl``（每条的 ``messages[0].content`` 作为 prompt、
``expected_rows`` 作为 gold），用 PyTRIO 的当前策略**现场采样** N 条 SQL 并拿到旧策略
logprob，再调 ``grpo.reward`` 现场执行 SQL 打分，按"同 prompt 组内相对奖励"计算
advantage，最后用 ``importance_sampling`` loss 更新策略模型（LoRA）。

与 ``llm-request.py`` 的关系：两者共用同一套 prompt 模板、reward 函数与 DB 访问方式，
但 llm-request 是**离线**用 OpenAI 兼容接口采样（拿不到 logprob，产出 rollouts.jsonl），
本脚本是**在线** on-policy 采样（能拿 logprob），是真正用于 GRPO 更新的入口。

输入：
    ``--input``（默认读 ``GRPO_TRAIN_INPUT``）指定 test-messages.jsonl；
    训练超参从 ``grpo/.env`` 的 ``GRPO_TRAIN_*`` / ``GRPO_REWARD_*`` 读取。
输出：
    PyTRIO 侧保存的 LoRA 权重（``save_weights_for_sampler``）；
    SwanLab 训练记录（reward / 退化组比例 / trainer 指标）；
    本地训练日志与 checkpoint 报告。

运行（项目根目录，需先 ``trio login`` 并启动 MySQL 中间件）：
    uv run python grpo/train.py
    uv run python grpo/train.py --epochs 1 --batch-size 2 --group-size 2

PyTRIO 服务 + 可访问的 MySQL + 有效的 test-messages.jsonl；SwanLab 取决于是否启用云端记录。
注意，reward.py 的 SQL 文本检查不等于完整沙箱，建议训练使用隔离的测试数据库和只读账号。
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytrio as trio
from dotenv import load_dotenv
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker

ROOT = Path(__file__).resolve().parents[1]
GRPO_DIR = ROOT / "grpo"
load_dotenv(ROOT / ".env", override=False)
load_dotenv(GRPO_DIR / ".env", override=False)


# --------------------------------------------------------------------------- #
# 配置读取（环境变量 -> 训练配置）
# --------------------------------------------------------------------------- #
def _env(name: str, default: str = "") -> str:
    """读环境变量，缺失回退默认值（字符串）。"""
    return os.getenv(name, default)


def _env_int(name: str, default: int) -> int:
    """读环境变量并转 int；缺失/非法回退默认值。"""
    try:
        return int(_env(name, str(default)))
    except ValueError:
        return default


def _env_optional_int(name: str, default: int | None) -> int | None:
    """空环境变量返回 None；未设置或非法时回退默认值。"""
    raw = os.getenv(name)
    if raw is None:
        return default
    if not raw.strip():
        return None
    try:
        return int(raw)
    except ValueError:
        return default


def _env_optional_path(name: str) -> Path | None:
    """空环境变量返回 None；未设置返回 None；有值则转 Path。"""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return None
    return Path(raw)


def _env_float(name: str, default: float) -> float:
    """读环境变量并转 float；缺失/非法回退默认值。"""
    try:
        return float(_env(name, str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    """读环境变量并转 bool；接受 true/false/1/0/yes/no。"""
    raw = _env(name, "").strip().lower()
    if raw == "":
        return default
    return raw in {"1", "true", "yes", "on"}


@dataclass
class TrainConfig:
    """GRPO 训练配置，全部来自 .env / 命令行，集中一处避免散落魔法值。"""

    input: Path
    validation_input: Path | None
    base_model: str
    lora_rank: int
    epochs: int
    max_train_rows: int | None
    batch_size: int
    group_size: int
    max_tokens: int
    temperature: float
    top_p: float
    learning_rate: float
    beta1: float
    beta2: float
    seed: int
    patience: int
    val_interval: int
    do_validation: bool
    checkpoint_interval: int | None
    swanlab: bool
    swanlab_project: str
    swanlab_experiment: str
    swanlab_mode: str
    weights_name: str


def load_train_config(args: Any) -> TrainConfig:
    """把命令行参数（已含 .env 默认值）整理成 TrainConfig；补齐 weights_name 兜底。"""
    weights_name = args.weights_name or _env("GRPO_TRAIN_WEIGHTS_NAME", "")
    if not weights_name:
        weights_name = args.swanlab_experiment or _env("GRPO_TRAIN_SWANLAB_EXPERIMENT", "grpo-text2sql")
    return TrainConfig(
        input=args.input,
        validation_input=args.validation_input,
        base_model=args.base_model,
        lora_rank=args.lora_rank,
        epochs=args.epochs,
        max_train_rows=args.max_train_rows,
        batch_size=args.batch_size,
        group_size=args.group_size,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        learning_rate=args.learning_rate,
        beta1=args.beta1,
        beta2=args.beta2,
        seed=args.seed,
        patience=args.patience,
        val_interval=args.val_interval,
        do_validation=args.do_validation,
        checkpoint_interval=args.checkpoint_interval,
        swanlab=args.swanlab,
        swanlab_project=args.swanlab_project,
        swanlab_experiment=args.swanlab_experiment,
        swanlab_mode=args.swanlab_mode,
        weights_name=weights_name,
    )


# --------------------------------------------------------------------------- #
# 数据结构
# --------------------------------------------------------------------------- #
@dataclass
class RolloutSample:
    """一条 on-policy 采样结果，含构造 importance_sampling 所需的旧策略 logprobs。"""

    tokens: list[int]          # completion 的 token id（不含 prompt）
    logprobs: list[float]      # 采样时旧策略对每个 completion token 的 logprob
    text: str                  # 解码后的回答文本（应为一条 SQL）
    reward: float = 0.0        # reward.py 打出的总分
    advantage: float = 0.0     # 组内相对优势（reward - 组均值）
    reward_detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class PromptRow:
    """一条训练样本：prompt 文本 + gold（expected_rows）。"""

    index: int
    prompt: str
    expected_rows: Any


# --------------------------------------------------------------------------- #
# step1：读取训练配置
# --------------------------------------------------------------------------- #
def step1_load_config() -> tuple[TrainConfig, Any]:
    """解析命令行参数并合并 .env 默认值，返回 (TrainConfig, argparse.Namespace)。"""
    import argparse

    parser = argparse.ArgumentParser(description="PyTRIO 同步版 on-policy GRPO / Text-to-SQL")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(_env("GRPO_TRAIN_INPUT", str(GRPO_DIR / "data/test-messages.jsonl"))),
        help="训练数据 JSONL 路径；每条需包含 user prompt 和 expected_rows 标准答案",
    )
    parser.add_argument(
        "--validation-input",
        type=Path,
        default=_env_optional_path("GRPO_TRAIN_VALIDATION_INPUT"),
        help="验证集 JSONL 路径；用于每个 step 末评估 gold 正确率并做早停。留空则不启用验证监控",
    )
    parser.add_argument(
        "--base-model",
        default=_env("GRPO_TRAIN_BASE_MODEL", "Qwen/Qwen3.5-4B"),
        help="要训练的基础模型名称或 PyTRIO 支持的模型标识",
    )
    parser.add_argument(
        "--lora-rank",
        type=int,
        default=_env_int("GRPO_TRAIN_LORA_RANK", 32),
        help="LoRA 秩，控制可训练适配器的容量；越大参数量和显存占用通常越高",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=_env_int("GRPO_TRAIN_EPOCHS", 1),
        help="训练轮数：每轮 shuffle 全量数据并完整跑一遍。总步数 = epochs * (len(rows)//batch_size)",
    )
    parser.add_argument(
        "--max-train-rows",
        type=int,
        default=_env_optional_int("GRPO_TRAIN_MAX_ROWS", None),
        help="训练数据条数上限：默认加载全量，指定 N 时只取前 N 条（切片）用于快速试跑",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=_env_int("GRPO_TRAIN_BATCH_SIZE", 4),
        help="每个训练步使用的 prompt 数量；不同于每个 prompt 的采样条数 group-size",
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=_env_int("GRPO_TRAIN_GROUP_SIZE", 8),
        help="每个 prompt 现场采样的 SQL 数量；同组奖励用于计算组内 advantage，必须 >= 2",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=_env_int("GRPO_TRAIN_MAX_TOKENS", 512),
        help="模型每次回答最多生成的 token 数，SQL 过长时会在此上限截断",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=_env_float("GRPO_TRAIN_TEMPERATURE", 0.8),
        help="采样温度；越高回答随机性通常越强，越低回答通常越稳定",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=_env_float("GRPO_TRAIN_TOP_P", 0.95),
        help="核采样阈值；从累计概率达到该值的候选 token 中采样，范围通常为 (0, 1]",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=_env_float("GRPO_TRAIN_LEARNING_RATE", 4e-5),
        help="LoRA 参数的学习率，控制每次训练更新的幅度",
    )
    parser.add_argument(
        "--beta1",
        type=float,
        default=_env_float("GRPO_TRAIN_BETA1", 0.9),
        help="Adam 优化器一阶动量衰减系数",
    )
    parser.add_argument(
        "--beta2",
        type=float,
        default=_env_float("GRPO_TRAIN_BETA2", 0.95),
        help="Adam 优化器二阶动量衰减系数",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=_env_int("GRPO_TRAIN_SEED", 42),
        help="随机种子，用于尽量复现数据抽样和训练过程",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=_env_int("GRPO_TRAIN_PATIENCE", 5),
        help="验证集早停的耐心步数：连续 N 步验证正确率未刷新历史最佳则停止（软停，仍保存 best 权重）",
    )
    parser.add_argument(
        "--val-interval",
        type=int,
        default=_env_int("GRPO_TRAIN_VAL_INTERVAL", 10),
        help="验证集评估间隔（步）：每 N 步评估一次，其余步复用上一步的验证结果。默认 10（约每 10% 步验证一次）",
    )
    parser.add_argument(
        "--do-validation",
        type=bool,
        default=_env_bool("GRPO_TRAIN_DO_VALIDATION", True),
        help="是否启用验证集监控与早停。关闭后即使配置了验证集路径也不做验证",
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=_env_optional_int("GRPO_TRAIN_CHECKPOINT_INTERVAL", 0),
        help="每隔多少步保存一次 checkpoint 权重（-ckpt-<step> 后缀）。留空或 0 则按总步数的 20% 自动计算",
    )
    parser.add_argument(
        "--swanlab",
        type=bool,
        default=_env_bool("GRPO_TRAIN_SWANLAB", True),
        help="是否将训练指标记录到 SwanLab",
    )
    parser.add_argument(
        "--swanlab-project",
        default=_env("GRPO_TRAIN_SWANLAB_PROJECT", "shopkeeper-2sql-grpo"),
        help="SwanLab 项目名称，用于归类训练实验",
    )
    parser.add_argument(
        "--swanlab-experiment",
        default=_env("GRPO_TRAIN_SWANLAB_EXPERIMENT", "grpo-qwen35-4b-text2sql"),
        help="SwanLab 本次实验名称",
    )
    parser.add_argument(
        "--swanlab-mode",
        default=_env("GRPO_TRAIN_SWANLAB_MODE", "online"),
        help="SwanLab 记录模式：online 在线同步，local/offline 本地记录，disabled 关闭记录",
    )
    parser.add_argument(
        "--weights-name",
        default=_env("GRPO_TRAIN_WEIGHTS_NAME", ""),
        help="保存的 LoRA 权重名称；留空时使用 SwanLab 实验名作为名称",
    )
    args = parser.parse_args()

    if args.group_size < 2:
        raise SystemExit("group-size 必须 >= 2：GRPO 需要同 prompt 下多条 completion 才能算组内 advantage")
    return load_train_config(args), args


# --------------------------------------------------------------------------- #
# step2：读取训练数据
# --------------------------------------------------------------------------- #
def step2_load_data(path: Path) -> list[PromptRow]:
    """从 test-messages.jsonl 逐条读取 prompt 与 expected_rows。

    每条记录的 ``messages[0].content`` 即 llm-request 采样时用的完整 prompt
    （角色 + 上下文 + 用户查询），``expected_rows`` 为 gold（无 gold 的题跳过，
    因为正确性判定是 GRPO 奖励的关键分量）。
    """
    rows: list[PromptRow] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        messages = record.get("messages") or []
        user = next((m for m in messages if m.get("role") == "user"), None)
        if not user or not isinstance(user.get("content"), str) or not user["content"].strip():
            continue
        expected = record.get("expected_rows")
        if expected is None:
            continue
        rows.append(PromptRow(index=len(rows), prompt=user["content"], expected_rows=expected))
    return rows


# --------------------------------------------------------------------------- #
# step3：初始化 PyTRIO 客户端、采样参数、DB、SwanLab
# --------------------------------------------------------------------------- #
def step3_init_clients(config: TrainConfig) -> dict[str, Any]:
    """创建 PyTRIO 客户端、采样与优化器参数、DB URL 和 SwanLab。

    DB engine 在每个训练 step 的评分事件循环中临时创建并释放，不跨 loop 复用。
    """
    import swanlab

    service_client = trio.ServiceClient()
    training_client = service_client.create_lora_training_client(
        base_model=config.base_model,
        rank=config.lora_rank,
    )
    tokenizer = training_client.get_tokenizer()

    sampling_params = trio.SamplingParams(
        max_tokens=config.max_tokens,
        temperature=config.temperature,
        top_p=config.top_p,
        stop=_get_stop_sequences(tokenizer),
    )
    # 验证集采样：低温确定性，temperature=0 贪心、top_p=1，当"考试"用（区别于训练的随机采样）。
    validation_sampling_params = trio.SamplingParams(
        max_tokens=config.max_tokens,
        temperature=0.0,
        top_p=1.0,
        stop=_get_stop_sequences(tokenizer),
    )
    adam_params = trio.AdamParams(
        learning_rate=config.learning_rate,
        beta1=config.beta1,
        beta2=config.beta2,
    )

    # DB：与 llm-request 相同，优先 GRPO_DB_URL，否则用 app_config 的 DW 连接。
    from app.conf.app_config import app_config

    db = app_config.db_dw
    db_url = _env("GRPO_DB_URL", "").strip() or (
        f"mysql+asyncmy://{db.user}:{db.password}@{db.host}:{db.port}/{db.database}?charset=utf8mb4"
    )
    # reward 配置：复用 reward.py 的 RewardConfig，权重从 .env 读取。
    from grpo.reward import RewardConfig

    reward_config = RewardConfig(
        format_score=_env_float("GRPO_REWARD_FORMAT", 0.1),
        explain_score=_env_float("GRPO_REWARD_EXPLAIN", 0.2),
        execution_score=_env_float("GRPO_REWARD_EXECUTION", 0.2),
        nonempty_score=_env_float("GRPO_REWARD_NONEMPTY", 0.1),
        correctness_score=_env_float("GRPO_REWARD_CORRECTNESS", 1.0),
        timeout_s=_env_float("GRPO_SQL_TIMEOUT_S", 10),
        max_result_rows=_env_int("GRPO_MAX_RESULT_ROWS", 1000),
    )

    swanlab_run = None
    if config.swanlab:
        swanlab_run = swanlab.init(
            project=config.swanlab_project,
            experiment_name=config.swanlab_experiment,
            mode=config.swanlab_mode,
            config={
                "base_model": config.base_model,
                "lora_rank": config.lora_rank,
                "epochs": config.epochs,
                "batch_size": config.batch_size,
                "group_size": config.group_size,
                "max_tokens": config.max_tokens,
                "temperature": config.temperature,
                "top_p": config.top_p,
                "learning_rate": config.learning_rate,
                "beta1": config.beta1,
                "beta2": config.beta2,
                "seed": config.seed,
                "weights_name": config.weights_name,
                "reward": {
                    "format": reward_config.format_score,
                    "explain": reward_config.explain_score,
                    "execution": reward_config.execution_score,
                    "nonempty": reward_config.nonempty_score,
                    "correctness": reward_config.correctness_score,
                },
            },
        )

    return {
        "service_client": service_client,
        "training_client": training_client,
        "tokenizer": tokenizer,
        "sampling_params": sampling_params,
        "validation_sampling_params": validation_sampling_params,
        "adam_params": adam_params,
        "db_url": db_url,
        "reward_config": reward_config,
        "swanlab_run": swanlab_run,
    }


def _get_stop_sequences(tokenizer: Any) -> list[str]:
    """采样停止符：贴近 chat template，去重并剔除 None。"""
    candidates = [tokenizer.eos_token, "<|im_end|>"]
    return list(dict.fromkeys([t for t in candidates if t]))


# --------------------------------------------------------------------------- #
# step4：现场采样一个 prompt 的 group_size 条 SQL（拿到 logprob）
# --------------------------------------------------------------------------- #
def step4_rollout_group(
    sampling_client: Any,
    tokenizer: Any,
    row: PromptRow,
    sampling_params: trio.SamplingParams,
    group_size: int,
) -> list[RolloutSample]:
    """on-policy 采样：对同一 prompt 一次采 group_size 条，记录 token/logprob/文本。

    reward 与 advantage 留到 step5/step6 填充；这里只保证采样成功并拿到旧策略 logprob。
    """
    prompt_tokens = tokenizer.encode(row.prompt, add_special_tokens=False)
    result = sampling_client.sample(
        prompt=trio.ModelInput.from_ints(prompt_tokens),
        num_samples=group_size,
        sampling_params=sampling_params,
        return_text=True,
    ).result()

    samples: list[RolloutSample] = []
    for sequence in result.sequences:
        text = sequence.text
        if text is None:
            text = tokenizer.decode(sequence.tokens, skip_special_tokens=True)
        tokens = list(sequence.tokens)
        logprobs = [float(v) for v in sequence.logprobs]
        if len(tokens) != len(logprobs):
            raise ValueError(f"token/logprob 长度不一致: {len(tokens)} != {len(logprobs)}")
        samples.append(RolloutSample(tokens=tokens, logprobs=logprobs, text=text))
    return samples


# --------------------------------------------------------------------------- #
# step5：现场执行 SQL 打分（每个训练 step 一个临时 engine）
# --------------------------------------------------------------------------- #
async def _score_batch_async(
    samples: list[RolloutSample],
    session_factory,
    reward_config,
    expected_rows: Any,
) -> None:
    """在当前事件循环里给一个 prompt 的采样组打分。"""
    from grpo.reward import evaluate_sql

    async def one(sample: RolloutSample) -> None:
        async with session_factory() as session:
            detail = await evaluate_sql(
                sample.text,
                session,
                reward_config,
                expected_rows=expected_rows,
                include_result_preview=False,
            )
        sample.reward = detail.total
        sample.reward_detail = detail.to_dict()

    await asyncio.gather(*(one(s) for s in samples))


async def _score_step_async(
    groups: list[tuple[list[RolloutSample], Any]],
    db_url: str,
    reward_config,
) -> None:
    """每个训练 step 创建一个 engine，为该步所有 prompt 组评分后立即释放。

    创建、使用与 dispose 都在同一个事件循环内；组间顺序评分以保持原有 DB 并发度。
    """
    engine = create_async_engine(
        db_url,
        pool_size=_env_int("GRPO_DB_POOL_SIZE", 5),
        max_overflow=_env_int("GRPO_DB_MAX_OVERFLOW", 2),
        pool_pre_ping=True,
    )
    session_factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    try:
        for samples, expected_rows in groups:
            await _score_batch_async(samples, session_factory, reward_config, expected_rows)
    finally:
        await engine.dispose()


def step5_score_step(
    groups: list[tuple[list[RolloutSample], Any]],
    db_url: str,
    reward_config,
) -> None:
    """同步入口：一个训练 step 共用一个临时 engine，评分并释放后再关闭事件循环。"""
    asyncio.run(_score_step_async(groups, db_url, reward_config))


# --------------------------------------------------------------------------- #
# step6：组内相对优势
# --------------------------------------------------------------------------- #
def step6_compute_advantages(samples: list[RolloutSample]) -> float:
    """计算组内 advantage = reward - mean(group_rewards)，返回组均值 reward。

    若整组 reward 完全一致，advantage 全为 0（无训练信号），由调用方跳过该组。
    """
    mean_reward = sum(s.reward for s in samples) / len(samples)
    for s in samples:
        s.advantage = s.reward - mean_reward
    return mean_reward


# --------------------------------------------------------------------------- #
# step7：构造 importance_sampling Datum
# --------------------------------------------------------------------------- #
def step7_build_datum(prompt_tokens: list[int], sample: RolloutSample) -> trio.Datum:
    """把一条 completion 转成 importance_sampling 所需的 Datum。

    prompt 区间用 0 / 0.0 占位不训练；completion 区间填旧策略 logprob 与组内 advantage。
    """
    if not sample.tokens:
        raise ValueError("空 completion 不能参与训练")
    observation_len = len(prompt_tokens) - 1
    input_tokens = prompt_tokens + sample.tokens[:-1]
    target_tokens = [0] * observation_len + sample.tokens
    padded_logprobs = [0.0] * observation_len + sample.logprobs
    padded_advantages = [0.0] * observation_len + [sample.advantage] * len(sample.tokens)

    if not (len(input_tokens) == len(target_tokens) == len(padded_logprobs) == len(padded_advantages)):
        raise ValueError("GRPO datum 各字段长度必须一致")

    return trio.Datum(
        model_input=trio.ModelInput.from_ints(input_tokens),
        loss_fn_inputs={
            "target_tokens": np.asarray(target_tokens, dtype=np.int64),
            "logprobs": np.asarray(padded_logprobs, dtype=np.float32),
            "advantages": np.asarray(padded_advantages, dtype=np.float32),
        },
    )


# --------------------------------------------------------------------------- #
# step8：前向/反向 + 优化器更新
# --------------------------------------------------------------------------- #
def step8_update(training_client: Any, datums: list[trio.Datum], adam_params: trio.AdamParams) -> dict:
    """提交 importance_sampling 前向/反向与优化器更新，返回 trainer metrics（dict）。"""
    # # Compute probability ratio
    # prob_ratio = torch.exp(target_logprobs - sampling_logprobs)
    # # Apply clipping
    # clipped_ratio = torch.clamp(prob_ratio, clip_low_threshold, clip_high_threshold)
    # # Compute both objectives
    # unclipped_objective = prob_ratio * advantages
    # clipped_objective = clipped_ratio * advantages
    # # Take minimum (most conservative)
    # ppo_objective = torch.min(unclipped_objective, clipped_objective)
    # # PPO loss is negative of objective
    # loss = -ppo_objective.sum()
    #以上是手搓实现方式
    #grpo目标函数，实际和ppo一样，只是奖励里面PPO 去掉 critic，换成组内相对基线
    fwd_bwd_future = training_client.forward_backward(
        datums,
        loss_fn="importance_sampling",
    )
    # fwd_bwd_future = training_client.forward_backward(
    #     datums,
    #     loss_fn="ppo",
    #     loss_fn_config={"clip_low_threshold": 0.8, "clip_high_threshold": 1.2}
    # )
    optim_future = training_client.optim_step(adam_params)
    fwd_bwd_result = fwd_bwd_future.result()
    optim_future.result()
    return dict(fwd_bwd_result.metrics)


# --------------------------------------------------------------------------- #
# step9：记录（SwanLab + 控制台）
# --------------------------------------------------------------------------- #
def step9_log(
    swanlab_run: Any,
    step: int,
    metrics: dict[str, Any],
    loss_metrics: dict,
    best_val_accuracy: float = -1.0,
    total_steps: int | None = None,
    epoch: int | None = None,
) -> None:
    """把本步指标写入 SwanLab 并打印一行摘要。验证集指标以 val/ 前缀记录。"""
    import swanlab

    log_payload = {
        "reward": metrics["mean_reward"],
        "frac_degenerate": metrics["frac_degenerate"],
        "datums": metrics["datums"],
        **{f"trainer/{k}": v for k, v in loss_metrics.items()},
    }
    # 验证集指标（仅在启用验证时存在）：正确率、平均 reward、历史最佳正确率。
    if "val_accuracy" in metrics:
        log_payload["val/accuracy"] = metrics["val_accuracy"]
        log_payload["val/reward"] = metrics["val_reward"]
        log_payload["val/n"] = metrics["val_n"]
        log_payload["val/best_accuracy"] = best_val_accuracy
    if swanlab_run is not None:
        swanlab.log(log_payload, step=step)
    trainer_summary = " | ".join(
        f"trainer/{key}: {value:.6g}" if isinstance(value, (int, float)) else f"trainer/{key}: {value}"
        for key, value in loss_metrics.items()
    )
    step_label = f"{step:3d}/{total_steps}" if total_steps else f"{step:3d}"
    if epoch is not None:
        step_label = f"E{epoch} {step_label}"
    summary = (
        f"Step {step_label} | reward: {metrics['mean_reward']:.3f} | "
        f"degenerate: {metrics['frac_degenerate']:.0%} | datums: {metrics['datums']}"
    )
    if "val_accuracy" in metrics:
        summary += (
            f" | val_acc: {metrics['val_accuracy']:.3f} "
            f"(best {best_val_accuracy:.3f}) | val_reward: {metrics['val_reward']:.3f}"
        )
    if trainer_summary:
        summary = f"{summary} | {trainer_summary}"
    print(summary)


# --------------------------------------------------------------------------- #
# step10：保存权重
# --------------------------------------------------------------------------- #
def step10_save(training_client: Any, config: TrainConfig) -> str:
    """保存最终 LoRA 权重（供后续推理/继续训练），返回保存的权重名。"""
    result = training_client.save_weights_for_sampler(name=config.weights_name).result()
    print(f"已保存 LoRA 权重: name={config.weights_name} path={result.path}")
    return config.weights_name


# --------------------------------------------------------------------------- #
# step11：验证集评估（gold 正确率 + 平均 reward）
# --------------------------------------------------------------------------- #
def step11_eval_validation(
    sampling_client: Any,
    tokenizer: Any,
    val_rows: list[PromptRow],
    sampling_params: trio.SamplingParams,
    db_url: str,
    reward_config,
) -> dict[str, Any]:
    """用当前策略在验证集上做确定性评估：每 prompt 采 1 条（低温），打分后统计正确率与均 reward。

    正确率 = result_correct is True 的比例；None（无 gold）与 False 都算"未做对"。
    复用训练的打分链路（step4 采样 + step5 评分），只采 1 条、不算组内 advantage。
    """
    samples: list[RolloutSample] = []
    groups: list[tuple[list[RolloutSample], Any]] = []
    for row in val_rows:
        # group_size=1：确定性考试，单条采样即可
        one = step4_rollout_group(sampling_client, tokenizer, row, sampling_params, group_size=1)
        if not one:
            continue
        samples.append(one[0])
        groups.append((one, row.expected_rows))

    if not samples:
        return {"val_accuracy": 0.0, "val_reward": 0.0, "val_n": 0}

    step5_score_step(groups, db_url, reward_config)

    n_correct = sum(
        1 for s in samples
        if s.reward_detail.get("result_correct") is True
    )
    accuracy = n_correct / len(samples)
    mean_reward = sum(s.reward for s in samples) / len(samples)
    return {"val_accuracy": accuracy, "val_reward": mean_reward, "val_n": len(samples)}


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main() -> None:
    # step1：配置
    config, args = step1_load_config()
    random.seed(config.seed)
    np.random.seed(config.seed)

    # step2：数据
    rows = step2_load_data(config.input)
    if not rows:
        raise SystemExit(f"输入 {config.input} 没有可训练样本（需含 user.content 与 expected_rows）")
    print(f"加载 {len(rows)} 条训练样本（均有 gold）")

    # 训练数据量控制：指定上限时只取前 N 条（切片），默认全量。放在步数推导之前，切片后的 len(rows) 才是真实训练量。
    if config.max_train_rows is not None and config.max_train_rows > 0:
        rows = rows[:config.max_train_rows]
        print(f"按 max_train_rows={config.max_train_rows} 切片，实际训练 {len(rows)} 条")

    # step2.5：验证集（可选）。未配置或不启用 do_validation 则不做验证监控与早停。
    val_rows: list[PromptRow] = []
    if config.do_validation and config.validation_input is not None:
        val_rows = step2_load_data(config.validation_input)
        if val_rows:
            print(
                f"加载 {len(val_rows)} 条验证样本（均有 gold），每 {config.val_interval} 步验证一次，"
                f"早停 patience={config.patience}"
            )
        else:
            print(f"警告：验证集 {config.validation_input} 无可评估样本，本次不启用验证监控")
    elif not config.do_validation:
        print("验证集监控已关闭（do_validation=false），仅训练不做验证与早停")

    # step3：客户端
    ctx = step3_init_clients(config)
    training_client = ctx["training_client"]
    tokenizer = ctx["tokenizer"]
    db_url = ctx["db_url"]
    reward_config = ctx["reward_config"]
    swanlab_run = ctx["swanlab_run"]

    # 总步数由 epoch 推导：每步处理 batch_size 道题，一轮全量数据约 len(rows)//batch_size 步。
    steps_per_epoch = len(rows) // config.batch_size
    steps = config.epochs * steps_per_epoch
    metrics_history: list[dict[str, Any]] = []

    # checkpoint 间隔：显式配置则用之；否则按总步数的 20% 自动计算（每 20% 存一次，共 5 个点）。
    checkpoint_interval = config.checkpoint_interval or 0
    if checkpoint_interval <= 0:
        checkpoint_interval = max(1, steps // 5)
    print(
        f"训练 epochs={config.epochs}，每轮 {steps_per_epoch} 步，共 {steps} 步；"
        f"每 {checkpoint_interval} 步保存一次 checkpoint（约每 20% 一次）"
    )

    # 早停状态：best 验证正确率 + 连续未刷新计数。仅在配置了验证集时生效。
    best_val_accuracy = -1.0
    no_improve_steps = 0
    best_weights_name: str | None = None
    stopped_early = False

    # 全局递增步号：跨 epoch 连续编号，用于 SwanLab 记录、checkpoint 命名与日志展示。
    global_step = 0

    try:
        for epoch in range(config.epochs):
            # 每个 epoch 前 shuffle 全量索引，避免固定顺序带来的采样偏差。
            indices = list(range(len(rows)))
            random.shuffle(indices)

            for i in range(0, len(rows), config.batch_size):
                step = global_step
                global_step += 1
                # 取本步 batch-size 道题（顺序取自 shuffle 后的索引，最后不足一个 batch 的部分保留）。
                batch_rows = [rows[j] for j in indices[i:i + config.batch_size]]

                # 采样必须用当前策略：每步先保存临时权重并建 sampler。
                sampling_client = training_client.save_weights_and_get_sampling_client()

                datums: list[trio.Datum] = []
                prompt_mean_rewards: list[float] = []
                n_degenerate = 0
                rollout_groups: list[tuple[list[int], list[RolloutSample], Any]] = []

                for row in batch_rows:
                    prompt_tokens = tokenizer.encode(row.prompt, add_special_tokens=False)
                    samples = step4_rollout_group(
                        sampling_client, tokenizer, row, ctx["sampling_params"], config.group_size
                    )
                    rollout_groups.append((prompt_tokens, samples, row.expected_rows))

                step5_score_step(
                    [(samples, expected_rows) for _, samples, expected_rows in rollout_groups],
                    db_url,
                    reward_config,
                )

                for prompt_tokens, samples, _ in rollout_groups:
                    mean_reward = step6_compute_advantages(samples)
                    prompt_mean_rewards.append(mean_reward)

                    # 整组 reward 相同 -> advantage 全 0，无相对信号，跳过。
                    if all(s.advantage == 0.0 for s in samples):
                        n_degenerate += 1
                        continue
                    for s in samples:
                        datums.append(step7_build_datum(prompt_tokens, s))

                # step8：更新
                loss_metrics = step8_update(training_client, datums, ctx["adam_params"]) if datums else {}

                mean_reward = sum(prompt_mean_rewards) / len(prompt_mean_rewards)
                frac_degenerate = n_degenerate / len(prompt_mean_rewards)
                metrics = {
                    "mean_reward": mean_reward,
                    "frac_degenerate": frac_degenerate,
                    "datums": len(datums),
                }

                # step11：验证集评估（每 val_interval 步跑一次，其余步复用上一步结果，节省模型 reload 开销）
                if val_rows and (step % config.val_interval == 0 or step == steps - 1):
                    val_metrics = step11_eval_validation(
                        sampling_client,
                        tokenizer,
                        val_rows,
                        ctx["validation_sampling_params"],
                        db_url,
                        reward_config,
                    )
                    metrics["val_accuracy"] = val_metrics["val_accuracy"]
                    metrics["val_reward"] = val_metrics["val_reward"]
                    metrics["val_n"] = val_metrics["val_n"]

                    # 早停判断：刷新 best 则存 -best 权重并重置计数，否则累加。
                    if val_metrics["val_accuracy"] > best_val_accuracy:
                        best_val_accuracy = val_metrics["val_accuracy"]
                        no_improve_steps = 0
                        best_weights_name = f"{config.weights_name}-best"
                        best_result = training_client.save_weights_for_sampler(name=best_weights_name).result()
                        print(
                            f"刷新最佳验证正确率 {best_val_accuracy:.3f}，已保存 best 权重 {best_weights_name} "
                            f"({best_result.path})"
                        )
                    else:
                        no_improve_steps += 1
                        if no_improve_steps >= config.patience:
                            print(
                                f"早停：验证正确率连续 {no_improve_steps} 步未刷新最佳 {best_val_accuracy:.3f}，"
                                f"在第 {step} 步停止训练"
                            )
                            stopped_early = True

                metrics_history.append({**metrics, "loss": loss_metrics})

                # step9：记录
                step9_log(
                    swanlab_run, step, metrics, loss_metrics, best_val_accuracy,
                    total_steps=steps, epoch=epoch,
                )

                # 周期性 checkpoint：每 checkpoint_interval 步保存一次，防止中断/欠费/网络异常丢失全部进度。
                if step > 0 and step % checkpoint_interval == 0:
                    ckpt_name = f"{config.weights_name}-ckpt-{step}"
                    ckpt_result = training_client.save_weights_for_sampler(name=ckpt_name).result()
                    print(f"已保存 checkpoint: name={ckpt_name} path={ckpt_result.path}")

                if stopped_early:
                    break

            # 早停触发时跳出外层 epoch 循环。
            if stopped_early:
                break

        # step10：保存最终权重（best 权重已在刷新时单独保存）
        step10_save(training_client, config)
        if best_weights_name:
            print(f"训练完成，最佳验证正确率 {best_val_accuracy:.3f}，best 权重 {best_weights_name}")
        print(f"训练完成，共 {len(metrics_history)} 步（{'早停' if stopped_early else '未早停'}）。metrics_history 长度 = {len(metrics_history)}")
    except (KeyboardInterrupt, Exception):
        # 异常中断兜底：网络/欠费/服务异常/手动 Ctrl-C 等导致训练中途退出时，
        # 尽量抢救当前进度，避免已完成的进度全部丢失。
        # 只接 KeyboardInterrupt（Ctrl-C）和普通异常；不接 SystemExit 等控制流异常，
        # 以免把正常的退出（如 SystemExit）误判为"训练中断"去抢救保存。
        print("检测到异常中断，正在尝试保存当前权重以抢救进度 ...")
        # 1) 训练状态（模型权重 + 优化器状态）：完整 checkpoint，用于从断点继续训练。
        try:
            state_name = f"{config.weights_name}-interrupted-state-{int(time.time())}"
            state_result = training_client.save_state(name=state_name).result()
            print(f"已保存中断恢复训练状态: name={state_name} path={state_result.path}")
        except BaseException as state_err:
            print(f"警告：中断恢复训练状态保存失败（可能服务已不可达）: {state_err!r}")
        # 2) 推理权重：即使训练状态保存失败，也尽量留下可用于采样/部署的 LoRA 权重。
        try:
            rescue_name = f"{config.weights_name}-interrupted-{int(time.time())}"
            rescue_result = training_client.save_weights_for_sampler(name=rescue_name).result()
            print(f"已保存中断恢复推理权重: name={rescue_name} path={rescue_result.path}")
        except BaseException as rescue_err:
            print(f"警告：中断恢复推理权重保存失败（可能服务已不可达）: {rescue_err!r}")
        raise
    finally:
        # DB engine 已在每个 step 的评分事件循环内释放。
        if swanlab_run is not None:
            swanlab_run.finish()


if __name__ == "__main__":
    start = time.time()
    main()
    print("#" * 50)
    print("# all done")
    print(f"# train cost {time.time() - start:.2f}s")

# 这行是 train.py 每个训练步的简要统计，不是报错：
#
# Step 1 | reward: 0.013 | degenerate: 75% | datums: 4
#
# Step 1：第 2 个训练批次。代码从 0 开始编号，所以日志里的 Step 0 是第 1 步。
# reward: 0.013：这个批次里各 prompt 的“组平均奖励”再取平均。它是奖励分数，不是准确率；0.013 表示当前平均奖励很低。
# degenerate: 75%：当前批次有 4 个 prompt，其中 3 个 prompt 各自采样出的 SQL 奖励完全相同。奖励相同会导致组内 advantage 全为 0，这些组被跳过。它不表示 75% 的 SQL 文本相同。
# datums: 4：实际送去更新模型的 completion 样本数。当前配置每个 prompt 采样 4 条；4 个 datums 通常表示只有 1 个 prompt 组奖励有差异，因此仅这组参与训练。
# Step 0 的 reward: 0.000 | degenerate: 100% | datums: 0 表示这一批所有 prompt 组的采样奖励都没有组内差异，训练没有拿到有效更新样本；该步因此不会执行参数更新。相关计算见 grpo/train.py:624 和 grpo/train.py:634。
# 可以这样理解，但都不能单独当作训练效果结论：
#
# **reward：通常越高越好。**它是当前 step 中各问题“组平均奖励”的平均值，不是准确率。奖励由 SQL 格式、EXPLAIN、执行、结果非空和 gold 结果匹配等分项组成；建议结合分项和 result_correct 看，避免只看总分。
# **degenerate：通常越低越好。**它表示组内所有采样结果奖励完全相同、因此没有相对优势信号的问题组比例。0% 说明每组都有奖励差异，不代表 SQL 一定正确。
# **datums：不是越多越好，而是越多表示参与更新的采样条数越多。**它取决于 batch size、group size 和有多少组奖励不完全相同。datums: 0 表示本步没有有效样本，跳过参数更新；样本多也不保证质量更好。
# 例如 Step 7 | reward: 0.212 | degenerate: 0% | datums: 32：这一步平均奖励是 0.212，4 个问题组都有奖励差异，32 条采样都进入了训练更新（若配置为 batch size 4、group size 8）。要判断模型是否真的变好，还应观察 gold 正确率和独立验证集表现。


# 1、训练遇到的问题Step  24 | reward: 1.397 | degenerate: 0% | datums: 32
# Step  25 | reward: 0.100 | degenerate: 100% | datums: 0
# Step  26 | reward: 0.081 | degenerate: 75% | datums: 8
# Step  27 | reward: 0.100 | degenerate: 100% | datums: 0
# Step  28 | reward: 0.100 | degenerate: 100% | datums: 0
# Step  29 | reward: 0.100 | degenerate: 100% | datums: 0
# Step  30 | reward: 0.100 | degenerate: 100% | datums: 0
# Step  31 | reward: 0.100 | degenerate: 100% | datums: 0
# Step  32 | reward: 0.100 | degenerate: 100% | datums: 0
#解决：mysql服务炸了 没有获取到奖励，重启mysql服务解决

# 2、 奖励二分现象明显，reward 只落在 6 个离散值上，且高度集中在两端：
#
# reward	条数	占比
# 0.1（只有 format 分）	137	33.6%
# 0.4	3	0.7%
# 0.9（缺 correctness）	57	14.0%
# 1.0（正确但…）	67	16.4%
# 1.9	12	2.9%
# 2.0（满分，含 correctness）	132	32.4%
#解决：
