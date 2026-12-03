"""给 GRPO rollout 的 SQL 打可解释奖励，并执行只读安全门。

奖励项：
- SQL 可提取且非空：+0.1
- MySQL EXPLAIN 成功：+0.5，
- SQL 执行成功：+0.5  仅「干净执行（无 warning 无 error）」才给；有 warning 则清零
- 结果非空且不全为 NULL：+0.1
- 结果与期望答案（expected_rows）一致：+1.0（有 gold 时才参与）

不依赖 LangGraph；可单测、可复用于 rollout 与离线分析。
安全策略：只允许单条 SELECT / WITH 查询；超时/只读由 MySQL session 配置控制；
结果行数硬上限由调用方 SQL 限制或 GRPO_MAX_RESULT_ROWS 控制（超限不加执行分）。

正确性判定：把执行结果与 expected_rows 做规范化比较（忽略列名/顺序、行序无关、
数值用相对+绝对容差、NULL 语义化），完全一致才给 correctness 分。
"""
from __future__ import annotations

import asyncio
import re
from dataclasses import asdict, dataclass, field
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class RewardConfig:
    format_score: float = 0.1
    explain_score: float = 0.2
    execution_score: float = 0.2  # 仅「干净执行（无 warning 无 error）」才给；有 warning 则清零（方案 A 门禁）
    nonempty_score: float = 0.1
    correctness_score: float = 1.0  # 结果与 expected_rows 完全一致时的奖励
    timeout_s: float = 10.0  # SQL 的 EXPLAIN 和实际执行分别最多等待 10 秒；超时就停止该步骤
    max_result_rows: int = 1000  # 最多读取 1000 行结果。超过则标记超限、不给执行分；预览最多展示 5 行。
    float_tolerance: float = 1e-6  # 数值比较的绝对容差（相对容差由其与 |a|+|b| 组合）


@dataclass
class RewardResult:
    total: float
    components: dict[str, float]
    sql: str | None
    explain_ok: bool
    execute_ok: bool
    result_nonempty: bool
    result_rows: int | None
    result_preview: list[dict[str, Any]] | None
    result_correct: bool | None = None  # None=无 gold 未判定；True/False=与 expected_rows 比较结果
    rejected: bool = False
    error: str | None = None
    has_warning: bool = False  # 执行阶段是否产生 warning（如隐式类型转换）；有 warning 时 execution 分清零

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class UnsafeSQL(ValueError):
    """SQL is rejected by the read-only policy."""


def extract_sql(text_output: str | None) -> str | None:
    """Extract one SQL statement from a raw SQL reply or optional markdown code fence."""
    if not text_output or not text_output.strip():
        return None
    candidate = text_output.strip()
    fence = re.fullmatch(r"```(?:sql)?\s*(.*?)\s*```", candidate, flags=re.IGNORECASE | re.DOTALL)
    if fence:
        candidate = fence.group(1).strip()
    candidate = candidate.strip().rstrip(";").strip()
    # Contract is plain SQL, not arbitrary prose; the first statement must be query-shaped.
    if not re.match(r"^(SELECT|WITH)\b", candidate, flags=re.IGNORECASE):
        return None
    return candidate or None


def validate_readonly_sql(sql: str) -> None:
    """Allow exactly one SELECT or WITH statement; block common write/administrative verbs."""
    normalized = re.sub(r"/\*[\s\S]*?\*/|--[^\n]*|#[^\n]*", " ", sql).strip()
    normalized = re.sub(r"\s+", " ", normalized)
    if not normalized:
        raise UnsafeSQL("SQL 为空")
    # One statement only; allow a single trailing semicolon.
    statements = [part.strip() for part in normalized.split(";") if part.strip()]
    if len(statements) != 1:
        raise UnsafeSQL("只允许单条 SQL")
    statement = statements[0]
    if not re.match(r"^(SELECT|WITH)\b", statement, flags=re.IGNORECASE):
        raise UnsafeSQL("仅允许 SELECT / WITH 查询")
    forbidden = re.compile(
        r"\b(INSERT|UPDATE|DELETE|REPLACE|CREATE|ALTER|DROP|TRUNCATE|RENAME|GRANT|REVOKE|CALL|DO|HANDLER|LOAD|OUTFILE|DUMPFILE|LOCK|UNLOCK)\b",
        flags=re.IGNORECASE,
    )
    if forbidden.search(statement):
        raise UnsafeSQL("SQL 包含非只读操作")


def _has_useful_result(rows: list[dict[str, Any]]) -> bool:
    """判断结果是否"有用"：非空且至少一个单元格非 NULL。用于 nonempty 奖励判定。"""
    return bool(rows) and any(value is not None for row in rows for value in row.values())


def _normalize_value(value: Any) -> Any:
    """把单元格值规整为可比较的标量：数值转 float，Decimal 转 float，其余原样。"""
    if value is None:
        return None
    if isinstance(value, bool):  # bool 是 int 子类，须先判断，避免被当数值
        return value
    if isinstance(value, (int, float)):
        return float(value)
    # Decimal 等数值类型
    if hasattr(value, "as_integer_ratio") or type(value).__name__ == "Decimal":
        try:
            return float(value)
        except (TypeError, ValueError):
            return value
    return value


def _values_equal(a: Any, b: Any, tolerance: float) -> bool:
    """比较两个单元格值：数值用容差，其余用相等（含 None==None）。"""
    na, nb = _normalize_value(a), _normalize_value(b)
    if na is None and nb is None:
        return True
    if na is None or nb is None:
        return False
    if isinstance(na, (int, float)) and isinstance(nb, (int, float)) and not isinstance(na, bool) and not isinstance(nb, bool):
        # 相对容差 + 绝对容差 双重兜底，避免大数/小数比较失准
        return abs(na - nb) <= tolerance * max(1.0, abs(na), abs(nb))
    return na == nb


def _row_values(row: Any) -> list[Any]:
    """把一行（dict 或 list）转成值列表，忽略列名；非容器值包装成单元素列表。"""
    if isinstance(row, dict):
        return list(row.values())
    if isinstance(row, (list, tuple)):
        return list(row)
    return [row]


def _rows_match_multiset(actual: list[list[Any]], expected: list[list[Any]], tolerance: float) -> bool:
    """多集匹配：忽略行序、列序，逐行做"逐值容差配对"。

    因为数值比较带容差（0.1+0.2 ≈ 0.3），不能用精确签名，改用贪心配对：
    对每个 actual 行，找一个尚未被占用的 expected 行，使两者所有值能一一容差匹配。
    """
    used = [False] * len(expected)
    for a_vals in actual:
        matched = False
        for j, e_vals in enumerate(expected):
            if used[j]:
                continue
            if len(a_vals) != len(e_vals):
                continue
            if _values_pairwise_equal(a_vals, e_vals, tolerance):
                used[j] = True
                matched = True
                break
        if not matched:
            return False
    return True


def _values_pairwise_equal(a_vals: list[Any], e_vals: list[Any], tolerance: float) -> bool:
    """判断两行的值能否一一配对（忽略列顺序）后全部容差相等。"""
    a_remaining = list(a_vals)
    for ev in e_vals:
        hit = False
        for i, av in enumerate(a_remaining):
            if _values_equal(av, ev, tolerance):
                a_remaining.pop(i)
                hit = True
                break
        if not hit:
            return False
    return True


def _is_empty_result(rows: list[list[Any]]) -> bool:
    """判断结果是否"语义空"：0 行，或所有行、所有值均为 NULL。

    用于处理聚合空集：`SELECT SUM(x) ... WHERE <无匹配>` 在 MySQL 返回一行 NULL，
    语义上等价于"无结果"。gold 为空（[]）时，模型算出 [[None]] 也视为正确。
    """
    if not rows:
        return True
    return all(value is None for row in rows for value in row)


def results_match(
    actual_rows: list[dict[str, Any]],
    expected_rows: Any,
    tolerance: float = 1e-6,
) -> bool:
    """规范化比较执行结果与 expected_rows（gold）。

    - expected_rows 形如 [[109030.5]] 或 [["苹果", 71992.0], ...]，是"行"的列表。
    - 忽略列名、忽略列顺序、行序无关；数值用相对+绝对容差，NULL 语义化。
    - 空结果等价：gold 为空（[] 或全 NULL 行）时，模型算出空（0 行或全 NULL）也判正确；
      但 gold 有值时模型算出空则判错误（方向不可逆）。
    - 行数不同、或任一行无法配对，则判定不一致。
    """
    if expected_rows is None:
        return False
    if not isinstance(expected_rows, (list, tuple)):
        return False
    actual = [_row_values(r) for r in actual_rows]
    expected = [_row_values(r) for r in expected_rows]

    # 空结果等价：都空才正确；一方空一方非空则错误。
    actual_empty = _is_empty_result(actual)
    expected_empty = _is_empty_result(expected)
    if expected_empty:
        return actual_empty
    if actual_empty:
        return False

    if len(actual) != len(expected):
        return False
    return _rows_match_multiset(actual, expected, tolerance)


async def _run_with_timeout(awaitable, timeout_s: float):
    """给一个 awaitable 套 ``asyncio.wait_for`` 超时；超时抛 ``TimeoutError``。"""
    return await asyncio.wait_for(awaitable, timeout=timeout_s)


async def evaluate_sql(
    sql_output: str | None,
    session: AsyncSession,
    config: RewardConfig | None = None,
    *,
    expected_rows: Any = None,
    include_result_preview: bool = True,
) -> RewardResult:
    """Score one SQL output. EXPLAIN and execution run in one rollback-only session.

    SQL failure earns no execution-related score. Empty results are successful executions,
    but do not earn the optional nonempty-result bonus. If ``expected_rows``（gold）is
    provided, result correctness adds ``correctness_score``; otherwise it stays None. The
    function never commits.
    """
    cfg = config or RewardConfig()
    components = {
        "format": 0.0,
        "explain": 0.0,
        "execution": 0.0,
        "nonempty": 0.0,
        "correctness": 0.0,
    }
    sql = extract_sql(sql_output)
    result = RewardResult(
        total=0.0,
        components=components,
        sql=sql,
        explain_ok=False,
        execute_ok=False,
        result_nonempty=False,
        result_rows=None,
        result_preview=None,
        result_correct=None,
        rejected=False,
        error=None,
    )
    if not sql:
        result.error = "未提取到合法的非空 SELECT / WITH SQL"
        return result
    components["format"] = cfg.format_score

    try:
        validate_readonly_sql(sql)
    except UnsafeSQL as exc:
        result.rejected = True
        result.error = str(exc)
        # Unsafe/malformed output fails the hard gate and receives no reward.
        components["format"] = 0.0
        result.total = 0.0
        return result

    try:
        await _run_with_timeout(session.execute(text(f"EXPLAIN {sql}")), cfg.timeout_s)
        result.explain_ok = True
        components["explain"] = cfg.explain_score
    except Exception as exc:  # database or timeout errors are captured per rollout
        result.error = f"EXPLAIN 失败: {type(exc).__name__}: {exc}"[:500]
        result.total = round(sum(components.values()), 4)
        await session.rollback()
        return result

    try:
        execution = await _run_with_timeout(session.execute(text(sql)), cfg.timeout_s)
        fetched = await _run_with_timeout(
            asyncio.to_thread(execution.mappings().fetchmany, cfg.max_result_rows + 1),
            cfg.timeout_s,
        )
        if len(fetched) > cfg.max_result_rows:
            result.error = f"结果行数超过上限 {cfg.max_result_rows}"
            result.rejected = True
            result.total = round(sum(components.values()), 4)
            await session.rollback()
            return result
        rows = [dict(row) for row in fetched]
        result.execute_ok = True
        result.result_rows = len(rows)
        result.result_nonempty = _has_useful_result(rows)

        # 方案 A：warning 门禁 ——「能执行」收紧为「干净执行」。
        # 类型错误但语法合法的 SQL（如 CAST('2025Q1' AS DOUBLE)）能执行成功，
        # 但会逐行刷 warning（Truncated incorrect DOUBLE value / Incorrect datetime value）。
        # 这类 SQL 是 reward hacking 的温床：拿 execution 分却答非所问。故一旦有 warning，
        # execution 分清零，迫使模型学会「无类型转换的干净写法」。
        try:
            warning_rows = await _run_with_timeout(
                session.execute(text("SHOW WARNINGS")), cfg.timeout_s
            )
            warnings_fetched = warning_rows.fetchall()
            result.has_warning = bool(warnings_fetched)
        except Exception:  # SHOW WARNINGS 本身失败不影响主流程，按无 warning 处理
            result.has_warning = False

        if result.has_warning:
            components["execution"] = 0.0  # 有 warning：execution 分清零（方案 A 硬门禁）
        else:
            components["execution"] = cfg.execution_score
        if result.result_nonempty:
            components["nonempty"] = cfg.nonempty_score
        if expected_rows is not None:
            result.result_correct = results_match(rows, expected_rows, cfg.float_tolerance)
            if result.result_correct:
                components["correctness"] = cfg.correctness_score
        if include_result_preview:  # 只影响返回结果里是否附带预览，不影响 SQL 执行或奖励计算
            result.result_preview = rows[: min(5, cfg.max_result_rows)]
        await session.rollback()
    except Exception as exc:  # noqa: BLE001
        result.error = f"执行失败: {type(exc).__name__}: {exc}"[:500]
        await session.rollback()

    result.total = round(sum(components.values()), 4)
    return result


def evaluate_sql_sync(*args, **kwargs) -> RewardResult:
    """故意不提供同步版：async SQLAlchemy session 必须留在它的事件循环上。

    调用方应在 async context 中 ``await evaluate_sql(...)``，而非本函数。
    """
    raise RuntimeError("evaluate_sql 是异步函数；请在 async context 中 await evaluate_sql(...)")
