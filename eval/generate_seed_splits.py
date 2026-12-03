"""Generate stratified seed splits and compute gold from the local DW fixture."""

from __future__ import annotations

import json
import random
import sqlite3
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
RNG = random.Random(20261203)
DIFFICULTY = {
    "group_by": "easy", "filter_value": "easy", "count_distinct": "easy",
    "topn": "medium", "relative_time": "medium", "metric": "medium",
    "join_multi": "hard", "ratio": "hard",
}
STAGE_QUOTAS = {
    "train": [
        {"group_by": 49, "filter_value": 49, "count_distinct": 42, "topn": 14,
         "relative_time": 12, "metric": 14, "join_multi": 10, "ratio": 10},
        {"group_by": 21, "filter_value": 21, "count_distinct": 18, "topn": 28,
         "relative_time": 24, "metric": 28, "join_multi": 30, "ratio": 30},
    ],
    "validation": [
        {"group_by": 6, "filter_value": 6, "count_distinct": 5, "topn": 2,
         "relative_time": 1, "metric": 2, "join_multi": 2, "ratio": 1},
        {"group_by": 3, "filter_value": 3, "count_distinct": 2, "topn": 3,
         "relative_time": 3, "metric": 4, "join_multi": 4, "ratio": 3},
    ],
    "test": [
        {"group_by": 6, "filter_value": 6, "count_distinct": 5, "topn": 2,
         "relative_time": 1, "metric": 2, "join_multi": 2, "ratio": 1},
        {"group_by": 3, "filter_value": 3, "count_distinct": 2, "topn": 3,
         "relative_time": 3, "metric": 4, "join_multi": 4, "ratio": 3},
    ],
}


def fixture_db() -> sqlite3.Connection:
    connection = sqlite3.connect(":memory:")
    script = (BASE / "sql/dw.sql").read_text(encoding="utf-8")
    for statement in script.split(";"):
        statement = statement.strip()
        if not statement or statement.upper().startswith(("SET NAMES", "CREATE DATABASE", "GRANT ", "USE ")):
            continue
        connection.execute(statement)
    return connection


def create_candidates(db: sqlite3.Connection) -> dict[str, list[tuple[str, str, str]]]:
    pool: dict[str, list[tuple[str, str, str]]] = defaultdict(list)

    def add(category: str, query: str, sql: str, family: str) -> None:
        pool[category].append((query, sql, family))

    dimensions = [
        ("f.date_id", "订单日期", "fact_order f", "f.date_id"),
        ("f.customer_id", "客户编号", "fact_order f", "f.customer_id"),
        ("f.product_id", "商品编号", "fact_order f", "f.product_id"),
        ("f.region_id", "地区编号", "fact_order f", "f.region_id"),
        ("p.category", "商品类别", "fact_order f JOIN dim_product p ON p.product_id=f.product_id", "p.category"),
        ("p.brand", "商品品牌", "fact_order f JOIN dim_product p ON p.product_id=f.product_id", "p.brand"),
        ("c.member_level", "会员等级", "fact_order f JOIN dim_customer c ON c.customer_id=f.customer_id", "c.member_level"),
        ("c.gender", "客户性别", "fact_order f JOIN dim_customer c ON c.customer_id=f.customer_id", "c.gender"),
        ("r.province", "省份", "fact_order f JOIN dim_region r ON r.region_id=f.region_id", "r.province"),
        ("r.region_name", "大区", "fact_order f JOIN dim_region r ON r.region_id=f.region_id", "r.region_name"),
    ]
    metrics = [
        ("COUNT(*)", "订单笔数"), ("ROUND(SUM(f.order_amount),2)", "订单金额总和"),
        ("SUM(f.order_quantity)", "购买件数总和"),
        ("ROUND(AVG(f.order_amount),2)", "平均订单金额"),
    ]
    date_filters = [
        ("2025年1月", "f.date_id BETWEEN 20250101 AND 20250131", "2025-01"),
        ("2025年2月", "f.date_id BETWEEN 20250201 AND 20250228", "2025-02"),
        ("2025年3月", "f.date_id BETWEEN 20250301 AND 20250331", "2025-03"),
        ("2025年第一季度", "f.date_id BETWEEN 20250101 AND 20250331", "2025-Q1"),
        ("2025年1月上半月", "f.date_id BETWEEN 20250101 AND 20250115", "2025-01a"),
        ("2025年1月下半月", "f.date_id BETWEEN 20250116 AND 20250131", "2025-01b"),
        ("2025年2月上半月", "f.date_id BETWEEN 20250201 AND 20250214", "2025-02a"),
        ("2025年2月下半月", "f.date_id BETWEEN 20250215 AND 20250228", "2025-02b"),
        ("2025年3月上半月", "f.date_id BETWEEN 20250301 AND 20250315", "2025-03a"),
        ("2025年3月下半月", "f.date_id BETWEEN 20250316 AND 20250331", "2025-03b"),
    ]

    for expr, label, from_sql, group_expr in dimensions:
        for period, predicate, period_key in date_filters:
            for metric_sql, metric_label in metrics:
                sql = f"SELECT {expr}, {metric_sql} FROM {from_sql} WHERE {predicate} GROUP BY {group_expr} ORDER BY {group_expr}"
                query = f"{period}按{label}分组统计{metric_label}，按{label}升序排列。"
                add("group_by", query, sql, f"group:{period_key}:{expr}:{metric_sql}")

    # Value filters use actual distinct fixture values and several unambiguous predicates.
    values = [
        ("f.customer_id", "客户编号", "fact_order f", "f.customer_id"),
        ("f.product_id", "商品编号", "fact_order f", "f.product_id"),
        ("f.region_id", "地区编号", "fact_order f", "f.region_id"),
        ("p.category", "商品类别", "fact_order f JOIN dim_product p ON p.product_id=f.product_id", "p.category"),
        ("p.brand", "品牌", "fact_order f JOIN dim_product p ON p.product_id=f.product_id", "p.brand"),
        ("c.member_level", "会员等级", "fact_order f JOIN dim_customer c ON c.customer_id=f.customer_id", "c.member_level"),
        ("c.gender", "客户性别", "fact_order f JOIN dim_customer c ON c.customer_id=f.customer_id", "c.gender"),
        ("r.province", "省份", "fact_order f JOIN dim_region r ON r.region_id=f.region_id", "r.province"),
    ]
    for expr, label, from_sql, _ in values:
        for (value,) in db.execute(f"SELECT DISTINCT {expr} FROM {from_sql} WHERE {expr} IS NOT NULL"):
            safe = str(value).replace("'", "''")
            sql = f"SELECT f.order_id, f.order_amount, f.order_quantity FROM {from_sql} WHERE {expr}='{safe}' ORDER BY f.order_id"
            query = f"筛选{label}为“{value}”的订单，返回订单编号、订单金额和购买数量。"
            add("filter_value", query, sql, f"filter:{expr}:{value}")
    numeric_filters = [
        ("f.order_amount", "订单金额", [100, 300, 500, 800, 1000, 1500, 2000, 3000, 5000, 8000], "元"),
        ("f.order_quantity", "购买数量", [1, 2, 3, 5, 8, 10], "件"),
    ]
    for expr, label, thresholds, unit in numeric_filters:
        for threshold in thresholds:
            for op, phrase in [(">", "大于"), ("<=", "不超过")]:
                sql = f"SELECT f.order_id, f.order_amount, f.order_quantity FROM fact_order f WHERE {expr}{op}{threshold} ORDER BY f.order_id"
                query = f"筛选{label}{phrase}{threshold}{unit}的订单，返回订单编号、订单金额和购买数量。"
                add("filter_value", query, sql, f"filter:{expr}:{op}:{threshold}")

    distinct_exprs = [
        ("f.customer_id", "客户", "fact_order f"), ("f.product_id", "商品", "fact_order f"),
        ("f.region_id", "地区", "fact_order f"), ("f.date_id", "下单日期", "fact_order f"),
        ("p.category", "商品类别", "fact_order f JOIN dim_product p ON p.product_id=f.product_id"),
        ("p.brand", "品牌", "fact_order f JOIN dim_product p ON p.product_id=f.product_id"),
        ("c.member_level", "会员等级", "fact_order f JOIN dim_customer c ON c.customer_id=f.customer_id"),
        ("r.province", "省份", "fact_order f JOIN dim_region r ON r.region_id=f.region_id"),
    ]
    for expr, label, from_sql in distinct_exprs:
        for period, predicate, period_key in date_filters:
            sql = f"SELECT COUNT(DISTINCT {expr}) FROM {from_sql} WHERE {predicate}"
            add("count_distinct", f"统计{period}有订单的不同{label}数量。", sql, f"distinct:{period_key}:{expr}")
    for threshold in [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1200, 1500, 1800, 2000, 2500, 3000, 4000, 5000, 6500, 8000, 9000, 9500]:
        for expr, label in [("f.customer_id", "客户"), ("f.product_id", "商品"), ("f.region_id", "地区")]:
            sql = f"SELECT COUNT(DISTINCT {expr}) FROM fact_order f WHERE f.order_amount>{threshold}"
            add("count_distinct", f"订单金额大于{threshold}元的订单涉及多少个不同{label}？", sql, f"distinct:amount:{threshold}:{expr}")

    # Top-N groupings, period comparisons, and metric definitions.
    top_dims = [("f.customer_id", "客户编号", "fact_order f"), ("p.product_name", "商品", "fact_order f JOIN dim_product p ON p.product_id=f.product_id"),
                ("r.province", "省份", "fact_order f JOIN dim_region r ON r.region_id=f.region_id"),
                ("p.brand", "品牌", "fact_order f JOIN dim_product p ON p.product_id=f.product_id")]
    for period, predicate, period_key in date_filters:
        for expr, label, from_sql in top_dims:
            for metric_sql, metric_label in metrics[:3]:
                for limit in [2, 3, 5, 7, 10]:
                    sql = f"SELECT {expr}, {metric_sql} FROM {from_sql} WHERE {predicate} GROUP BY {expr} ORDER BY 2 DESC, 1 ASC LIMIT {limit}"
                    add("topn", f"{period}{label}按{metric_label}从高到低列出前{limit}名；并列时按{label}升序。", sql, f"topn:{period_key}:{expr}:{metric_sql}:{limit}")

    for period, predicate, period_key in date_filters:
        for metric_sql, metric_label in metrics[:3]:
            sql = f"SELECT {metric_sql} FROM fact_order f WHERE {predicate}"
            add("relative_time", f"计算{period}的{metric_label}。", sql, f"window:{period_key}:{metric_sql}")
    for first, second in [(1, 2), (1, 3), (2, 3)]:
        for metric_sql, metric_label in metrics[:3]:
            sql = (f"SELECT SUM(CASE WHEN d.month={first} THEN f.order_amount ELSE 0 END), "
                   f"SUM(CASE WHEN d.month={second} THEN f.order_amount ELSE 0 END) "
                   f"FROM fact_order f JOIN dim_date d ON d.date_id=f.date_id WHERE d.year=2025 AND d.month IN ({first},{second})") if metric_sql == "ROUND(SUM(f.order_amount),2)" else (
                   f"SELECT SUM(CASE WHEN d.month={first} THEN f.order_quantity ELSE 0 END), "
                   f"SUM(CASE WHEN d.month={second} THEN f.order_quantity ELSE 0 END) "
                   f"FROM fact_order f JOIN dim_date d ON d.date_id=f.date_id WHERE d.year=2025 AND d.month IN ({first},{second})" if metric_sql == "SUM(f.order_quantity)" else
                   f"SELECT SUM(CASE WHEN d.month={first} THEN 1 ELSE 0 END), SUM(CASE WHEN d.month={second} THEN 1 ELSE 0 END) FROM fact_order f JOIN dim_date d ON d.date_id=f.date_id WHERE d.year=2025 AND d.month IN ({first},{second})")
            add("relative_time", f"比较2025年{first}月与{second}月的{metric_label}，分别给出两月数值。", sql, f"compare:{first}:{second}:{metric_sql}")
    for metric_sql, metric_label, alias in [
        ("COUNT(*)", "订单笔数", "COUNT(*)"),
        ("ROUND(SUM(f.order_amount),2)", "订单金额总和", "ROUND(SUM(f.order_amount),2)"),
        ("SUM(f.order_quantity)", "购买件数总和", "SUM(f.order_quantity)"),
    ]:
        sql = f"SELECT d.month, {alias} FROM fact_order f JOIN dim_date d ON d.date_id=f.date_id WHERE d.year=2025 AND d.quarter='Q1' GROUP BY d.month ORDER BY d.month"
        add("relative_time", f"按月份列出2025年第一季度各月的{metric_label}，按月份升序。", sql, f"quarter-month:{metric_sql}")
    add("relative_time", "按日期升序列出2025年第一季度每天的订单笔数。",
        "SELECT d.date_id, COUNT(*) FROM fact_order f JOIN dim_date d ON d.date_id=f.date_id WHERE d.year=2025 AND d.quarter='Q1' GROUP BY d.date_id ORDER BY d.date_id",
        "quarter-daily-order-count")
    add("relative_time", "按日期升序列出2025年第一季度每天的订单金额总和。",
        "SELECT d.date_id, ROUND(SUM(f.order_amount),2) FROM fact_order f JOIN dim_date d ON d.date_id=f.date_id WHERE d.year=2025 AND d.quarter='Q1' GROUP BY d.date_id ORDER BY d.date_id",
        "quarter-daily-order-amount")

    metric_dims = [("p.category", "商品类别", "fact_order f JOIN dim_product p ON p.product_id=f.product_id"),
                   ("p.brand", "品牌", "fact_order f JOIN dim_product p ON p.product_id=f.product_id"),
                   ("c.member_level", "会员等级", "fact_order f JOIN dim_customer c ON c.customer_id=f.customer_id"),
                   ("r.region_name", "大区", "fact_order f JOIN dim_region r ON r.region_id=f.region_id"),
                   ("r.province", "省份", "fact_order f JOIN dim_region r ON r.region_id=f.region_id")]
    for period, predicate, period_key in date_filters:
        for expr, label, from_sql in metric_dims:
            sql = f"SELECT {expr}, ROUND(SUM(f.order_amount),2), ROUND(SUM(f.order_amount)*1.0/COUNT(*),2) FROM {from_sql} WHERE {predicate} GROUP BY {expr} ORDER BY {expr}"
            query = f"{period}按{label}统计GMV（订单金额之和）和AOV（订单金额之和除以订单笔数）。"
            add("metric", query, sql, f"metric:{period_key}:{expr}")
            for measure_sql, measure_text, suffix in [
                ("COUNT(*)", "订单笔数", "count"),
                ("SUM(f.order_quantity)", "购买件数总和", "quantity"),
                ("ROUND(AVG(f.order_amount),2)", "平均订单金额", "avg_amount"),
            ]:
                metric_query = f"{period}按{label}统计{measure_text}，每组一行并按{label}升序。"
                metric_sql = f"SELECT {expr}, {measure_sql} FROM {from_sql} WHERE {predicate} GROUP BY {expr} ORDER BY {expr}"
                add("metric", metric_query, metric_sql, f"metric:{period_key}:{expr}:{suffix}")

    join_specs = [
        ("r.province", "省份", "c.member_level", "会员等级", "fact_order f JOIN dim_region r ON r.region_id=f.region_id JOIN dim_customer c ON c.customer_id=f.customer_id"),
        ("r.region_name", "大区", "c.gender", "客户性别", "fact_order f JOIN dim_region r ON r.region_id=f.region_id JOIN dim_customer c ON c.customer_id=f.customer_id"),
        ("r.region_name", "大区", "p.category", "商品类别", "fact_order f JOIN dim_region r ON r.region_id=f.region_id JOIN dim_product p ON p.product_id=f.product_id"),
        ("p.brand", "品牌", "c.member_level", "会员等级", "fact_order f JOIN dim_product p ON p.product_id=f.product_id JOIN dim_customer c ON c.customer_id=f.customer_id"),
        ("d.month", "月份", "p.category", "商品类别", "fact_order f JOIN dim_date d ON d.date_id=f.date_id JOIN dim_product p ON p.product_id=f.product_id"),
        ("r.province", "省份", "p.brand", "品牌", "fact_order f JOIN dim_region r ON r.region_id=f.region_id JOIN dim_product p ON p.product_id=f.product_id"),
        ("r.province", "省份", "c.member_level", "会员等级", "fact_order f JOIN dim_region r ON r.region_id=f.region_id JOIN dim_customer c ON c.customer_id=f.customer_id"),
    ]
    for period, predicate, period_key in date_filters:
        for left, left_label, right, right_label, from_sql in join_specs:
            sql = f"SELECT {left}, {right}, COUNT(*), ROUND(SUM(f.order_amount),2), SUM(f.order_quantity) FROM {from_sql} WHERE {predicate} GROUP BY {left}, {right} ORDER BY {left}, {right}"
            query = f"关联订单与对应的客户、商品、地区、日期维表，{period}按{left_label}和{right_label}统计订单笔数、订单金额总和及购买件数。"
            add("join_multi", query, sql, f"join:{period_key}:{left}:{right}")

    ratio_dims = [("p.category", "商品类别", "fact_order f JOIN dim_product p ON p.product_id=f.product_id"),
                  ("p.brand", "品牌", "fact_order f JOIN dim_product p ON p.product_id=f.product_id"),
                  ("r.region_name", "大区", "fact_order f JOIN dim_region r ON r.region_id=f.region_id"),
                  ("r.province", "省份", "fact_order f JOIN dim_region r ON r.region_id=f.region_id"),
                  ("c.member_level", "会员等级", "fact_order f JOIN dim_customer c ON c.customer_id=f.customer_id"),
                  ("c.gender", "客户性别", "fact_order f JOIN dim_customer c ON c.customer_id=f.customer_id")]
    for period, predicate, period_key in date_filters:
        for expr, label, from_sql in ratio_dims:
            sql = (f"SELECT {expr}, ROUND(SUM(f.order_amount),2), "
                   f"ROUND(SUM(f.order_amount)*100.0/(SELECT SUM(x.order_amount) FROM fact_order x WHERE {predicate.replace('f.', 'x.')}),2) "
                   f"FROM {from_sql} WHERE {predicate} GROUP BY {expr} ORDER BY {expr}")
            query = f"{period}按{label}统计订单金额，并计算各组金额占该期间全部订单金额的百分比。"
            add("ratio", query, sql, f"ratio:{period_key}:{expr}")
    return pool


def main() -> None:
    db = fixture_db()
    pool = create_candidates(db)
    selected: dict[str, list[list[tuple[str, str, str, str]]]] = {
        name: [[], []] for name in STAGE_QUOTAS
    }
    used_questions: set[str] = set()
    used_families: set[str] = set()
    used_sql: set[str] = set()
    for category in DIFFICULTY:
        candidates = pool[category]
        RNG.shuffle(candidates)
        for split, stages in STAGE_QUOTAS.items():
            for stage_index, quotas in enumerate(stages):
                needed = quotas[category]
                accepted = 0
                while candidates and accepted < needed:
                    query, sql, family = candidates.pop()
                    if query in used_questions or family in used_families or sql in used_sql:
                        continue
                    try:
                        rows = db.execute(sql).fetchall()
                    except sqlite3.Error as error:
                        print(f"Skipping invalid {category} SQL: {error}: {sql}")
                        continue
                    used_questions.add(query)
                    used_families.add(family)
                    used_sql.add(sql)
                    selected[split][stage_index].append((category, query, sql, json.dumps(rows, ensure_ascii=False, separators=(",", ":"))))
                    accepted += 1
                if accepted != needed:
                    raise SystemExit(f"{split}/stage{stage_index + 1}/{category}: need {needed}, got {accepted}; candidates exhausted")

    for split, stage_rows in selected.items():
        for rows in stage_rows:
            RNG.shuffle(rows)
        rows = stage_rows[0] + stage_rows[1]
        path = OUT / f"questions_seed_{split}.jsonl"
        records = []
        for index, (category, query, sql, expected_rows) in enumerate(rows, 1):
            records.append({
                "id": f"q_{split}_{index:04d}", "category": category,
                "difficulty": DIFFICULTY[category], "query": query,
                "reference_sql": sql, "expected_rows": json.loads(expected_rows),
                "source": "generated_from_sql_dw_fixture", "review_status": "needs_review",
            })
        path.write_text("".join(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n" for record in records), encoding="utf-8")
        print(f"{path.name}: {len(records)}")


if __name__ == "__main__":
    main()
