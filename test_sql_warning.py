"""测试三种 date_id 写法的 warning 与结果差异。

目的：验证「warning ≠ error，SQL 依然执行成功」——类型错误但语法合法的
SQL 能 EXPLAIN 通过、能执行、不抛异常，只是刷 warning，因此 reward.py 的
execution 分照拿。这是 reward hacking 的机制之一。

运行：
    uv run python grpo/test_sql_warning.py
"""
from __future__ import annotations

import warnings

from sqlalchemy import create_engine, text

DB_URL = "mysql+pymysql://atguigu:Atguigu.123@localhost:3306/dw2?charset=utf8mb4"


def run(sql: str, label: str) -> None:
    engine = create_engine(DB_URL, echo=False)
    print("=" * 70)
    print(f"[{label}]")
    print("SQL:", sql.strip().replace("\n", " "))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            with engine.connect() as conn:
                # EXPLAIN 是否通过（语法合法性）
                try:
                    conn.execute(text(f"EXPLAIN {sql}"))
                    explain_ok = True
                except Exception as e:
                    explain_ok = False
                    print("EXPLAIN 失败:", repr(e))

                # 真正执行，看结果和 warning
                rows = conn.execute(text(sql)).fetchall()
                n_warn = len([w for w in caught if "Warning" in str(w.category)])
                n_error = len([w for w in caught if "Error" in str(w.category)])
                print(f"  执行成功, 返回行数={len(rows)}, warning 数={n_warn}, error 数={n_error}")
                for w in caught[:3]:
                    print(f"    - {w.category.__name__}: {w.message}")
        except Exception as e:
            print("  执行抛异常:", repr(e))
    engine.dispose()
    print()


if __name__ == "__main__":
    # 写法 1：整数直接比较（正确，无 warning）
    run(
        "SELECT f.order_id, f.order_amount FROM dw2.fact_order f WHERE f.date_id = 20250101",
        "写法1 整数直接比较 date_id=20250101（正确）",
    )

    # 写法 2：裸算术表达式（静默算错，无 warning，返回空）
    run(
        "SELECT f.order_id, f.order_amount FROM dw2.fact_order f WHERE f.date_id = 2025-01-01",
        "写法2 算术表达式 date_id=2025-01-01（静默算成 2023，返回空）",
    )

    # 写法 3：整数强转 DATE（刷 warning：Incorrect datetime value）
    run(
        "SELECT f.order_id, f.order_amount FROM dw2.fact_order f WHERE f.date_id = CAST(20250101 AS DATE)",
        "写法3 CAST(20250101 AS DATE)（刷 Incorrect datetime value warning）",
    )

    # 写法 4：复现 2025Q1 报错（刷 Truncated incorrect DOUBLE value）
    run(
        "SELECT dc.member_level, SUM(f.order_amount) AS gmv "
        "FROM dw2.fact_order f "
        "JOIN dw2.dim_customer dc ON dc.customer_id = f.customer_id "
        "JOIN dw2.dim_date dd ON dd.date_id = f.date_id "
        "WHERE dd.quarter = 'Q1' "
        "AND CAST(f.date_id AS DOUBLE) = CAST(CONCAT(dd.year, dd.quarter) AS DOUBLE) "
        "GROUP BY dc.member_level ORDER BY dc.member_level",
        "写法4 CAST(CONCAT(year,quarter) AS DOUBLE)（刷 Truncated incorrect DOUBLE value）",
    )
