"""对 rollouts.jsonl 做准确率测评。

读取 ``llm-request.py`` 产出的 rollout 结果，统计每道题采样里
"结果正确"（``result_correct == True``，即与 expected_rows 匹配）的情况，
输出两种准确率口径：

- **pass@1**：一问一答，每题只看第一条采样（``sample_index == 0``）是否正确。
  准确率 = 第一条采样正确的题数 / 有效题数。
- **pass@N**：一问多答，每题全部 N 条采样（N = group_size，如 4）中 ≥1 条正确即算"答对"。
  准确率 = 至少一条正确的题数 / 有效题数。

口径约定：
- 有 gold（``expected_rows`` 非 None，含空列表 []）的题才参与准确率统计；
  无 gold 的题排除在分母之外，单独列出。
- 每个 sample：``result_correct=True`` 判对；``False`` 或 ``null``（EXPLAIN/执行失败
  未走到正确性判定）以及 sample 本身 error 均判错。
- 空结果题（expected_rows 为空或全 NULL）若模型也返回空，``result_correct=True``，
  计入"答对"。

运行：
    uv run python grpo/eval.py [--rollouts grpo/outputs/rollouts.jsonl] [--out grpo/outputs]
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def load_rollouts(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def extract_query(prompt: str | None) -> str:
    """从 user prompt 里提取用户查询文本（用于报告展示）。"""
    if not prompt:
        return ""
    m = re.search(r"用户查询如下：\s*\n(.*?)\n\n输出：", prompt, flags=re.S)
    if m:
        return m.group(1).strip()
    return prompt[:80]


def _sample_correct(s: dict[str, Any]) -> bool:
    """单个 sample 是否判定为正确。error / result_correct != True 均判错。"""
    if s.get("error"):
        return False
    rd = s.get("reward_detail") or {}
    return rd.get("result_correct") is True


def evaluate(data: dict[str, Any]) -> dict[str, Any]:
    prompts = data.get("prompts", [])
    per_prompt = []
    judged_prompts = 0       # 有 gold、可判定的题数
    pass1_prompts = 0        # pass@1：第一条采样正确即答对的题数
    passn_prompts = 0        # pass@N：任意一条采样正确的题数
    total_samples = 0        # 判定过的 sample 数
    correct_samples = 0      # 判定为正确的 sample 数
    group_size = 0           # 每题采样数（N），取所有有效题的最大采样数
    null_prompts = []        # 无 gold 无法判定的题

    for pr in prompts:
        samples = pr.get("samples", [])
        idx = pr.get("prompt_index")
        query = extract_query(pr.get("prompt"))
        expected_rows = pr.get("expected_rows")

        # 是否有 gold：expected_rows 非 None 即视为"有 gold、可判定"。
        # 注意：expected_rows 为空列表 []（空结果题）也算"有 gold"。
        has_gold = expected_rows is not None

        if not has_gold:
            null_prompts.append({"prompt_index": idx, "query": query})
            per_prompt.append({
                "prompt_index": idx,
                "query": query,
                "expected_rows": expected_rows,
                "verdict": "no_gold",
                "first_correct": None,
                "correct_samples": 0,
                "total_samples": len(samples),
                "pass1": None,
                "passk": None,
            })
            continue

        # 有 gold：逐 sample 判定。
        judged_prompts += 1
        group_size = max(group_size, len(samples))
        # 第一条采样：按 sample_index 定位，找不到就退化为列表第一个。
        first = next((s for s in samples if s.get("sample_index") == 0), None)
        if first is None and samples:
            first = samples[0]
        first_correct = _sample_correct(first) if first is not None else False

        c = sum(1 for s in samples if _sample_correct(s))
        pass1 = first_correct
        passn = c > 0
        if pass1:
            pass1_prompts += 1
        if passn:
            passn_prompts += 1

        total_samples += len(samples)
        correct_samples += c

        per_prompt.append({
            "prompt_index": idx,
            "query": query,
            "expected_rows": expected_rows,
            "verdict": "pass" if passn else "fail",
            "first_correct": first_correct,
            "correct_samples": c,
            "total_samples": len(samples),
            "pass1": pass1,
            "passn": passn,
        })

    pass_at_1 = (pass1_prompts / judged_prompts) if judged_prompts else None
    pass_at_n = (passn_prompts / judged_prompts) if judged_prompts else None
    sample_acc = (correct_samples / total_samples) if total_samples else None

    return {
        "pass_at_1": pass_at_1,
        "pass_at_1_detail": {
            "passed_prompts": pass1_prompts,
            "judged_prompts": judged_prompts,
            "no_gold_prompts": len(null_prompts),
        },
        "group_size": group_size,
        "pass_at_n": pass_at_n,
        "pass_at_n_detail": {
            "passed_prompts": passn_prompts,
            "judged_prompts": judged_prompts,
        },
        "sample_accuracy": sample_acc,
        "sample_accuracy_detail": {
            "correct_samples": correct_samples,
            "judged_samples": total_samples,
        },
        "per_prompt": per_prompt,
        "null_prompts": null_prompts,
    }


def render_report(result: dict[str, Any]) -> str:
    lines: list[str] = []
    p1 = result["pass_at_1"]
    pn = result["pass_at_n"]
    sa = result["sample_accuracy"]
    gs = result["group_size"]
    d1 = result["pass_at_1_detail"]
    dn = result["pass_at_n_detail"]
    ds = result["sample_accuracy_detail"]

    lines.append("=" * 60)
    lines.append("rollouts 准确率测评")
    lines.append("=" * 60)
    lines.append(f"pass@1 准确率 : {p1:.2%}  ({d1['passed_prompts']}/{d1['judged_prompts']})" if p1 is not None else "pass@1 准确率 : 无有效题")
    lines.append(f"pass@{gs} 准确率 : {pn:.2%}  ({dn['passed_prompts']}/{dn['judged_prompts']})" if pn is not None else f"pass@{gs} 准确率 : 无有效题")
    lines.append(f"逐样本正确率 : {sa:.2%}  ({ds['correct_samples']}/{ds['judged_samples']})" if sa is not None else "逐样本正确率 : 无有效样本")
    lines.append(f"无 gold 题数  : {d1['no_gold_prompts']}（排除在准确率分母外）")
    lines.append("-" * 60)
    for row in result["per_prompt"]:
        v = row["verdict"]
        if v == "no_gold":
            lines.append(f"[{row['prompt_index']}] {row['query'][:40]}  -> 无 gold，跳过")
        else:
            mark = "PASS" if row["passn"] else "FAIL"
            lines.append(
                f"[{row['prompt_index']}] {mark}  1st={'Y' if row['first_correct'] else 'N'}  any={row['correct_samples']}/{row['total_samples']}  {row['query'][:40]}"
            )
    lines.append("=" * 60)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rollouts", type=Path, default=ROOT / "grpo/outputs/test-messages_20261203_135442.jsonl")
    parser.add_argument("--json", action="store_true", help="以 JSON 输出完整明细（默认打印可读报告）")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "grpo/outputs",
        help="把报告写入的目录（文件名自动带时间前缀）；默认写入 grpo/outputs",
    )
    args = parser.parse_args()

    data = load_rollouts(args.rollouts)
    result = evaluate(data)

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    else:
        report = render_report(result)
        print(report)
        args.out.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = args.out / f"eval_{ts}.txt"
        out_path.write_text(report + "\n", encoding="utf-8")
        print(f"\n[已写入] {out_path}")


if __name__ == "__main__":
    main()
