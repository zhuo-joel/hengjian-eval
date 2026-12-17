import csv
import html
import io
import json
from collections import defaultdict
from typing import Any

from .db import from_json


METRIC_NAMES = {
    "similarity": "参考相似度",
    "keywords": "要点覆盖",
    "exact": "完全匹配",
    "llm_judge": "裁判评分",
}


def summarize_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        groups[result["model_id"]].append(result)
    summaries = []
    for model_id, rows in groups.items():
        scores = [float(row["score"]) for row in rows if row.get("score") is not None]
        success = [row for row in rows if row["status"] == "success"]
        category_rows: dict[str, list[float]] = defaultdict(list)
        for row in rows:
            if row.get("score") is not None:
                category_rows[row["category"]].append(float(row["score"]))
        summaries.append({
            "model_id": model_id,
            "model_name": rows[0]["model_name"],
            "provider": rows[0]["provider"],
            "total": len(rows),
            "success": len(success),
            "success_rate": round(len(success) / len(rows) * 100, 2) if rows else 0,
            "average_score": round(sum(scores) / len(scores), 2) if scores else None,
            "scored_count": len(scores),
            "average_latency_ms": round(sum(row["latency_ms"] for row in success) / len(success)) if success else 0,
            "prompt_tokens": sum(row["prompt_tokens"] for row in rows),
            "completion_tokens": sum(row["completion_tokens"] for row in rows),
            "total_tokens": sum(row["prompt_tokens"] + row["completion_tokens"] for row in rows),
            "cost": round(sum(row["cost"] for row in rows), 6),
            "category_scores": {
                category: round(sum(values) / len(values), 2)
                for category, values in sorted(category_rows.items())
            },
        })
    return sorted(summaries, key=lambda row: row["average_score"] if row["average_score"] is not None else -1, reverse=True)


def normalize_result(row: dict[str, Any]) -> dict[str, Any]:
    return {
        **row,
        "expected_keywords": from_json(row.get("expected_keywords"), []),
        "metric_scores": from_json(row.get("metric_scores"), {}),
    }


def build_json_report(run: dict[str, Any], results: list[dict[str, Any]]) -> str:
    payload = {
        "run": {**run, "config": from_json(run.get("config"), {})},
        "summary": summarize_results(results),
        "results": [normalize_result(row) for row in results],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def build_csv_report(results: list[dict[str, Any]]) -> str:
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "模型", "Provider", "分类", "输入", "参考答案", "模型回答", "总分", "分项得分",
        "状态", "延迟(ms)", "输入Token", "输出Token", "估算成本(CNY)", "错误/裁判说明",
    ])
    for row in results:
        writer.writerow([
            row["model_name"], row["provider"], row["category"], row["input"], row["reference"],
            row["output"], row["score"] if row["score"] is not None else "",
            json.dumps(from_json(row["metric_scores"], {}), ensure_ascii=False), row["status"],
            row["latency_ms"], row["prompt_tokens"], row["completion_tokens"], row["cost"],
            row["error"] or row["judge_reason"],
        ])
    return "\ufeff" + output.getvalue()


def _score(value: Any) -> str:
    return "—" if value is None else f"{float(value):.1f}"


def build_html_report(run: dict[str, Any], results: list[dict[str, Any]]) -> str:
    summaries = summarize_results(results)
    summary_rows = "".join(
        f"<tr><td>{html.escape(row['model_name'])}</td><td><strong>{_score(row['average_score'])}</strong></td>"
        f"<td>{row['success_rate']:.1f}%</td><td>{row['average_latency_ms']} ms</td>"
        f"<td>{row['total_tokens']}</td><td>¥{row['cost']:.4f}</td></tr>"
        for row in summaries
    )
    detail_rows = "".join(
        f"<tr><td>{html.escape(row['model_name'])}</td><td>{html.escape(row['category'])}</td>"
        f"<td class='input'>{html.escape(row['input'])}</td><td class='input'>{html.escape(row['output'] or row['error'])}</td>"
        f"<td>{_score(row['score'])}</td><td>{html.escape(json.dumps(from_json(row['metric_scores'], {}), ensure_ascii=False))}</td></tr>"
        for row in results
    )
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>衡鉴评测报告 · {html.escape(run['name'])}</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC",sans-serif;margin:0;background:#f5f7fb;color:#182133;line-height:1.6}}
main{{max-width:1280px;margin:auto;padding:48px 28px}}header{{background:#172554;color:white;padding:36px;border-radius:20px;margin-bottom:24px}}
h1{{margin:0 0 8px;font-size:30px}}header p{{margin:4px 0;color:#cbd5e1}}h2{{margin-top:32px;font-size:20px}}
section{{background:white;border:1px solid #e5eaf2;border-radius:16px;padding:24px;margin:16px 0;overflow:auto}}
table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{padding:12px;border-bottom:1px solid #e8edf4;text-align:left;vertical-align:top}}
th{{color:#64748b;background:#f8fafc;white-space:nowrap}}td.input{{min-width:260px;white-space:pre-wrap}}footer{{color:#64748b;font-size:12px;margin-top:24px}}
@media print{{body{{background:white}}main{{padding:0}}section{{break-inside:avoid}}}}
</style></head><body><main>
<header><h1>衡鉴 · 大模型评测报告</h1><p>{html.escape(run['name'])}</p>
<p>数据集：{html.escape(run['dataset_name'])}　创建时间：{html.escape(run['created_at'])}　状态：{html.escape(run['status'])}</p></header>
<h2>模型总览</h2><section><table><thead><tr><th>模型</th><th>平均分 / 100</th><th>成功率</th><th>平均延迟</th><th>总 Token</th><th>估算成本</th></tr></thead><tbody>{summary_rows}</tbody></table></section>
<h2>逐条结果</h2><section><table><thead><tr><th>模型</th><th>分类</th><th>输入</th><th>回答 / 错误</th><th>总分</th><th>分项得分</th></tr></thead><tbody>{detail_rows}</tbody></table></section>
<footer>评分由衡鉴自动生成。相似度与关键词指标适合离线初筛，裁判评分可能包含主观偏差；重要结论建议结合人工复核。成本仅在配置模型单价后估算，以厂商账单为准。</footer>
</main></body></html>"""
