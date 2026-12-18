import csv
import html
import io
import json
import re
from collections import defaultdict
from typing import Any

from .db import from_json


METRIC_NAMES = {
    "similarity": "参考相似度",
    "keywords": "要点覆盖",
    "exact": "完全匹配",
    "benchmark": "Benchmark 专用评分",
    "llm_judge": "裁判评分",
    "gsm8k_numeric": "GSM8K 数值答案",
    "arc_choice": "ARC 选项准确率",
    "halu_eval_label": "HaluEval 幻觉标签",
    "ragbench_label": "RAGBench 相关性标签",
    "hotpot_exact": "HotpotQA Exact Match",
    "hotpot_f1": "HotpotQA unigram F1",
    "hotpot_zh_exact": "HotpotQA 中文 Exact Match",
    "hotpot_zh_f1": "HotpotQA 中文字符二元组 F1",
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
    detail_sections = []
    for index, row in enumerate(results, 1):
        metric_scores = html.escape(json.dumps(
            from_json(row["metric_scores"], {}), ensure_ascii=False, indent=2,
        ))
        error_box = (
            f"<div class='error-box'><strong>错误信息</strong><pre>{html.escape(str(row['error']))}</pre></div>"
            if row.get("error") else ""
        )
        judge_box = (
            f"<h4>裁判说明</h4><pre>{html.escape(str(row['judge_reason']))}</pre>"
            if row.get("judge_reason") else ""
        )
        detail_sections.append(f"""<section class="result-detail">
<h3>{index}. {html.escape(row['model_name'])} · {html.escape(row['category'])}</h3>
<p class="meta">状态：{html.escape(row['status'])}　总分：{_score(row['score'])}　延迟：{row['latency_ms']} ms<br>
Token：{row['prompt_tokens']} 输入 / {row['completion_tokens']} 输出　估算成本：¥{row['cost']:.6f}</p>
<h4>输入</h4><pre>{html.escape(row['input'] or '—')}</pre>
<h4>参考答案</h4><pre>{html.escape(row.get('reference') or '—')}</pre>
<h4>模型回答</h4><pre>{html.escape(row.get('output') or '—')}</pre>{error_box}
<h4>分项得分</h4><pre>{metric_scores}</pre>{judge_box}</section>""")
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>衡鉴评测报告 · {html.escape(run['name'])}</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC",sans-serif;margin:0;background:#f5f7fb;color:#182133;line-height:1.6}}
main{{max-width:1280px;margin:auto;padding:48px 28px}}header{{background:#172554;color:white;padding:36px;border-radius:20px;margin-bottom:24px}}
h1{{margin:0 0 8px;font-size:30px}}header p{{margin:4px 0;color:#cbd5e1}}h2{{margin-top:32px;font-size:20px}}h3{{margin-top:0}}h4{{margin:18px 0 7px}}
section{{background:white;border:1px solid #e5eaf2;border-radius:16px;padding:24px;margin:16px 0;overflow:auto}}
table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{padding:12px;border-bottom:1px solid #e8edf4;text-align:left;vertical-align:top}}
th{{color:#64748b;background:#f8fafc;white-space:nowrap}}pre{{white-space:pre-wrap;word-break:break-word;background:#f8fafc;padding:14px;border-radius:9px;margin:0}}
.meta{{color:#64748b;font-size:13px}}.error-box{{padding:14px 16px;background:#fff1f2;border:1px solid #fecdd3;border-radius:10px;color:#9f1239;margin-top:18px}}.error-box pre{{background:transparent;padding:8px 0 0}}
footer{{color:#64748b;font-size:12px;margin-top:24px}}@media print{{body{{background:white}}main{{padding:0}}}}
</style></head><body><main>
<header><h1>衡鉴 · 大模型评测报告</h1><p>{html.escape(run['name'])}</p>
<p>数据集：{html.escape(run['dataset_name'])}　创建时间：{html.escape(run['created_at'])}　状态：{html.escape(run['status'])}</p></header>
<h2>模型总览</h2><section><table><thead><tr><th>模型</th><th>平均分 / 100</th><th>成功率</th><th>平均延迟</th><th>总 Token</th><th>估算成本</th></tr></thead><tbody>{summary_rows}</tbody></table></section>
<h2>逐条测试详情</h2>{''.join(detail_sections)}
<footer>评分由衡鉴自动生成。相似度与关键词指标适合离线初筛，裁判评分可能包含主观偏差；重要结论建议结合人工复核。成本仅在配置模型单价后估算，以厂商账单为准。</footer>
</main></body></html>"""


def _md_inline(value: Any) -> str:
    if value is None or value == "":
        return "—"
    return html.escape(str(value), quote=False).replace("\r", " ").replace("\n", " ")


def _md_cell(value: Any) -> str:
    return _md_inline(value).replace("|", "\\|")


def _md_block(value: Any) -> str:
    text = str(value if value is not None and value != "" else "—")
    longest = max((len(match.group(0)) for match in re.finditer(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}text\n{text}\n{fence}"


def build_markdown_report(run: dict[str, Any], results: list[dict[str, Any]]) -> str:
    """生成适合归档、 diff 和文档平台直接粘贴的普通评测 Markdown 报告。"""
    summaries = summarize_results(results)
    config = from_json(run.get("config"), {})
    metrics = [METRIC_NAMES.get(key, key) for key in config.get("metrics", [])]
    lines = [
        "# 衡鉴 · 大模型评测报告", "",
        "## 任务信息", "",
        "| 项目 | 内容 |", "| --- | --- |",
        f"| 任务名称 | {_md_cell(run.get('name'))} |",
        f"| 任务 ID | {_md_cell(run.get('id'))} |",
        f"| 数据集 | {_md_cell(run.get('dataset_name'))} |",
        f"| 状态 | {_md_cell(run.get('status'))} |",
        f"| 创建时间 | {_md_cell(run.get('created_at'))} |",
        f"| 完成时间 | {_md_cell(run.get('completed_at'))} |",
        f"| 评分指标 | {_md_cell('、'.join(metrics))} |", "",
        "## 模型总览", "",
        "| 模型 | 平均分 / 100 | 成功率 | 平均延迟 | 总 Token | 估算成本（CNY） |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summaries:
        lines.append(
            f"| {_md_cell(row['model_name'])} | {_score(row['average_score'])} | "
            f"{row['success_rate']:.1f}% | {row['average_latency_ms']} ms | "
            f"{row['total_tokens']} | ¥{row['cost']:.4f} |"
        )
    lines.extend(["", "## 逐条结果", ""])
    for index, row in enumerate(results, 1):
        metric_scores = json.dumps(from_json(row["metric_scores"], {}), ensure_ascii=False, indent=2)
        lines.extend([
            f"### {index}. {_md_inline(row['model_name'])} · {_md_inline(row['category'])}", "",
            "| 项目 | 内容 |", "| --- | --- |",
            f"| 状态 | {_md_cell(row['status'])} |",
            f"| 总分 | {_score(row['score'])} |",
            f"| 延迟 | {row['latency_ms']} ms |",
            f"| Token | {row['prompt_tokens']} 输入 / {row['completion_tokens']} 输出 |",
            f"| 估算成本 | ¥{row['cost']:.6f} |", "",
            "#### 输入", "", _md_block(row["input"]), "",
            "#### 参考答案", "", _md_block(row.get("reference")), "",
            "#### 模型回答", "", _md_block(row.get("output")), "",
        ])
        if row.get("error"):
            lines.extend(["#### 错误信息", "", _md_block(row["error"]), ""])
        lines.extend(["#### 分项得分", "", _md_block(metric_scores), ""])
        if row.get("judge_reason"):
            lines.extend(["#### 裁判说明", "", _md_block(row["judge_reason"]), ""])
    lines.extend([
        "---", "",
        "> 评分由衡鉴自动生成。相似度与关键词指标适合离线初筛，裁判评分可能包含主观偏差；重要结论建议结合人工复核。成本以厂商账单为准。", "",
    ])
    return "\n".join(lines)


KVV_STATUS_NAMES = {
    "pending": "等待执行", "running": "执行中", "passed": "已通过",
    "failed": "未通过", "cancelled": "已取消", "interrupted": "已中断",
    "waiting_external": "等待外部凭证",
}
KVV_KIND_NAMES = {
    "preflight": "预检", "generation": "生成", "benchmark": "Benchmark",
    "external": "外部凭证",
}


def _kvv_score(value: Any) -> str:
    return "—" if value is None else f"{float(value):.4f}"


def _kvv_admission(report: dict[str, Any]) -> str:
    if report.get("admission_passed"):
        return "完整 KVV 已通过，允许当前模型配置参与普通评测"
    if report.get("mode") != "full":
        return "仅用于诊断，不构成完整准入，不解锁普通评测"
    return "完整 KVV 未通过，不解锁普通评测"


def build_kvv_markdown_report(report: dict[str, Any]) -> str:
    """生成 KVV 完整、快速或自定义检测的 Markdown 报告。"""
    snapshot = report.get("model_snapshot") or {}
    lines = [
        "# 衡鉴 · Kimi KVV 检测报告", "",
        "## 检测信息", "",
        "| 项目 | 内容 |", "| --- | --- |",
        f"| 模型 | {_md_cell(report.get('model_name'))} |",
        f"| 模型 ID | {_md_cell(snapshot.get('model'))} |",
        f"| 任务 ID | {_md_cell(report.get('id'))} |",
        f"| 检测模式 | {_md_cell(report.get('mode_name') or report.get('mode'))} |",
        f"| 模型系列 | {_md_cell(report.get('profile_name') or report.get('profile'))} |",
        f"| 检测状态 | {_md_cell(KVV_STATUS_NAMES.get(report.get('status'), report.get('status')))} |",
        f"| 准入结论 | {_md_cell(_kvv_admission(report))} |",
        f"| Thinking 协议 | {_md_cell(report.get('think_mode'))} |",
        f"| Token 参数 | {_md_cell(report.get('token_param'))} |",
        f"| KVV 提交 | {_md_cell(report.get('repository_commit'))} |",
        f"| 创建时间 | {_md_cell(report.get('created_at'))} |",
        f"| 开始时间 | {_md_cell(report.get('started_at'))} |",
        f"| 完成时间 | {_md_cell(report.get('completed_at'))} |", "",
        "## 执行统计", "",
        "| 已通过 | 未通过 | 已执行 | 总阶段 | 执行进度 |",
        "| ---: | ---: | ---: | ---: | ---: |",
        f"| {report.get('passed_stages', 0)} | {report.get('failed_stages', 0)} | "
        f"{report.get('completed_stages', 0)} | {report.get('total_stages', 0)} | "
        f"{float(report.get('progress', 0)):.1f}% |", "",
        f"**当前结果：** {_md_inline(report.get('current_stage'))}", "",
    ]
    if report.get("error"):
        lines.extend([f"**失败汇总：** {_md_inline(report['error'])}", ""])
    lines.extend([
        "## 阶段结果", "",
        "| # | 阶段 | 类型 | 状态 | 得分 | 阈值 | 完成时间 | 失败原因 |",
        "| ---: | --- | --- | --- | ---: | ---: | --- | --- |",
    ])
    for stage in report.get("stages", []):
        lines.append(
            f"| {stage.get('position', 0) + 1} | {_md_cell(stage.get('name'))} | "
            f"{_md_cell(KVV_KIND_NAMES.get(stage.get('kind'), stage.get('kind')))} | "
            f"{_md_cell(KVV_STATUS_NAMES.get(stage.get('status'), stage.get('status')))} | "
            f"{_kvv_score(stage.get('score'))} | {_kvv_score(stage.get('threshold'))} | "
            f"{_md_cell(stage.get('completed_at'))} | {_md_cell(stage.get('error'))} |"
        )
    lines.extend(["", "## 逐阶段测试详情", ""])
    for stage in report.get("stages", []):
        status_name = KVV_STATUS_NAMES.get(stage.get("status"), stage.get("status"))
        lines.extend([
            f"### {stage.get('position', 0) + 1}. {_md_inline(stage.get('name'))} · {_md_inline(status_name)}", "",
            "| 类型 | 得分 | 阈值 | 开始时间 | 完成时间 |", "| --- | ---: | ---: | --- | --- |",
            f"| {_md_cell(KVV_KIND_NAMES.get(stage.get('kind'), stage.get('kind')))} | "
            f"{_kvv_score(stage.get('score'))} | {_kvv_score(stage.get('threshold'))} | "
            f"{_md_cell(stage.get('started_at'))} | {_md_cell(stage.get('completed_at'))} |", "",
        ])
        if stage.get("error"):
            lines.extend(["#### 错误信息", "", _md_block(stage["error"]), ""])
        if stage.get("details"):
            lines.extend([
                "#### 结构化测试结果", "",
                _md_block(json.dumps(stage["details"], ensure_ascii=False, indent=2)), "",
            ])
        if stage.get("log_excerpt"):
            lines.extend(["#### 最近一次执行日志（脱敏摘要）", "", _md_block(stage["log_excerpt"]), ""])
        if not stage.get("details") and not stage.get("log_excerpt"):
            lines.extend(["_该阶段未记录额外结构化结果或日志摘要。_", ""])
    evidence = report.get("external_evidence") or {}
    if evidence:
        lines.extend([
            "## DeepSWE 外部凭证", "",
            "| 项目 | 内容 |", "| --- | --- |",
            f"| 来源 | {_md_cell(evidence.get('source'))} |",
            f"| 得分 | {_md_cell(evidence.get('score'))} |",
            f"| 报告 URL | {_md_cell(evidence.get('report_url'))} |",
            f"| SHA-256 | {_md_cell(evidence.get('report_sha256'))} |",
            f"| 独立核验 | {'是' if evidence.get('independently_verified') else '否'} |",
            f"| 提交时间 | {_md_cell(evidence.get('submitted_at'))} |",
            f"| 说明 | {_md_cell(evidence.get('notes'))} |", "",
        ])
    lines.extend([
        "", "---", "",
        "> 本报告不包含 API Key、模型端点、本机日志路径或完整执行命令。日志仅为最近一次执行的脱敏摘要，完整日志请在衡鉴平台中查看。DeepSWE 凭证由用户提交，除非明确标注，否则不代表衡鉴已独立核验。", "",
    ])
    return "\n".join(lines)


def build_kvv_html_report(report: dict[str, Any]) -> str:
    """生成可独立打开和打印的 KVV HTML 报告，不加载外部脚本或样式。"""
    snapshot = report.get("model_snapshot") or {}
    status = report.get("status") or ""
    status_name = KVV_STATUS_NAMES.get(status, status)
    info_rows = "".join(
        f"<tr><th>{html.escape(label)}</th><td>{html.escape(str(value if value not in (None, '') else '—'))}</td></tr>"
        for label, value in (
            ("模型", report.get("model_name")),
            ("模型 ID", snapshot.get("model")),
            ("任务 ID", report.get("id")),
            ("检测模式", report.get("mode_name") or report.get("mode")),
            ("模型系列", report.get("profile_name") or report.get("profile")),
            ("准入结论", _kvv_admission(report)),
            ("Thinking 协议", report.get("think_mode")),
            ("Token 参数", report.get("token_param")),
            ("KVV 提交", report.get("repository_commit")),
            ("创建时间", report.get("created_at")),
            ("开始时间", report.get("started_at")),
            ("完成时间", report.get("completed_at")),
        )
    )
    stage_rows = "".join(
        f"<tr><td>{stage.get('position', 0) + 1}</td>"
        f"<td><strong>{html.escape(str(stage.get('name') or '—'))}</strong>"
        f"<div class='sub'>{html.escape(str(stage.get('stage_key') or ''))}</div></td>"
        f"<td>{html.escape(KVV_KIND_NAMES.get(stage.get('kind'), str(stage.get('kind') or '—')))}</td>"
        f"<td><span class='status {html.escape(str(stage.get('status') or ''))}'>"
        f"{html.escape(KVV_STATUS_NAMES.get(stage.get('status'), str(stage.get('status') or '—')))}</span></td>"
        f"<td>{_kvv_score(stage.get('score'))}</td><td>{_kvv_score(stage.get('threshold'))}</td>"
        f"<td>{html.escape(str(stage.get('completed_at') or '—'))}</td>"
        f"<td class='error'>{html.escape(str(stage.get('error') or '—'))}</td></tr>"
        for stage in report.get("stages", [])
    )
    detail_sections = []
    for stage in report.get("stages", []):
        stage_status = stage.get("status") or ""
        status_name = KVV_STATUS_NAMES.get(stage_status, stage_status)
        error_box = (
            f"<div class='callout'><strong>错误信息</strong><pre>{html.escape(str(stage['error']))}</pre></div>"
            if stage.get("error") else ""
        )
        structured = (
            "<h4>结构化测试结果</h4>"
            f"<pre>{html.escape(json.dumps(stage['details'], ensure_ascii=False, indent=2))}</pre>"
            if stage.get("details") else ""
        )
        log_details = (
            f"<h4>最近一次执行日志（脱敏摘要）</h4><pre>{html.escape(stage['log_excerpt'])}</pre>"
            if stage.get("log_excerpt") else ""
        )
        empty = (
            "<p class='sub'>该阶段未记录额外结构化结果或日志摘要。</p>"
            if not stage.get("details") and not stage.get("log_excerpt") else ""
        )
        detail_sections.append(f"""<section class="stage-detail">
<h3>{stage.get('position', 0) + 1}. {html.escape(str(stage.get('name') or '阶段结果'))}
<span class="status {html.escape(str(stage_status))}">{html.escape(str(status_name))}</span></h3>
<p class="meta">类型：{html.escape(KVV_KIND_NAMES.get(stage.get('kind'), str(stage.get('kind') or '—')))}　
得分：{_kvv_score(stage.get('score'))}　阈值：{_kvv_score(stage.get('threshold'))}<br>
开始：{html.escape(str(stage.get('started_at') or '—'))}　完成：{html.escape(str(stage.get('completed_at') or '—'))}</p>
{error_box}{structured}{log_details}{empty}</section>""")
    detail_blocks = "".join(detail_sections)
    evidence = report.get("external_evidence") or {}
    evidence_rows = ""
    if evidence:
        evidence_rows = "<h2>DeepSWE 外部凭证</h2><section><table><tbody>" + "".join(
            f"<tr><th>{html.escape(label)}</th><td>{html.escape(str(value if value not in (None, '') else '—'))}</td></tr>"
            for label, value in (
                ("来源", evidence.get("source")), ("得分", evidence.get("score")),
                ("报告 URL", evidence.get("report_url")), ("SHA-256", evidence.get("report_sha256")),
                ("独立核验", "是" if evidence.get("independently_verified") else "否"),
                ("提交时间", evidence.get("submitted_at")), ("说明", evidence.get("notes")),
            )
        ) + "</tbody></table></section>"
    error_box = (
        f"<div class='callout'><strong>失败汇总：</strong>{html.escape(str(report['error']))}</div>"
        if report.get("error") else ""
    )
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>衡鉴 KVV 报告 · {html.escape(str(report.get('model_name') or report.get('id')))}</title>
<style>
:root{{--bg:#f5f7fb;--text:#182133;--muted:#64748b;--line:#e2e8f0;--danger:#b42335;--success:#047857}}
*{{box-sizing:border-box}}body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC",sans-serif;margin:0;background:var(--bg);color:var(--text);line-height:1.6}}
main{{max-width:1440px;margin:auto;padding:42px 26px}}header{{background:#172554;color:white;padding:32px;border-radius:18px;margin-bottom:20px}}
h1{{margin:0 0 8px;font-size:29px}}header p{{margin:5px 0;color:#cbd5e1}}h2{{margin:28px 0 12px;font-size:20px}}
section{{background:white;border:1px solid var(--line);border-radius:15px;padding:22px;margin:14px 0;overflow:auto}}
table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{padding:11px;border-bottom:1px solid #e8edf4;text-align:left;vertical-align:top}}
thead th{{color:var(--muted);background:#f8fafc;white-space:nowrap}}tbody th{{width:170px;color:var(--muted)}}.sub{{color:var(--muted);font-size:11px}}
.metrics{{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:12px;margin:16px 0}}.metric{{background:white;border:1px solid var(--line);border-radius:13px;padding:17px}}
.metric span{{display:block;color:var(--muted);font-size:12px}}.metric strong{{display:block;margin-top:5px;font-size:25px}}.status{{font-weight:650;white-space:nowrap}}
.status.passed{{color:var(--success)}}.status.failed{{color:var(--danger)}}.error{{color:var(--danger);min-width:150px}}.callout{{padding:15px 18px;background:#fff1f2;border:1px solid #fecdd3;border-radius:12px;color:#9f1239;margin:14px 0}}
h3{{margin-top:0}}h3 .status{{font-size:13px;margin-left:10px}}h4{{margin:18px 0 7px}}.meta{{color:var(--muted);font-size:13px}}pre{{white-space:pre-wrap;word-break:break-word;background:#f8fafc;padding:15px;border-radius:9px;margin:0}}.callout pre{{background:transparent;padding:8px 0 0}}.stage-detail{{overflow-wrap:anywhere}}
footer{{color:var(--muted);font-size:12px;margin-top:24px}}@media(max-width:800px){{.metrics{{grid-template-columns:repeat(2,minmax(0,1fr))}}main{{padding:20px 12px}}}}
@media print{{body{{background:white}}main{{padding:0}}.metric{{break-inside:avoid}}}}
</style></head><body><main>
<header><h1>衡鉴 · Kimi KVV 检测报告</h1><p>{html.escape(str(report.get('model_name') or '—'))} · {html.escape(str(report.get('mode_name') or report.get('mode') or '—'))}</p>
<p>任务：{html.escape(str(report.get('id') or '—'))}　状态：{html.escape(status_name)}</p><p>{html.escape(_kvv_admission(report))}</p></header>
<div class="metrics"><div class="metric"><span>已通过</span><strong>{report.get('passed_stages', 0)}</strong></div><div class="metric"><span>未通过</span><strong>{report.get('failed_stages', 0)}</strong></div>
<div class="metric"><span>已执行</span><strong>{report.get('completed_stages', 0)}</strong></div><div class="metric"><span>总阶段</span><strong>{report.get('total_stages', 0)}</strong></div>
<div class="metric"><span>执行进度</span><strong>{float(report.get('progress', 0)):.1f}%</strong></div></div>
<h2>检测信息</h2><section><table><tbody>{info_rows}</tbody></table></section>
<p><strong>当前结果：</strong>{html.escape(str(report.get('current_stage') or '—'))}</p>{error_box}
<h2>阶段结果</h2><section><table><thead><tr><th>#</th><th>阶段</th><th>类型</th><th>状态</th><th>得分</th><th>阈值</th><th>完成时间</th><th>失败原因</th></tr></thead><tbody>{stage_rows}</tbody></table></section>
<h2>逐阶段测试详情</h2>{detail_blocks}{evidence_rows}
<footer>本报告不包含 API Key、模型端点、本机日志路径或完整执行命令。日志仅为最近一次执行的脱敏摘要，完整日志请在衡鉴平台中查看。DeepSWE 凭证由用户提交，除非明确标注，否则不代表衡鉴已独立核验。</footer>
</main></body></html>"""
