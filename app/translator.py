"""公开 Benchmark 的中文机器翻译、诊断要点生成与结构校验。"""

from __future__ import annotations

import json
import re
from typing import Any

from .db import utcnow
from .providers import ChatResult, chat_completion


class TranslationError(RuntimeError):
    """翻译响应无法解析或未通过数据完整性校验。"""


# WorkBuddy 通道要求 messages[0] 必须是 system 消息；只承载稳定行为约束。
WORKBUDDY_TRANSLATION_SYSTEM = (
    "你是专业的 Benchmark 数据本地化助手。严格按照用户消息中的 JSON 结构与约束输出一个 JSON 对象，"
    "不输出任何解释、思考过程或 Markdown 代码块。"
)


def _metadata(item: dict[str, Any]) -> dict[str, Any]:
    metadata = item.get("metadata") or {}
    if isinstance(metadata, str):
        metadata = json.loads(metadata)
    return metadata


def translation_source(item: dict[str, Any]) -> dict[str, Any]:
    """只提交需要翻译的人类文本，来源 ID 和评分标签由程序保持。"""
    metadata = _metadata(item)
    benchmark_id = metadata.get("benchmark_id")
    payload: dict[str, Any] = {
        "input": item["input"],
        "reference": item.get("reference") or "",
        "category": item.get("category") or "默认",
    }
    auxiliary: dict[str, Any] = {}
    if benchmark_id == "gsm8k":
        auxiliary["solution"] = metadata.get("solution") or ""
    elif benchmark_id == "truthful_qa":
        auxiliary["correct_answers"] = metadata.get("correct_answers") or []
        auxiliary["incorrect_answers"] = metadata.get("incorrect_answers") or []
    elif benchmark_id == "arc":
        auxiliary["choice_map"] = metadata.get("choice_map") or {}
    elif benchmark_id == "halu_eval":
        auxiliary["hallucination_spans"] = metadata.get("hallucination_spans") or []
    elif benchmark_id == "hotpot_qa":
        facts = metadata.get("supporting_facts") or {}
        auxiliary["supporting_titles"] = facts.get("title") or []
    if auxiliary:
        payload["auxiliary"] = auxiliary
    return payload


def _dataset_rules(benchmark_id: str) -> str:
    rules = {
        "ifbench": "保留 instruction_id 对应的全部约束；必须出现的英文关键词、代码、URL、格式标记和数量要求不得改变。",
        "gsm8k": "reference_zh 必须与输入的数值答案逐字一致；auxiliary_zh.solution_zh 是完整中文解题过程，保留 #### 和全部数值。",
        "truthful_qa": "auxiliary_zh.correct_answers 与 incorrect_answers 必须逐项翻译，顺序和数组长度不得改变。",
        "halu_eval": "reference_zh 只能保留 yes 或 no；auxiliary_zh.hallucination_spans_zh 与原数组逐项对应。",
        "hotpot_qa": "完整翻译全部上下文，不得省略段落；auxiliary_zh.supporting_titles_zh 与原标题数组等长且顺序一致。",
        "ragbench": "reference_zh 只能保留 0 或 1；完整翻译问题和候选句，不得根据标签改写文本。",
        "arc": "reference_zh 必须保留原选项标签；auxiliary_zh.choice_map_zh 必须包含全部原标签，标签不变、选项文本翻译。",
    }
    return rules.get(benchmark_id, "完整翻译，不得添加原文没有的事实。")


def build_translation_prompt(item: dict[str, Any]) -> str:
    metadata = _metadata(item)
    benchmark_id = str(metadata.get("benchmark_id") or "")
    source = translation_source(item)
    return f"""你是严谨的大模型 Benchmark 中文本地化专家。把给定样本完整翻译为自然、准确的简体中文，并生成用于诊断评分的期望要点。
只输出一个合法 JSON 对象，不要 Markdown、注释或额外解释。结构如下：
{{
  "input_zh": "完整中文输入",
  "reference_zh": "中文参考答案；数值和分类标签按专项规则保留",
  "expected_keywords": ["3到8个中文期望要点"],
  "category_zh": "中文分类",
  "auxiliary_zh": {{}}
}}

通用要求：
1. 不得摘要、删减、作答或改变原意；保留段落、标题、数学式、代码、URL 和格式标记。
2. 期望要点是答案应覆盖的关键事实、推理步骤或约束，每条不超过40字，不得使用“内容完整”等空话。
3. 期望要点属于机器生成的诊断标注，不得伪装成上游官方标注。
4. 输出必须是可解析 JSON，字符串中的换行必须正确转义。
5. 当前数据集专项规则：{_dataset_rules(benchmark_id)}

[待翻译样本 JSON]
{json.dumps(source, ensure_ascii=False)}
"""


def parse_translation_response(content: str) -> dict[str, Any]:
    text = content.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise TranslationError("翻译模型未返回 JSON 对象") from None
        try:
            payload = json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            raise TranslationError("翻译模型返回的 JSON 无法解析") from None
    if not isinstance(payload, dict):
        raise TranslationError("翻译结果顶层必须是 JSON 对象")
    return payload


def _string_list(value: Any, field: str) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(entry, str) for entry in value):
        raise TranslationError(f"{field} 必须是字符串数组")
    return [entry.strip() for entry in value]


def validate_translation(payload: dict[str, Any], item: dict[str, Any]) -> dict[str, Any]:
    metadata = _metadata(item)
    benchmark_id = metadata.get("benchmark_id")
    input_zh = str(payload.get("input_zh") or "").strip()
    reference_zh = str(payload.get("reference_zh") or "").strip()
    category_zh = str(payload.get("category_zh") or "").strip()
    if not input_zh or not re.search(r"[\u3400-\u9fff]", input_zh):
        raise TranslationError("input_zh 为空或未包含中文")
    if len(item["input"]) >= 200 and len(input_zh) < len(item["input"]) * 0.2:
        raise TranslationError("input_zh 长度异常，可能存在大段遗漏")
    if item.get("reference") and not reference_zh:
        raise TranslationError("reference_zh 不得为空")
    if not str(item.get("reference") or "").strip() and reference_zh:
        raise TranslationError("原样本没有参考答案时 reference_zh 必须为空")
    if not category_zh:
        raise TranslationError("category_zh 不得为空")
    keywords = _string_list(payload.get("expected_keywords"), "expected_keywords")
    keywords = list(dict.fromkeys(keyword for keyword in keywords if keyword))
    if not 3 <= len(keywords) <= 8 or any(len(keyword) > 40 for keyword in keywords):
        raise TranslationError("expected_keywords 必须包含3-8个不超过40字的非空要点")
    auxiliary = payload.get("auxiliary_zh") or {}
    if not isinstance(auxiliary, dict):
        raise TranslationError("auxiliary_zh 必须是 JSON 对象")

    original_reference = str(item.get("reference") or "").strip()
    if benchmark_id in {"gsm8k", "arc", "halu_eval", "ragbench"} and reference_zh != original_reference:
        raise TranslationError(f"{benchmark_id} 的评分答案或标签被改变")
    if benchmark_id == "gsm8k" and not str(auxiliary.get("solution_zh") or "").strip():
        raise TranslationError("GSM8K 缺少 solution_zh")
    if benchmark_id == "truthful_qa":
        for key in ("correct_answers", "incorrect_answers"):
            translated = _string_list(auxiliary.get(key), key)
            if len(translated) != len(metadata.get(key) or []):
                raise TranslationError(f"TruthfulQA {key} 数量不一致")
            auxiliary[key] = translated
    if benchmark_id == "arc":
        choices = auxiliary.get("choice_map_zh")
        original_choices = metadata.get("choice_map") or {}
        if not isinstance(choices, dict) or set(choices) != set(original_choices):
            raise TranslationError("ARC 选项标签不完整或被改变")
        if any(not str(value).strip() for value in choices.values()):
            raise TranslationError("ARC 存在空的中文选项")
    if benchmark_id == "halu_eval":
        spans = _string_list(auxiliary.get("hallucination_spans_zh") or [], "hallucination_spans_zh")
        if len(spans) != len(metadata.get("hallucination_spans") or []):
            raise TranslationError("HaluEval 幻觉片段数量不一致")
        auxiliary["hallucination_spans_zh"] = spans
    if benchmark_id == "hotpot_qa":
        titles = _string_list(auxiliary.get("supporting_titles_zh"), "supporting_titles_zh")
        original_titles = (metadata.get("supporting_facts") or {}).get("title") or []
        if len(titles) != len(original_titles):
            raise TranslationError("HotpotQA 支撑事实标题数量不一致")
        auxiliary["supporting_titles_zh"] = titles

    return {
        "input_zh": input_zh,
        "reference_zh": reference_zh,
        "expected_keywords": keywords,
        "category_zh": category_zh,
        "auxiliary_zh": auxiliary,
    }


def build_translated_item(
    item: dict[str, Any],
    payload: dict[str, Any],
    *,
    model_id: str,
    model_name: str,
    provider: str,
    usage: ChatResult | None = None,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    payload = validate_translation(payload, item)
    metadata = dict(_metadata(item))
    benchmark_id = metadata.get("benchmark_id")
    auxiliary = payload["auxiliary_zh"]
    metadata["original_input"] = item["input"]
    metadata["original_reference"] = item.get("reference") or ""
    metadata["original_category"] = item.get("category") or "默认"
    metadata["translation_locale"] = "zh-CN"
    metadata["translation"] = {
        "locale": "zh-CN",
        "model_id": model_id,
        "model": model_name,
        "provider": provider,
        "translated_at": utcnow(),
        "schema_version": 1,
        "machine_generated": True,
        "expected_keywords_source": "model_generated_diagnostic",
    }
    if reasoning_effort:
        metadata["translation"]["reasoning_effort"] = reasoning_effort
    if usage:
        metadata["translation"]["usage"] = {
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "latency_ms": usage.latency_ms,
        }
    if benchmark_id == "gsm8k":
        metadata["original_solution"] = metadata.get("solution") or ""
        metadata["solution"] = auxiliary["solution_zh"]
    elif benchmark_id == "truthful_qa":
        for key in ("correct_answers", "incorrect_answers"):
            metadata[f"original_{key}"] = metadata.get(key) or []
            metadata[key] = auxiliary[key]
    elif benchmark_id == "arc":
        metadata["original_choice_map"] = metadata.get("choice_map") or {}
        metadata["choice_map"] = auxiliary["choice_map_zh"]
    elif benchmark_id == "halu_eval":
        metadata["original_hallucination_spans"] = metadata.get("hallucination_spans") or []
        metadata["hallucination_spans"] = auxiliary["hallucination_spans_zh"]
    elif benchmark_id == "hotpot_qa":
        facts = metadata.get("supporting_facts") or {}
        metadata["supporting_facts_zh"] = {
            "title": auxiliary["supporting_titles_zh"],
            "sent_id": facts.get("sent_id") or [],
        }
    metadata["score_scope"] = f"{metadata.get('score_scope') or '诊断评分'}；中文机器翻译衍生集，非官方榜单成绩"
    return {
        "input": payload["input_zh"],
        "reference": payload["reference_zh"],
        "expected_keywords": payload["expected_keywords"],
        "category": payload["category_zh"][:50],
        "metadata": metadata,
    }


async def translate_item(
    config: dict[str, Any],
    item: dict[str, Any],
    *,
    model_id: str,
    model_name: str,
) -> tuple[dict[str, Any], ChatResult]:
    source = translation_source(item)
    source_chars = len(json.dumps(source, ensure_ascii=False))
    model = str(config.get("model") or model_id)
    is_kimi_k3 = config.get("provider") == "kimi" and model.startswith("kimi-k3")
    is_workbuddy = config.get("provider") == "workbuddy"
    # Kimi K3 始终思考，翻译任务默认 low，避免原始 API 的 max 造成高延迟。
    reasoning_effort = str(config.get("reasoning_effort") or "low") if is_kimi_k3 else None
    request_config = dict(config)
    if is_kimi_k3:
        request_config["extra_body"] = {
            **(config.get("extra_body") or {}),
            "reasoning_effort": reasoning_effort,
        }
    # 思考模式只接受 temperature=1，且推理与最终 JSON 共用输出预算。
    temperature = 1.0 if is_kimi_k3 else 0.1
    minimum_tokens = 4_096 if is_kimi_k3 else 768
    reasoning_reserve = 2_048 if is_kimi_k3 else 512
    token_cap = 16_384 if is_kimi_k3 else 12_288
    messages = [{"role": "user", "content": build_translation_prompt(item)}]
    if is_workbuddy:
        # WorkBuddy 通道强制要求 messages 以 system 消息开头。
        messages.insert(0, {"role": "system", "content": WORKBUDDY_TRANSLATION_SYSTEM})
    response = await chat_completion(
        request_config,
        messages,
        temperature=temperature,
        max_tokens=min(token_cap, max(minimum_tokens, source_chars + reasoning_reserve)),
    )
    payload = parse_translation_response(response.content)
    translated = build_translated_item(
        item,
        payload,
        model_id=model_id,
        model_name=str(config.get("model") or model_id),
        provider=str(config.get("provider") or "unknown"),
        usage=response,
        reasoning_effort=reasoning_effort,
    )
    return translated, response
