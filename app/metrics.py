import json
import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from typing import Any


def normalize(text: str) -> str:
    text = text.casefold().strip()
    return "".join(
        char for char in text
        if not unicodedata.category(char).startswith(("P", "Z", "C"))
    )


def exact_match(output: str, reference: str) -> float:
    return 100.0 if normalize(output) == normalize(reference) else 0.0


def keyword_coverage(output: str, keywords: list[str]) -> float | None:
    if not keywords:
        return None
    normalized_output = normalize(output)
    hits = sum(1 for keyword in keywords if normalize(keyword) in normalized_output)
    return round(hits / len(keywords) * 100, 2)


def _ngrams(text: str, size: int = 2) -> Counter:
    value = normalize(text)
    if not value:
        return Counter()
    if len(value) < size:
        return Counter({value: 1})
    return Counter(value[index:index + size] for index in range(len(value) - size + 1))


def reference_similarity(output: str, reference: str) -> float | None:
    """字符二元组 F1 与编辑相似度的均值，适合无额外依赖的中文离线初筛。"""
    if not reference.strip():
        return None
    if not output.strip():
        return 0.0
    expected = _ngrams(reference)
    actual = _ngrams(output)
    overlap = sum((expected & actual).values())
    expected_count = sum(expected.values())
    actual_count = sum(actual.values())
    precision = overlap / actual_count if actual_count else 0
    recall = overlap / expected_count if expected_count else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    sequence = SequenceMatcher(None, normalize(reference), normalize(output)).ratio()
    return round((f1 * 0.65 + sequence * 0.35) * 100, 2)


def deterministic_scores(
    output: str,
    reference: str,
    keywords: list[str],
    selected: list[str],
) -> dict[str, float]:
    scores: dict[str, float] = {}
    if "similarity" in selected:
        score = reference_similarity(output, reference)
        if score is not None:
            scores["similarity"] = score
    if "keywords" in selected:
        score = keyword_coverage(output, keywords)
        if score is not None:
            scores["keywords"] = score
    if "exact" in selected and reference.strip():
        scores["exact"] = exact_match(output, reference)
    return scores


def combine_scores(scores: dict[str, float]) -> float | None:
    if not scores:
        return None
    return round(sum(scores.values()) / len(scores), 2)


def build_judge_prompt(item: dict[str, Any], output: str) -> str:
    keywords = item.get("expected_keywords", [])
    if isinstance(keywords, str):
        keywords = json.loads(keywords or "[]")
    return f"""你是严格、公正的中文大模型评测专家。请评价“候选回答”对用户输入的完成质量。
评分范围 0-100：正确性最重要，其次考虑相关性、完整性、表达清晰度与指令遵循。
不要因回答长短或模型品牌加分；如无参考答案，请依据用户输入自行判断。
只输出一个 JSON 对象，不要输出 Markdown：{{"score": 0到100的数字, "reason": "80字以内的评分理由"}}

[用户输入]
{item['input']}

[参考答案]
{item.get('reference') or '（未提供）'}

[期望要点]
{'、'.join(keywords) if keywords else '（未提供）'}

[候选回答]
{output}
"""


def parse_judge_response(content: str) -> tuple[float, str]:
    text = content.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise ValueError("裁判模型未返回有效 JSON") from None
        try:
            payload = json.loads(match.group(0))
        except json.JSONDecodeError:
            raise ValueError("裁判模型返回的 JSON 无法解析") from None
    score = float(payload["score"])
    if not 0 <= score <= 100:
        raise ValueError("裁判模型评分超出 0-100 范围")
    reason = str(payload.get("reason", "")).strip()[:500]
    return round(score, 2), reason
