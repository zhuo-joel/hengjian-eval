import pytest

from app.metrics import (
    combine_scores,
    deterministic_scores,
    exact_match,
    keyword_coverage,
    parse_judge_response,
    reference_similarity,
)


def test_exact_match_ignores_punctuation_and_whitespace():
    assert exact_match("周长是 38 厘米。", "周长是38厘米") == 100
    assert exact_match("答案不同", "周长是38厘米") == 0


def test_keyword_coverage_is_case_insensitive_and_deduplicated_by_input_schema():
    assert keyword_coverage("DeepSeek 支持 API 调用", ["deepseek", "api", "缺失"]) == pytest.approx(66.67, abs=0.01)
    assert keyword_coverage("任意回答", []) is None


def test_reference_similarity_rewards_relevant_answer():
    reference = "光合作用是植物利用光能，将二氧化碳和水转化为有机物并释放氧气的过程。"
    good = "植物通过光合作用利用光能，把二氧化碳和水转化成有机物，同时释放氧气。"
    bad = "今天天气晴朗，适合出门运动。"
    assert reference_similarity(good, reference) > reference_similarity(bad, reference)
    assert reference_similarity("回答", "") is None


def test_deterministic_metrics_skip_unavailable_references():
    scores = deterministic_scores("答案包含关键词", "", ["关键词"], ["similarity", "keywords", "exact"])
    assert scores == {"keywords": 100}
    assert combine_scores(scores) == 100
    assert combine_scores({}) is None


def test_parse_judge_json_and_code_fence():
    assert parse_judge_response('```json\n{"score": 91.2, "reason": "准确完整"}\n```') == (91.2, "准确完整")
    assert parse_judge_response('评价如下：{"score": 80, "reason": "基本正确"}') == (80, "基本正确")


def test_parse_judge_rejects_invalid_score():
    with pytest.raises(ValueError):
        parse_judge_response('{"score": 120, "reason": "越界"}')
    with pytest.raises(ValueError):
        parse_judge_response("无法评价")
