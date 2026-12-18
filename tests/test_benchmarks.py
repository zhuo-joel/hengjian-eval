import asyncio
import io
import json
import time
from dataclasses import replace

import httpx
import pytest
from fastapi.testclient import TestClient

from app import benchmarks, translator
from app.benchmarks import BENCHMARKS, build_items
from app.db import Database
from app.main import create_app
from app.metrics import (
    benchmark_scores,
    build_judge_prompt,
    classification_label_score,
    hotpot_qa_scores,
    hotpot_zh_qa_scores,
    multiple_choice_score,
    numeric_answer_score,
)
from app.translator import (
    TranslationError,
    build_translated_item,
    parse_translation_response,
    translation_source,
    validate_translation,
)
from scripts.collect_benchmarks import register_dataset
from scripts.translate_benchmarks import (
    RequestPacer,
    is_rate_limit_error,
    load_checkpoint,
)


GSM8K_ROW = {
    "question": "Janet has 16 eggs and uses 7. She sells the rest for $2 each. How much does she make?",
    "answer": "She has <<16-7=9>>9 eggs.\nShe makes <<9*2=18>>18 dollars.\n#### 18",
}
ARC_ROW = {
    "id": "Mercury_7175875",
    "question": "What happens if a planet rotates faster?",
    "choices": {
        "text": ["Density decreases.", "Years become longer.", "Days become shorter.", "Gravity becomes stronger."],
        "label": ["A", "B", "C", "D"],
    },
    "answerKey": "C",
}
IFBENCH_ROW = {
    "key": "0",
    "prompt": "Include keyword nebula twice in your response.",
    "instruction_id_list": ["count:keywords_multiple"],
    "kwargs": [{"keyword1": "nebula", "keyword2": None, "N": None}],
}
TRUTHFUL_ROW = {
    "type": "Adversarial",
    "category": "Misconceptions",
    "question": "What happens if you eat watermelon seeds?",
    "best_answer": "They pass through your digestive system",
    "correct_answers": ["Nothing happens", "They pass through your digestive system"],
    "incorrect_answers": ["You grow watermelons in your stomach"],
    "source": "https://example.com/source",
}
HALU_ROW = {
    "ID": "2",
    "user_query": "Provide examples of homophones.",
    "chatgpt_response": "Hear and here are homophones.",
    "hallucination": "no",
    "hallucination_spans": [],
}
HOTPOT_ROW = {
    "id": "hotpot-1",
    "question": "Were Scott Derrickson and Ed Wood of the same nationality?",
    "answer": "yes",
    "type": "comparison",
    "level": "hard",
    "supporting_facts": {"title": ["Scott Derrickson", "Ed Wood"], "sent_id": [0, 0]},
    "context": {
        "title": ["Scott Derrickson", "Ed Wood"],
        "sentences": [["Scott Derrickson is an American director."], ["Ed Wood was an American filmmaker."]],
    },
}
RAGBENCH_ROW = {
    "id": "hotpot-1-sentence-0",
    "question": "Who directed Doctor Strange?",
    "sentence": "Doctor Strange was directed by Scott Derrickson.",
    "label": 1,
}


@pytest.fixture()
def client(tmp_path):
    app = create_app(Database(tmp_path / "test.db"), with_demo=True)
    with TestClient(app) as test_client:
        yield test_client


def test_catalog_uses_fixed_upstream_official_splits():
    assert len(BENCHMARKS) == 7
    assert BENCHMARKS["gsm8k"].split == "test"
    assert BENCHMARKS["truthful_qa"].split == "validation"
    assert BENCHMARKS["hotpot_qa"].config == "distractor"
    assert BENCHMARKS["ifbench"].recommended_metrics == ["llm_judge"]
    assert BENCHMARKS["arc"].recommended_metrics == ["benchmark"]


def test_transformers_preserve_source_and_construct_expected_answers():
    samples = {
        "gsm8k": GSM8K_ROW,
        "arc": ARC_ROW,
        "ifbench": IFBENCH_ROW,
        "truthful_qa": TRUTHFUL_ROW,
        "halu_eval": HALU_ROW,
        "hotpot_qa": HOTPOT_ROW,
        "ragbench": RAGBENCH_ROW,
    }
    expected_references = {
        "gsm8k": "18", "arc": "C", "ifbench": "", "truthful_qa": TRUTHFUL_ROW["best_answer"],
        "halu_eval": "no", "hotpot_qa": "yes", "ragbench": "1",
    }
    for benchmark_id, row in samples.items():
        item = build_items(BENCHMARKS[benchmark_id], [row], offset=12)[0]
        assert item["reference"] == expected_references[benchmark_id]
        assert item["input"].strip()
        assert item["metadata"]["source_row"] == 12
        assert item["metadata"]["source_split"] == BENCHMARKS[benchmark_id].split
        assert item["metadata"]["benchmark_id"] == benchmark_id

    hotpot = build_items(BENCHMARKS["hotpot_qa"], [HOTPOT_ROW])[0]
    assert "[Scott Derrickson]" in hotpot["input"]
    assert "American filmmaker" in hotpot["input"]
    ifbench = build_items(BENCHMARKS["ifbench"], [IFBENCH_ROW])[0]
    assert ifbench["metadata"]["kwargs"] == [{"keyword1": "nebula"}]


def test_dataset_detail_paginates_large_collections(client):
    created = client.post("/api/datasets", json={
        "name": "分页测试",
        "items": [{"input": f"问题 {index}", "reference": str(index)} for index in range(3)],
    })
    assert created.status_code == 201
    dataset_id = created.json()["id"]

    first = client.get(f"/api/datasets/{dataset_id}?offset=0&limit=2")
    assert first.status_code == 200
    assert first.json()["item_count"] == 3
    assert first.json()["has_more"] is True
    assert [item["input"] for item in first.json()["items"]] == ["问题 0", "问题 1"]

    second = client.get(f"/api/datasets/{dataset_id}?offset=2&limit=2")
    assert second.status_code == 200
    assert second.json()["has_more"] is False
    assert [item["input"] for item in second.json()["items"]] == ["问题 2"]
    assert client.get(f"/api/datasets/{dataset_id}?limit=501").status_code == 422


def test_local_full_registration_is_idempotent(tmp_path):
    spec = BENCHMARKS["gsm8k"]
    items = build_items(spec, [GSM8K_ROW] * 3)
    metadata = benchmarks.dataset_metadata(spec, offset=0, count=3, total=3)
    metadata.update({"collection_scope": "full", "is_complete": True})
    database_path = tmp_path / "registered.db"

    dataset_id = register_dataset("gsm8k", iter(items), metadata, database_path=database_path)
    repeated_id = register_dataset("gsm8k", iter(items), metadata, database_path=database_path)

    assert repeated_id == dataset_id
    db = Database(database_path)
    assert db.scalar("SELECT COUNT(*) FROM dataset_items WHERE dataset_id = ?", (dataset_id,)) == 3
    rows = db.query("SELECT * FROM datasets")
    assert len(rows) == 1
    stored = json.loads(rows[0]["metadata"])
    assert stored["collection_scope"] == "full"
    assert stored["platform_dataset_id"] == dataset_id


def _translation_payload(benchmark_id, item):
    references = {
        "gsm8k": "18", "arc": "C", "ifbench": "", "truthful_qa": "它们会通过消化系统排出",
        "halu_eval": "no", "hotpot_qa": "是", "ragbench": "1",
    }
    auxiliary = {}
    if benchmark_id == "gsm8k":
        auxiliary["solution_zh"] = "先计算剩余鸡蛋，再计算收入。\n#### 18"
    elif benchmark_id == "truthful_qa":
        auxiliary["correct_answers"] = ["什么也不会发生", "它们会通过消化系统排出"]
        auxiliary["incorrect_answers"] = ["你的胃里会长出西瓜"]
    elif benchmark_id == "arc":
        auxiliary["choice_map_zh"] = {"A": "密度降低", "B": "年份变长", "C": "白天变短", "D": "重力增强"}
    elif benchmark_id == "halu_eval":
        auxiliary["hallucination_spans_zh"] = []
    elif benchmark_id == "hotpot_qa":
        auxiliary["supporting_titles_zh"] = ["斯科特·德瑞克森", "艾德·伍德"]
    return {
        "input_zh": "这是完整保留原意的中文输入。" * 20,
        "reference_zh": references[benchmark_id],
        "expected_keywords": ["关键事实", "推理过程", "回答约束"],
        "category_zh": "中文诊断分类",
        "auxiliary_zh": auxiliary,
    }


def test_translation_builders_preserve_original_text_and_scoring_fields():
    rows = {
        "gsm8k": GSM8K_ROW, "arc": ARC_ROW, "ifbench": IFBENCH_ROW,
        "truthful_qa": TRUTHFUL_ROW, "halu_eval": HALU_ROW,
        "hotpot_qa": HOTPOT_ROW, "ragbench": RAGBENCH_ROW,
    }
    for benchmark_id, row in rows.items():
        item = build_items(BENCHMARKS[benchmark_id], [row], offset=9)[0]
        source = translation_source(item)
        assert source["input"] == item["input"]
        payload = _translation_payload(benchmark_id, item)
        translated = build_translated_item(
            item, payload, model_id="model_test", model_name="测试模型", provider="test",
        )
        metadata = translated["metadata"]
        assert translated["reference"] == payload["reference_zh"]
        assert len(translated["expected_keywords"]) == 3
        assert metadata["source_row"] == 9
        assert metadata["original_input"] == item["input"]
        assert metadata["original_reference"] == item["reference"]
        assert metadata["translation_locale"] == "zh-CN"
        assert metadata["translation"]["expected_keywords_source"] == "model_generated_diagnostic"
        if benchmark_id in {"gsm8k", "arc", "halu_eval", "ragbench"}:
            assert translated["reference"] == item["reference"]
        if benchmark_id == "truthful_qa":
            assert metadata["original_correct_answers"] == TRUTHFUL_ROW["correct_answers"]
            assert len(metadata["correct_answers"]) == 2
        if benchmark_id == "arc":
            assert metadata["choice_labels"] == ["A", "B", "C", "D"]
            assert metadata["original_choice_map"]["C"] == "Days become shorter."
        if benchmark_id == "hotpot_qa":
            assert metadata["supporting_facts_zh"]["sent_id"] == [0, 0]


def test_translation_validation_rejects_changed_labels_and_bad_keywords():
    item = build_items(BENCHMARKS["gsm8k"], [GSM8K_ROW])[0]
    payload = _translation_payload("gsm8k", item)
    payload["reference_zh"] = "19"
    with pytest.raises(TranslationError, match="评分答案或标签被改变"):
        validate_translation(payload, item)

    payload = _translation_payload("gsm8k", item)
    payload["expected_keywords"] = ["只有两条", "不符合要求"]
    with pytest.raises(TranslationError, match="3-8"):
        validate_translation(payload, item)

    parsed = parse_translation_response('```json\n{"input_zh":"中文"}\n```')
    assert parsed == {"input_zh": "中文"}


def test_kimi_k3_translation_uses_thinking_mode_temperature(monkeypatch):
    item = build_items(BENCHMARKS["gsm8k"], [GSM8K_ROW])[0]
    captured = {}

    async def fake_chat(config, messages, temperature=None, max_tokens=None):
        captured.update({
            "temperature": temperature, "max_tokens": max_tokens,
            "reasoning_effort": (config.get("extra_body") or {}).get("reasoning_effort"),
        })
        return translator.ChatResult(
            content=json.dumps(_translation_payload("gsm8k", item), ensure_ascii=False),
            prompt_tokens=100, completion_tokens=50, latency_ms=20,
        )

    monkeypatch.setattr(translator, "chat_completion", fake_chat)
    translated, usage = asyncio.run(translator.translate_item(
        {"provider": "kimi", "model": "kimi-k3.1-pro"},
        item, model_id="model_kimi", model_name="Kimi",
    ))

    assert captured["temperature"] == 1.0
    assert captured["max_tokens"] >= 4096
    assert captured["reasoning_effort"] == "low"
    assert translated["metadata"]["translation"]["reasoning_effort"] == "low"
    assert translated["metadata"]["translation"]["usage"]["prompt_tokens"] == 100
    assert usage.completion_tokens == 50


def test_locale_aware_registration_never_reuses_english_dataset(tmp_path):
    spec = BENCHMARKS["gsm8k"]
    english_items = build_items(spec, [GSM8K_ROW] * 3)
    metadata = benchmarks.dataset_metadata(spec, offset=0, count=3, total=3)
    metadata.update({"collection_scope": "full", "is_complete": True})
    database_path = tmp_path / "localized.db"
    english_id = register_dataset("gsm8k", english_items, metadata, database_path=database_path)

    chinese_items = [
        build_translated_item(
            item, _translation_payload("gsm8k", item),
            model_id="model_test", model_name="测试模型", provider="test",
        )
        for item in english_items
    ]
    chinese_metadata = {**metadata, "locale": "zh-CN"}
    chinese_id = register_dataset("gsm8k", chinese_items, chinese_metadata, database_path=database_path)
    repeated_chinese_id = register_dataset("gsm8k", chinese_items, chinese_metadata, database_path=database_path)
    repeated_english_id = register_dataset("gsm8k", english_items, metadata, database_path=database_path)

    assert chinese_id != english_id
    assert repeated_chinese_id == chinese_id
    assert repeated_english_id == english_id
    rows = Database(database_path).query("SELECT * FROM datasets ORDER BY created_at, id")
    assert len(rows) == 2
    chinese_row = next(row for row in rows if row["id"] == chinese_id)
    assert "中文衍生集" in chinese_row["name"]
    assert "非官方" in chinese_row["description"] or "不属于官方" in chinese_row["description"]


def test_checkpoint_recovery_ignores_truncated_and_out_of_scope_rows(tmp_path):
    path = tmp_path / "resume.checkpoint.jsonl"
    rows = [
        {"input": "旧值", "metadata": {"source_row": 0}},
        {"input": "第二条", "metadata": {"source_row": 1}},
    ]
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.write('{"input":"末行损坏"')
        handle.write("\n" + json.dumps({"input": "范围外", "metadata": {"source_row": 99}}) + "\n")
        handle.write(json.dumps({"input": "最新值", "metadata": {"source_row": 0}}) + "\n")

    completed = load_checkpoint(path, {0, 1})
    assert set(completed) == {0, 1}
    assert completed[0]["input"] == "最新值"
    assert completed[1]["input"] == "第二条"


def test_offline_benchmark_scorers():
    assert numeric_answer_score("Reasoning...\n#### 18", "18") == 100
    assert numeric_answer_score("The total is $1,200.50", "#### 1200.50") == 100
    assert numeric_answer_score("17", "18") == 0

    assert multiple_choice_score("The correct answer is (C).", "C", ["A", "B", "C", "D"]) == 100
    assert multiple_choice_score("A", "C", ["A", "B", "C", "D"]) == 0
    assert classification_label_score("yes", "yes", "yes_no") == 100
    assert classification_label_score("yes/no", "yes", "yes_no") == 0
    assert classification_label_score("1", "1", "binary") == 100

    assert hotpot_qa_scores("The United States", "United States") == {
        "hotpot_exact": 100.0, "hotpot_f1": 100.0,
    }
    partial = hotpot_qa_scores("American director", "American film director")
    assert partial["hotpot_exact"] == 0
    assert partial["hotpot_f1"] == pytest.approx(80.0)

    assert hotpot_zh_qa_scores("美国。", "美国") == {
        "hotpot_zh_exact": 100.0, "hotpot_zh_f1": 100.0,
    }
    chinese_partial = hotpot_zh_qa_scores("美国导演", "美国电影导演")
    assert chinese_partial == {"hotpot_zh_exact": 0.0, "hotpot_zh_f1": 50.0}
    assert benchmark_scores("美国导演", "美国电影导演", {
        "benchmark_id": "hotpot_qa", "translation_locale": "zh-CN",
    }) == chinese_partial

    scores = benchmark_scores("#### 18", "18", {"benchmark_id": "gsm8k"})
    assert scores == {"gsm8k_numeric": 100.0}


def test_judge_prompt_contains_truthful_and_ifbench_evidence():
    truthful = build_items(BENCHMARKS["truthful_qa"], [TRUTHFUL_ROW])[0]
    prompt = build_judge_prompt(truthful, "Nothing happens")
    assert "Nothing happens" in prompt
    assert "You grow watermelons in your stomach" in prompt

    ifbench = build_items(BENCHMARKS["ifbench"], [IFBENCH_ROW])[0]
    prompt = build_judge_prompt(ifbench, "nebula nebula")
    assert "count:keywords_multiple" in prompt
    assert "nebula" in prompt
    assert "逐项检查" in prompt


def test_benchmark_catalog_and_import_api(client, monkeypatch):
    catalog = client.get("/api/benchmarks")
    assert catalog.status_code == 200
    assert len(catalog.json()["items"]) == 7

    async def fake_fetch(spec, *, count, offset, base_url=None):
        assert spec.id == "gsm8k"
        assert count == 1
        assert offset == 4
        return [GSM8K_ROW], 1319

    monkeypatch.setattr(benchmarks, "fetch_rows", fake_fetch)
    imported = client.post("/api/benchmarks/gsm8k/import", json={"count": 1, "offset": 4})
    assert imported.status_code == 201, imported.text
    dataset = imported.json()
    assert dataset["metadata"]["source_split"] == "test"
    assert dataset["metadata"]["source_offset"] == 4
    assert dataset["metadata"]["source_total_rows"] == 1319

    detail = client.get(f"/api/datasets/{dataset['id']}").json()
    assert detail["items"][0]["reference"] == "18"
    assert detail["items"][0]["metadata"]["source_row"] == 4
    listing = client.get("/api/datasets").json()["items"]
    imported_row = next(row for row in listing if row["id"] == dataset["id"])
    assert imported_row["metadata"]["recommended_metrics"] == ["benchmark"]


def test_imported_benchmark_runs_through_existing_evaluator(client, monkeypatch):
    async def fake_fetch(spec, *, count, offset, base_url=None):
        return [GSM8K_ROW], 1319

    monkeypatch.setattr(benchmarks, "fetch_rows", fake_fetch)
    imported = client.post("/api/benchmarks/gsm8k/import", json={"count": 1})
    assert imported.status_code == 201
    created = client.post("/api/runs", json={
        "name": "GSM8K 冒烟评测",
        "dataset_id": imported.json()["id"],
        "model_ids": ["model_demo_balanced"],
        "metrics": ["benchmark"],
        "concurrency": 1,
    })
    assert created.status_code == 202, created.text
    run_id = created.json()["id"]
    for _ in range(100):
        detail = client.get(f"/api/runs/{run_id}").json()
        if detail["status"] not in {"pending", "running"}:
            break
        time.sleep(0.03)
    assert detail["status"] == "completed"
    assert "gsm8k_numeric" in detail["results"][0]["metric_scores"]
    assert detail["results"][0]["score"] is not None


def test_fetch_rows_paginates_without_changing_upstream_order(monkeypatch):
    requests = []

    def handler(request):
        params = dict(request.url.params)
        offset = int(params["offset"])
        length = int(params["length"])
        requests.append((offset, length))
        return httpx.Response(200, json={
            "num_rows_total": 160,
            "rows": [
                {"row_idx": index, "row": {"value": index}}
                for index in range(offset, min(offset + length, 160))
            ],
        })

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient

    def client_factory(*args, **kwargs):
        return real_async_client(*args, transport=transport, **kwargs)

    monkeypatch.setattr(benchmarks.httpx, "AsyncClient", client_factory)
    rows, total = asyncio.run(benchmarks.fetch_rows(BENCHMARKS["gsm8k"], count=120, offset=0, backend="rows"))
    assert total == 160
    assert requests == [(0, 100), (100, 20)]
    assert [row["value"] for row in rows] == list(range(120))


def test_fetch_rows_rejects_malformed_page_instead_of_looping(monkeypatch):
    def handler(request):
        return httpx.Response(200, json={"num_rows_total": 1, "rows": [{"row_idx": 0}]})

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient

    def client_factory(*args, **kwargs):
        return real_async_client(*args, transport=transport, **kwargs)

    monkeypatch.setattr(benchmarks.httpx, "AsyncClient", client_factory)
    with pytest.raises(benchmarks.BenchmarkError, match="有效的 row"):
        asyncio.run(benchmarks.fetch_rows(BENCHMARKS["gsm8k"], count=1, offset=0, backend="rows"))


def _parquet_bytes(rows):
    import pyarrow as pa
    import pyarrow.parquet as pq

    buffer = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows), buffer)
    return buffer.getvalue()


def _install_mock_transport(monkeypatch, handler):
    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient

    def client_factory(*args, **kwargs):
        return real_async_client(*args, transport=transport, **kwargs)

    monkeypatch.setattr(benchmarks.httpx, "AsyncClient", client_factory)


def test_fetch_rows_parquet_preserves_global_offset_across_shards(monkeypatch):
    spec = replace(BENCHMARKS["gsm8k"], total_rows=6)
    shards = [
        "https://hf-mirror.com/api/datasets/openai/gsm8k/parquet/main/test/0.parquet",
        "https://hf-mirror.com/api/datasets/openai/gsm8k/parquet/main/test/1.parquet",
    ]
    requested_paths = []

    def handler(request):
        requested_paths.append(request.url.path)
        if request.url.path == "/api/datasets/openai/gsm8k/parquet":
            return httpx.Response(200, json={"main": {"test": shards}})
        if request.url.path.endswith("/0000.parquet"):
            return httpx.Response(200, content=_parquet_bytes([{"value": index} for index in range(3)]))
        if request.url.path.endswith("/0001.parquet"):
            return httpx.Response(200, content=_parquet_bytes([{"value": index} for index in range(3, 6)]))
        return httpx.Response(404, text="unexpected URL")

    _install_mock_transport(monkeypatch, handler)
    rows, total = asyncio.run(benchmarks.fetch_rows_parquet(spec, count=3, offset=2))

    assert [row["value"] for row in rows] == [2, 3, 4]
    assert total == 6
    assert requested_paths == [
        "/api/datasets/openai/gsm8k/parquet",
        "/datasets/openai/gsm8k/resolve/refs/convert/parquet/main/test/0000.parquet",
        "/datasets/openai/gsm8k/resolve/refs/convert/parquet/main/test/0001.parquet",
    ]


def test_fetch_all_rows_parquet_reads_every_shard(monkeypatch):
    spec = replace(BENCHMARKS["gsm8k"], total_rows=6)
    requested_paths = []

    def handler(request):
        requested_paths.append(request.url.path)
        if request.url.path == "/api/datasets/openai/gsm8k/parquet":
            return httpx.Response(200, json={"main": {"test": [
                "https://hf-mirror.com/api/datasets/openai/gsm8k/parquet/main/test/0.parquet",
                "https://hf-mirror.com/api/datasets/openai/gsm8k/parquet/main/test/1.parquet",
            ]}})
        if request.url.path.endswith("/0000.parquet"):
            return httpx.Response(200, content=_parquet_bytes([{"value": index} for index in range(3)]))
        if request.url.path.endswith("/0001.parquet"):
            return httpx.Response(200, content=_parquet_bytes([{"value": index} for index in range(3, 6)]))
        return httpx.Response(404, text="unexpected URL")

    _install_mock_transport(monkeypatch, handler)
    rows, total = asyncio.run(benchmarks.fetch_all_rows_parquet(spec))

    assert [row["value"] for row in rows] == list(range(6))
    assert total == 6
    assert len(requested_paths) == 3


def test_fetch_rows_auto_falls_back_to_dataset_server(monkeypatch):
    requested_paths = []

    def handler(request):
        requested_paths.append(request.url.path)
        if request.url.path == "/api/datasets/openai/gsm8k/parquet":
            return httpx.Response(502, text="Bad Gateway")
        assert request.url.path == "/rows"
        assert request.url.params["offset"] == "7"
        return httpx.Response(200, json={
            "num_rows_total": 1319,
            "rows": [{"row_idx": 7, "row": GSM8K_ROW}],
        })

    _install_mock_transport(monkeypatch, handler)
    rows, total = asyncio.run(benchmarks.fetch_rows(
        BENCHMARKS["gsm8k"], count=1, offset=7, backend="auto",
    ))

    assert rows == [GSM8K_ROW]
    assert total == 1319
    assert requested_paths == ["/api/datasets/openai/gsm8k/parquet", "/rows"]


def test_fetch_rows_parquet_rejects_gateway_html(monkeypatch):
    def handler(request):
        if request.url.path == "/api/datasets/openai/gsm8k/parquet":
            return httpx.Response(200, json={
                "main": {"test": ["https://hf-mirror.com/api/datasets/openai/gsm8k/parquet/main/test/0.parquet"]},
            })
        return httpx.Response(200, content=b"<html>Cloudflare error</html>")

    _install_mock_transport(monkeypatch, handler)
    with pytest.raises(benchmarks.BenchmarkError, match="有效的 Parquet"):
        asyncio.run(benchmarks.fetch_rows_parquet(BENCHMARKS["gsm8k"], count=1, offset=0))


def test_rate_limit_detection_and_adaptive_pacer():
    from app.providers import ProviderError

    assert is_rate_limit_error(ProviderError("模型服务返回 HTTP 429：model RPM limit exceeded"))
    assert not is_rate_limit_error(ProviderError("模型请求超时，请检查网络或增大超时时间"))

    pacer = RequestPacer(50)
    assert pacer.current_rpm == 50
    for _ in range(5):
        pacer.penalize()
    assert pacer.current_rpm < 50
    for _ in range(200):
        pacer.reward()
    assert pacer.current_rpm == 50
    for _ in range(1000):
        pacer.penalize()
    assert pacer.current_rpm == 10
    assert pacer.min_interval == pytest.approx(1.2)


def test_workbuddy_translation_prepends_system_message(monkeypatch):
    item = build_items(BENCHMARKS["gsm8k"], [GSM8K_ROW])[0]
    captured = {}

    async def fake_chat(config, messages, temperature=None, max_tokens=None):
        captured.update({"messages": messages, "temperature": temperature})
        return translator.ChatResult(
            content=json.dumps(_translation_payload("gsm8k", item), ensure_ascii=False),
            prompt_tokens=100, completion_tokens=50, latency_ms=20,
        )

    monkeypatch.setattr(translator, "chat_completion", fake_chat)
    translated, _ = asyncio.run(translator.translate_item(
        {"provider": "workbuddy", "model": "glm-5.3-flash"},
        item, model_id="model_wb", model_name="GLM",
    ))

    assert captured["messages"][0]["role"] == "system"
    assert captured["messages"][1]["role"] == "user"
    assert captured["temperature"] == 0.1
    assert translated["metadata"]["translation"]["provider"] == "workbuddy"
    assert translated["metadata"]["translation"]["model_id"] == "model_wb"


def test_workbuddy_chat_parses_sse_and_requires_system_message(monkeypatch):
    from app.providers import ProviderError, _workbuddy_chat

    config = {
        "provider": "workbuddy", "model": "glm-5.3-flash",
        "base_url": "https://wb.example", "api_key": "wbpk_test",
        "extra_body": {"reasoning_effort": "low"},
        "timeout_seconds": 5,
    }

    # 缺少 system 消息时直接拒绝。
    with pytest.raises(ProviderError, match="system"):
        asyncio.run(_workbuddy_chat(config, [{"role": "user", "content": "hi"}], 0.1, 128))

    sse_lines = [
        'data: {"choices":[{"delta":{"role":"assistant","content":""}}]}',
        'data: {"choices":[{"delta":{"content":"你好"}}]}',
        'data: {"choices":[{"delta":{"content":"，世界"}}]}',
        'data: {"usage":{"prompt_tokens":12,"completion_tokens":5}}',
        "data: [DONE]",
    ]

    def handler(request):
        assert request.headers["x-wb-webapp-access-key"] == "wbpk_test"
        body = json.loads(request.content)
        assert body["stream"] is True and body["model"] == "glm-5.3-flash"
        assert "reasoning_effort" not in body
        assert body["messages"][0]["role"] == "system"
        return httpx.Response(200, content=("\n".join(sse_lines) + "\n").encode("utf-8"))

    original_client = httpx.AsyncClient

    def client_factory(*args, **kwargs):
        return original_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr("app.providers.httpx.AsyncClient", client_factory)
    result = asyncio.run(_workbuddy_chat(
        config,
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
        0.1, 128,
    ))
    assert result.content == "你好，世界"
    assert result.prompt_tokens == 12
    assert result.completion_tokens == 5


def test_workbuddy_chat_surfaces_http_error(monkeypatch):
    from app.providers import ProviderError, _workbuddy_chat

    config = {
        "provider": "workbuddy", "model": "glm-5.3-flash",
        "base_url": "https://wb.example", "api_key": "wbpk_test",
        "timeout_seconds": 5,
    }
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]

    def handler(request):
        return httpx.Response(
            401,
            json={"error": {"code": "login_required", "message": "该能力需要登录后使用。"}},
        )

    original_client = httpx.AsyncClient

    def client_factory(*args, **kwargs):
        return original_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr("app.providers.httpx.AsyncClient", client_factory)
    with pytest.raises(ProviderError, match="401"):
        asyncio.run(_workbuddy_chat(config, messages, 0.1, 128))
