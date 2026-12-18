import asyncio
import io
import json
import time
from dataclasses import replace

import httpx
import pytest
from fastapi.testclient import TestClient

from app import benchmarks
from app.benchmarks import BENCHMARKS, build_items
from app.db import Database
from app.main import create_app
from app.metrics import (
    benchmark_scores,
    build_judge_prompt,
    classification_label_score,
    hotpot_qa_scores,
    multiple_choice_score,
    numeric_answer_score,
)
from scripts.collect_benchmarks import register_dataset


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
