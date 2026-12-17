import json
import time

import pytest
from fastapi.testclient import TestClient

from app.db import Database
from app.main import create_app


@pytest.fixture()
def client(tmp_path):
    app = create_app(Database(tmp_path / "test.db"), with_demo=True)
    with TestClient(app) as test_client:
        yield test_client


def test_health_and_domestic_provider_presets(client):
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    providers = client.get("/api/providers").json()["items"]
    provider_ids = {item["id"] for item in providers}
    assert {"deepseek", "qwen", "zhipu", "kimi", "doubao", "ernie", "hunyuan", "spark", "minimax", "ollama", "custom"} <= provider_ids


def test_model_api_never_returns_api_key(client):
    response = client.post("/api/models", json={
        "name": "密钥测试", "provider": "deepseek", "model": "deepseek-flash",
        "api_key": "test-secret-key", "base_url": "https://api.deepseek.com",
    })
    assert response.status_code == 201
    assert response.json()["has_api_key"] is True
    assert "api_key" not in response.json()
    assert "test-secret-key" not in response.text
    listing = client.get("/api/models")
    assert listing.status_code == 200
    assert "test-secret-key" not in listing.text
    assert all("api_key" not in model for model in listing.json()["items"])


def test_dataset_create_detail_and_jsonl_import(client):
    created = client.post("/api/datasets", json={
        "name": "安全转义测试", "description": "测试特殊文本",
        "items": [{"input": "<script>alert(1)</script>", "reference": "安全", "expected_keywords": ["安全"], "category": "测试"}],
    })
    assert created.status_code == 201
    dataset_id = created.json()["id"]
    detail = client.get(f"/api/datasets/{dataset_id}")
    assert detail.json()["items"][0]["expected_keywords"] == ["安全"]

    content = '{"input":"1+1等于多少？","reference":"2","expected_keywords":["2"],"category":"数学"}\n'
    imported = client.post(
        "/api/datasets/import",
        files={"file": ("mini.jsonl", content.encode("utf-8"), "application/x-ndjson")},
        data={"name": "JSONL 导入"},
    )
    assert imported.status_code == 201, imported.text
    assert imported.json()["name"] == "JSONL 导入"


def test_judge_metric_requires_judge_model(client):
    response = client.post("/api/runs", json={
        "name": "缺少裁判", "dataset_id": "ds_demo_chinese",
        "model_ids": ["model_demo_balanced"], "metrics": ["llm_judge"],
    })
    assert response.status_code == 400
    assert "裁判模型" in response.json()["detail"]


def test_full_evaluation_flow_and_exports(client):
    created = client.post("/api/runs", json={
        "name": "自动化全流程评测", "dataset_id": "ds_demo_chinese",
        "model_ids": ["model_demo_balanced", "model_demo_concise"],
        "judge_model_id": "model_demo_balanced",
        "metrics": ["similarity", "keywords", "llm_judge"],
        "concurrency": 4, "max_tokens": 512,
    })
    assert created.status_code == 202, created.text
    run_id = created.json()["id"]
    detail = None
    for _ in range(100):
        detail = client.get(f"/api/runs/{run_id}")
        assert detail.status_code == 200
        if detail.json()["status"] not in {"pending", "running"}:
            break
        time.sleep(0.03)
    payload = detail.json()
    assert payload["status"] == "completed", payload
    assert payload["completed_results"] == 16
    assert payload["total_results"] == 16
    assert len(payload["summary"]) == 2
    assert len(payload["results"]) == 16
    assert all(row["status"] == "success" for row in payload["results"])
    assert all(row["score"] is not None for row in payload["results"])
    assert all("llm_judge" in row["metric_scores"] for row in payload["results"])
    assert all(row["judge_reason"] for row in payload["results"])

    html = client.get(f"/api/runs/{run_id}/export/html")
    assert html.status_code == 200
    assert "衡鉴 · 大模型评测报告" in html.text
    assert "自动化全流程评测" in html.text

    exported = client.get(f"/api/runs/{run_id}/export/json")
    assert exported.status_code == 200
    report = exported.json()
    assert len(report["results"]) == 16
    assert report["run"]["config"]["model_ids"] == ["model_demo_balanced", "model_demo_concise"]

    csv_report = client.get(f"/api/runs/{run_id}/export/csv")
    assert csv_report.status_code == 200
    assert csv_report.content.startswith("\ufeff".encode("utf-8"))
    assert "模型回答" in csv_report.text


def test_overview_updates_after_completed_run(client):
    test_full_evaluation_flow_and_exports(client)
    overview = client.get("/api/overview").json()
    assert overview["runs"] == 1
    assert overview["results"] == 16
    assert overview["average_score"] is not None
    assert overview["recent_runs"][0]["name"] == "自动化全流程评测"
