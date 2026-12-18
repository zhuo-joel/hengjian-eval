import json
import time

import pytest
from fastapi.testclient import TestClient

from app.db import Database
from app.main import create_app
from app.providers import ChatResult, build_chat_payload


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


def test_model_update_preserves_replaces_and_clears_api_key(client):
    created = client.post("/api/models", json={
        "name": "待编辑模型", "provider": "custom", "model": "old-model",
        "base_url": "https://example.com/v1", "api_key": "test-secret-key",
    })
    assert created.status_code == 201
    model_id = created.json()["id"]
    payload = {
        "name": "已编辑模型", "provider": "custom", "model": "thinking-model",
        "base_url": "https://example.com/v2", "api_key": "",
        "input_price": 1.5, "output_price": 3.5,
        "extra_body": {"thinking": {"type": "enabled"}, "temperature": 1},
    }
    updated = client.put(f"/api/models/{model_id}", json=payload)
    assert updated.status_code == 200, updated.text
    assert updated.json()["name"] == "已编辑模型"
    assert updated.json()["model"] == "thinking-model"
    assert updated.json()["extra_body"]["temperature"] == 1
    assert updated.json()["key_source"] == "local"
    assert "test-secret-key" not in updated.text
    db = client.app.state.db
    assert db.get("SELECT api_key FROM models WHERE id = ?", (model_id,))["api_key"] == "test-secret-key"

    payload["api_key"] = "replacement-secret-key"
    replaced = client.put(f"/api/models/{model_id}", json=payload)
    assert replaced.status_code == 200
    assert "replacement-secret-key" not in replaced.text
    assert db.get("SELECT api_key FROM models WHERE id = ?", (model_id,))["api_key"] == "replacement-secret-key"

    payload["api_key"] = ""
    payload["clear_api_key"] = True
    cleared = client.put(f"/api/models/{model_id}", json=payload)
    assert cleared.status_code == 200
    assert cleared.json()["has_api_key"] is False
    assert db.get("SELECT api_key FROM models WHERE id = ?", (model_id,))["api_key"] == ""


def test_chat_payload_respects_thinking_model_parameters():
    messages = [{"role": "user", "content": "你好"}]
    config = {
        "model": "thinking-model",
        "extra_body": {"thinking": {"type": "enabled"}, "temperature": 1},
    }
    payload = build_chat_payload(config, messages, max_tokens=512)
    assert payload["temperature"] == 1
    assert payload["thinking"] == {"type": "enabled"}
    assert payload["max_tokens"] == 512

    defaults = build_chat_payload({"model": "ordinary-model"}, messages)
    assert "temperature" not in defaults
    assert "max_tokens" not in defaults

    explicit = build_chat_payload(config, messages, temperature=0.2, max_tokens=128)
    assert explicit["temperature"] == 0.2
    assert explicit["max_tokens"] == 128


def test_model_test_does_not_force_temperature(client, monkeypatch):
    captured = {}

    async def fake_chat(config, messages, temperature=None, max_tokens=None):
        captured.update(config=config, temperature=temperature, max_tokens=max_tokens)
        return ChatResult("测试成功", 3, 2, 10)

    monkeypatch.setattr("app.main.chat_completion", fake_chat)
    created = client.post("/api/models", json={
        "name": "思考模型", "provider": "custom", "model": "thinking-model",
        "base_url": "https://example.com/v1",
        "extra_body": {"thinking": {"type": "enabled"}, "temperature": 1},
    })
    response = client.post(f"/api/models/{created.json()['id']}/test", json={"prompt": "你好"})
    assert response.status_code == 200, response.text
    assert response.json()["content"] == "测试成功"
    assert captured["temperature"] is None
    assert captured["max_tokens"] == 512
    assert captured["config"]["extra_body"]["temperature"] == 1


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
    assert "逐条测试详情" in html.text
    assert "参考答案" in html.text
    assert "裁判说明" in html.text
    assert "Token：" in html.text

    markdown = client.get(f"/api/runs/{run_id}/export/md")
    assert markdown.status_code == 200
    assert markdown.headers["content-type"].startswith("text/markdown")
    assert markdown.headers["content-disposition"].endswith(f'hengjian-{run_id}.md"')
    assert "# 衡鉴 · 大模型评测报告" in markdown.text
    assert "## 模型总览" in markdown.text
    assert "## 逐条结果" in markdown.text
    assert "自动化全流程评测" in markdown.text
    assert "裁判说明" in markdown.text

    exported = client.get(f"/api/runs/{run_id}/export/json")
    assert exported.status_code == 200
    report = exported.json()
    assert len(report["results"]) == 16
    assert report["run"]["config"]["model_ids"] == ["model_demo_balanced", "model_demo_concise"]

    csv_report = client.get(f"/api/runs/{run_id}/export/csv")
    assert csv_report.status_code == 200
    assert csv_report.content.startswith("\ufeff".encode("utf-8"))
    assert "模型回答" in csv_report.text

    # 即使存在部分模型回答，错误信息也必须独立保留，不能被回答覆盖。
    result_id = payload["results"][0]["id"]
    client.app.state.db.execute(
        "UPDATE results SET output = 'partial-answer-must-remain', error = 'simulated-error-must-appear' WHERE id = ?",
        (result_id,),
    )
    for export_format in ("html", "md"):
        detailed = client.get(f"/api/runs/{run_id}/export/{export_format}")
        assert detailed.status_code == 200
        assert "partial-answer-must-remain" in detailed.text
        assert "simulated-error-must-appear" in detailed.text
        assert "错误信息" in detailed.text


def test_overview_updates_after_completed_run(client):
    test_full_evaluation_flow_and_exports(client)
    overview = client.get("/api/overview").json()
    assert overview["runs"] == 1
    assert overview["results"] == 16
    assert overview["average_score"] is not None
    assert overview["recent_runs"][0]["name"] == "自动化全流程评测"
