import asyncio
import json
import logging
import os
import time
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import kvv
from app.db import Database, new_id, to_json, utcnow
from app.main import create_app


async def fake_kvv_executor(db: Database, run_id: str) -> None:
    """测试专用：只推进临时数据库状态，不执行命令、不访问网络。"""
    row = kvv.get_kvv_run(db, run_id)
    now = utcnow()
    db.execute(
        "UPDATE kvv_runs SET status = 'running', started_at = ?, current_stage = '模拟执行', updated_at = ? WHERE id = ?",
        (now, now, run_id),
    )
    stages = db.query("SELECT * FROM kvv_stages WHERE run_id = ? ORDER BY position", (run_id,))
    for stage in stages:
        if stage["kind"] == "external":
            db.execute(
                "UPDATE kvv_stages SET status = 'waiting_external', started_at = ? WHERE id = ?",
                (utcnow(), stage["id"]),
            )
            db.execute(
                "UPDATE kvv_runs SET status = 'waiting_external', current_stage = '等待 DeepSWE', updated_at = ? WHERE id = ?",
                (utcnow(), run_id),
            )
            return
        score = stage["threshold"] if stage["threshold"] is not None else None
        db.execute(
            """UPDATE kvv_stages SET status = 'passed', score = ?, details = '{}',
            started_at = ?, completed_at = ? WHERE id = ?""",
            (score, utcnow(), utcnow(), stage["id"]),
        )
        db.execute(
            "UPDATE kvv_runs SET current_stage = ?, updated_at = ? WHERE id = ?",
            (stage["name"], utcnow(), run_id),
        )
    row = kvv.get_kvv_run(db, run_id)
    mode = row.get("mode") or "full"
    message = {
        "full": "完整 KVV 已通过",
        "quick": "快速预检已通过，不构成完整准入",
        "custom": "自定义阶段已完成，不构成完整准入",
    }[mode]
    db.execute(
        "UPDATE kvv_runs SET status = 'passed', current_stage = ?, completed_at = ?, updated_at = ? WHERE id = ?",
        (message, utcnow(), utcnow(), run_id),
    )


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(kvv, "KVV_DATA_DIR", tmp_path / "kvv-artifacts")
    app = create_app(
        Database(tmp_path / "test.db"),
        with_demo=True,
        kvv_executor=fake_kvv_executor,
    )
    with TestClient(app) as test_client:
        yield test_client


def create_kimi(client, provider="mock", model_name="kimi-k3.1-pro"):
    response = client.post("/api/models", json={
        "name": "Kimi · 门禁测试",
        "provider": provider,
        "model": model_name,
        "base_url": "https://api.moonshot.cn/v1" if provider != "mock" else "",
        "api_key": "kvv-test-secret-key",
        "extra_body": {"style": "balanced"},
    })
    assert response.status_code == 201, response.text
    assert response.json()["requires_kvv"] is True
    assert "kvv-test-secret-key" not in response.text
    return response.json()


def complete_thresholds(defaults):
    return {
        stage["stage_key"]: stage["default_threshold"] if stage["default_threshold"] is not None else 0.1
        for stage in defaults["stages"]
        if stage["score_required"]
    }


def start_kvv(client, model_id, mode="full", stage_ids=None):
    defaults = client.get(f"/api/kvv/defaults?model_id={model_id}&profile=auto").json()
    stage_ids = stage_ids or []
    selected = defaults["stages"]
    if mode == "quick":
        selected = []
    elif mode == "custom":
        selected = [stage for stage in selected if stage["stage_key"] in stage_ids]
    thresholds = {
        stage["stage_key"]: stage["default_threshold"] if stage["default_threshold"] is not None else 0.1
        for stage in selected if stage["score_required"]
    }
    response = client.post("/api/kvv/runs", json={
        "model_id": model_id,
        "profile": "auto",
        "mode": mode,
        "stage_ids": stage_ids,
        "think_mode": "kimi",
        "token_param": "max_tokens",
        "judge_model_id": "model_demo_balanced",
        "thresholds": thresholds,
        "acknowledge_cost": True,
    })
    assert response.status_code == 202, response.text
    return response.json()


def wait_for_kvv(client, run_id, expected):
    payload = None
    for _ in range(100):
        response = client.get(f"/api/kvv/runs/{run_id}")
        assert response.status_code == 200
        payload = response.json()
        if payload["status"] == expected:
            return payload
        time.sleep(0.02)
    raise AssertionError(payload)


def reset_for_real_executor(db, run_id):
    """将模拟任务重置为待执行状态，随后用真实执行器配合模拟命令验收。"""
    db.execute(
        """UPDATE kvv_runs SET status = 'pending', current_stage = '', error = '',
        cancel_requested = 0, started_at = NULL, completed_at = NULL WHERE id = ?""",
        (run_id,),
    )
    db.execute(
        """UPDATE kvv_stages SET status = 'pending', score = NULL, command = '',
        artifacts = '{}', details = '{}', error = '', started_at = NULL, completed_at = NULL
        WHERE run_id = ?""",
        (run_id,),
    )


def stub_stage_commands(monkeypatch, tmp_path, exit_codes=None):
    calls = []
    exit_codes = exit_codes or {}

    async def fake_ensure(run_id, env, secrets):
        return None

    async def fake_run(run_id, args, cwd, env, log_path, secrets, timeout_seconds=None):
        calls.append(args[0])
        return exit_codes.get(args[0], 0)

    monkeypatch.setattr(kvv, "ensure_dependencies", fake_ensure)
    monkeypatch.setattr(
        kvv, "command_for_stage",
        lambda row, stage, env: ([stage["stage_key"]], tmp_path),
    )
    monkeypatch.setattr(kvv, "run_command", fake_run)
    return calls


def test_kimi_detection_and_normal_evaluation_gate(client):
    model = create_kimi(client)
    listing = client.get("/api/models")
    assert listing.status_code == 200
    listed = next(item for item in listing.json()["items"] if item["id"] == model["id"])
    assert listed["kvv"]["status"] == "not_verified"
    assert listed["kvv"]["verified"] is False
    assert "kvv-test-secret-key" not in listing.text

    response = client.post("/api/runs", json={
        "name": "未过 KVV 的 Kimi", "dataset_id": "ds_demo_chinese",
        "model_ids": [model["id"]], "metrics": ["similarity"],
    })
    assert response.status_code == 409
    assert "完整 KVV" in response.json()["detail"]
    assert model["id"] in response.json()["detail"] or "Kimi" in response.json()["detail"]


def test_kvv_defaults_and_explicit_cost_and_thresholds(client):
    model = create_kimi(client)
    response = client.get(f"/api/kvv/defaults?model_id={model['id']}&profile=auto")
    assert response.status_code == 200
    defaults = response.json()
    assert defaults["profile"] == "k3_1"
    assert defaults["stage_count"] == 17
    stages = {stage["stage_key"]: stage for stage in defaults["stages"]}
    assert stages["ocrbench_max"]["default_threshold"] == 0.872
    assert stages["mmmu_max"]["default_threshold"] == 0.841
    assert stages["ocrbench_low"]["default_threshold"] is None

    denied = client.post("/api/kvv/runs", json={
        "model_id": model["id"], "judge_model_id": "model_demo_balanced",
        "thresholds": complete_thresholds(defaults), "acknowledge_cost": False,
    })
    assert denied.status_code == 422
    assert "费用" in denied.text

    missing = client.post("/api/kvv/runs", json={
        "model_id": model["id"], "judge_model_id": "model_demo_balanced",
        "thresholds": {}, "acknowledge_cost": True,
    })
    assert missing.status_code == 400
    assert "ocrbench_low" in missing.json()["detail"]


def test_complete_kvv_external_evidence_and_evaluation_unlock(client):
    model = create_kimi(client)
    created = start_kvv(client, model["id"])
    assert created["mode"] == "full"
    assert created["diagnostic_only"] is False
    assert created["total_stages"] == 17
    waiting = wait_for_kvv(client, created["id"], "waiting_external")
    assert waiting["passed_stages"] == 16
    assert waiting["stages"][-1]["stage_key"] == "deepswe_external"

    blocked = client.post("/api/runs", json={
        "name": "仍缺 DeepSWE", "dataset_id": "ds_demo_chinese",
        "model_ids": [model["id"]], "metrics": ["similarity"],
    })
    assert blocked.status_code == 409
    assert "DeepSWE" in blocked.json()["detail"]

    low = client.post(f"/api/kvv/runs/{created['id']}/deepswe", json={
        "score": 0.7, "report_url": "https://example.com/pier/report-low",
    })
    assert low.status_code == 200
    assert low.json()["status"] == "failed"
    assert low.json()["stages"][-1]["status"] == "failed"

    passed = client.post(f"/api/kvv/runs/{created['id']}/deepswe", json={
        "score": 0.8,
        "report_url": "https://example.com/pier/report-123",
        "report_sha256": "a" * 64,
        "notes": "测试外部凭证",
    })
    assert passed.status_code == 200, passed.text
    report = passed.json()
    assert report["status"] == "passed"
    assert report["passed_stages"] == 17
    assert report["external_evidence"]["independently_verified"] is False
    assert "kvv-test-secret-key" not in passed.text

    listed = next(item for item in client.get("/api/models").json()["items"] if item["id"] == model["id"])
    assert listed["kvv"]["verified"] is True
    assert listed["kvv"]["verified_run_id"] == created["id"]

    run = client.post("/api/runs", json={
        "name": "KVV 通过后的普通评测", "dataset_id": "ds_demo_chinese",
        "model_ids": [model["id"]], "metrics": ["similarity", "keywords"],
    })
    assert run.status_code == 202, run.text
    run_id = run.json()["id"]
    for _ in range(100):
        detail = client.get(f"/api/runs/{run_id}").json()
        if detail["status"] not in {"pending", "running"}:
            break
        time.sleep(0.02)
    assert detail["status"] == "completed", detail
    assert detail["completed_results"] == 8

    exported = client.get(f"/api/kvv/runs/{created['id']}/export/json")
    assert exported.status_code == 200
    assert len(exported.json()["stages"]) == 17
    assert "kvv-test-secret-key" not in exported.text
    html_report = client.get(f"/api/kvv/runs/{created['id']}/export/html")
    assert html_report.status_code == 200
    assert "完整 KVV 已通过" in html_report.text
    assert "DeepSWE 外部凭证" in html_report.text
    assert "https://example.com/pier/report-123" in html_report.text
    markdown_report = client.get(f"/api/kvv/runs/{created['id']}/export/md")
    assert markdown_report.status_code == 200
    assert markdown_report.headers["content-type"].startswith("text/markdown")
    assert "# 衡鉴 · Kimi KVV 检测报告" in markdown_report.text
    assert "## DeepSWE 外部凭证" in markdown_report.text
    assert "report-123" in markdown_report.text
    assert "kvv-test-secret-key" not in markdown_report.text


def test_quick_preflight_passes_without_unlocking_evaluation(client):
    model = create_kimi(client)
    created = start_kvv(client, model["id"], mode="quick")
    assert created["mode"] == "quick"
    assert created["diagnostic_only"] is True
    assert created["total_stages"] == 5
    assert created["thresholds"] == {}
    assert all(stage["kind"] == "preflight" for stage in created["stages"])

    passed = wait_for_kvv(client, created["id"], "passed")
    assert passed["admission_passed"] is False
    assert "快速预检" in passed["current_stage"]
    listed = next(item for item in client.get("/api/models").json()["items"] if item["id"] == model["id"])
    assert listed["kvv"]["verified"] is False
    assert listed["kvv"]["latest_run_mode"] == "quick"

    blocked = client.post("/api/runs", json={
        "name": "快速预检不能解锁", "dataset_id": "ds_demo_chinese",
        "model_ids": [model["id"]], "metrics": ["similarity"],
    })
    assert blocked.status_code == 409
    assert "快速预检" in blocked.json()["detail"]
    exported = client.get(f"/api/kvv/runs/{created['id']}/export/json")
    assert exported.json()["mode"] == "quick"
    assert len(exported.json()["stages"]) == 5


def test_kvv_html_and_markdown_reports_for_failed_quick_run(client):
    model = create_kimi(client, provider="kimi")
    created = start_kvv(client, model["id"], mode="quick")
    wait_for_kvv(client, created["id"], "passed")
    db = client.app.state.db
    special_error = "temperature=0.6 rejected: <script>alert(1)</script> | immutable_param"
    db.execute(
        """UPDATE kvv_stages SET status = 'failed', error = ?, details = ?, command = ?
        WHERE run_id = ? AND stage_key = 'verify_parameters'""",
        (special_error, to_json({"case": "thinking", "passed": 18, "failed": 1}),
         "local-command-must-not-be-exported", created["id"]),
    )
    db.execute(
        """UPDATE kvv_stages SET status = 'failed', error = '执行失败（exit 1），请查看阶段日志'
        WHERE run_id = ? AND stage_key = 'verify_tool_call_json_schema'""",
        (created["id"],),
    )
    db.execute(
        """UPDATE kvv_runs SET status = 'failed', current_stage = '检测已执行完成，2 个阶段未通过',
        error = '2 个阶段未通过，请查看各阶段失败原因' WHERE id = ?""",
        (created["id"],),
    )
    failed_log = Path(created["stages"][0]["log_path"])
    failed_log.parent.mkdir(parents=True, exist_ok=True)
    failed_log.write_text(
        "$ uv run old-command\nold failure must not be exported\n"
        "$ uv run --base-url https://private.example/v1 local-command-must-not-be-exported\n"
        "tests/params/test_params.py ...F............... [100%]\n"
        "E AssertionError: temperature=0.6 should be accepted\n"
        "endpoint=https://private.example/v1 host=api.moonshot.cn path=/Users/example/private/test.py "
        "Authorization: Bearer kvv-test-secret-key\n"
        "======================== 1 failed, 18 passed in 15.15s ========================\n",
        encoding="utf-8",
    )
    success_stage = next(stage for stage in created["stages"] if stage["stage_key"] == "verify_toolcall_result_reject")
    success_log = Path(success_stage["log_path"])
    success_log.parent.mkdir(parents=True, exist_ok=True)
    success_log.write_text(
        "$ uv run successful-command\ntests/toolcall_reject_cases/test_toolcall_id.py ... [100%]\n"
        "============================== 3 passed in 4.60s ===============================\n",
        encoding="utf-8",
    )

    html_report = client.get(f"/api/kvv/runs/{created['id']}/export/html")
    assert html_report.status_code == 200
    assert html_report.headers["content-disposition"].endswith(f'hengjian-{created["id"]}.html"')
    assert "快速预检" in html_report.text
    assert "仅用于诊断，不构成完整准入" in html_report.text
    assert "检测已执行完成，2 个阶段未通过" in html_report.text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_report.text
    assert "<script>alert(1)</script>" not in html_report.text
    assert "逐阶段测试详情" in html_report.text
    assert "结构化测试结果" in html_report.text
    assert "最近一次执行日志（脱敏摘要）" in html_report.text
    assert "temperature=0.6 should be accepted" in html_report.text
    assert "1 failed, 18 passed" in html_report.text
    assert "3 passed in 4.60s" in html_report.text
    assert "old failure must not be exported" not in html_report.text
    assert "local-command-must-not-be-exported" not in html_report.text
    assert "https://private.example/v1" not in html_report.text
    assert "api.moonshot.cn" not in html_report.text
    assert "kvv-test-secret-key" not in html_report.text
    assert "[URL]" in html_report.text and "[LOCAL_PATH]" in html_report.text
    assert created["stages"][0]["log_path"] not in html_report.text

    markdown = client.get(f"/api/kvv/runs/{created['id']}/export/md")
    assert markdown.status_code == 200
    assert markdown.headers["content-type"].startswith("text/markdown")
    assert markdown.headers["content-disposition"].endswith(f'hengjian-{created["id"]}.md"')
    assert "# 衡鉴 · Kimi KVV 检测报告" in markdown.text
    assert "| 3 | 2 | 5 | 5 | 100.0% |" in markdown.text
    assert "仅用于诊断，不构成完整准入" in markdown.text
    assert "&lt;script&gt;alert(1)&lt;/script&gt; \\| immutable_param" in markdown.text
    assert "## 逐阶段测试详情" in markdown.text
    assert "#### 结构化测试结果" in markdown.text
    assert "#### 最近一次执行日志（脱敏摘要）" in markdown.text
    assert '"case": "thinking"' in markdown.text
    assert "temperature=0.6 should be accepted" in markdown.text
    assert "1 failed, 18 passed" in markdown.text
    assert "3 passed in 4.60s" in markdown.text
    assert "old failure must not be exported" not in markdown.text
    assert "local-command-must-not-be-exported" not in markdown.text
    assert "https://private.example/v1" not in markdown.text
    assert "api.moonshot.cn" not in markdown.text
    assert "kvv-test-secret-key" not in markdown.text
    assert created["stages"][0]["log_path"] not in markdown.text
    json_export = client.get(f"/api/kvv/runs/{created['id']}/export/json")
    assert json_export.status_code == 200
    assert "log_excerpt" not in json_export.text
    unsupported = client.get(f"/api/kvv/runs/{created['id']}/export/pdf")
    assert unsupported.status_code == 400


def test_k2_quick_preflight_needs_no_judge(client):
    model = create_kimi(client, model_name="kimi-k2")
    defaults_response = client.get(f"/api/kvv/defaults?model_id={model['id']}&profile=auto")
    defaults = defaults_response.json()
    assert defaults["profile"] == "k2"
    assert defaults["stage_count"] == 11
    assert defaults["quick_stage_count"] == 3

    created_response = client.post("/api/kvv/runs", json={
        "model_id": model["id"], "profile": "auto", "mode": "quick",
        "stage_ids": [], "judge_model_id": None, "thresholds": {},
        "acknowledge_cost": True,
    })
    assert created_response.status_code == 202, created_response.text
    created = created_response.json()
    assert created["judge_model_id"] is None
    assert created["total_stages"] == 3
    passed = wait_for_kvv(client, created["id"], "passed")
    assert passed["admission_passed"] is False


def test_custom_stage_selection_validation_and_gate_isolation(client):
    model = create_kimi(client)
    stage_ids = ["verify_parameters", "ocrbench_max"]
    created = start_kvv(client, model["id"], mode="custom", stage_ids=stage_ids)
    assert created["mode"] == "custom"
    assert created["total_stages"] == 2
    assert [stage["stage_key"] for stage in created["stages"]] == stage_ids
    assert set(created["thresholds"]) == {"ocrbench_max"}

    passed = wait_for_kvv(client, created["id"], "passed")
    assert passed["admission_passed"] is False
    assert "自定义阶段" in passed["current_stage"]
    blocked = client.post("/api/runs", json={
        "name": "自定义检测不能解锁", "dataset_id": "ds_demo_chinese",
        "model_ids": [model["id"]], "metrics": ["similarity"],
    })
    assert blocked.status_code == 409
    assert "自定义阶段" in blocked.json()["detail"]

    base = {
        "model_id": model["id"], "mode": "custom", "acknowledge_cost": True,
        "judge_model_id": "model_demo_balanced",
    }
    empty = client.post("/api/kvv/runs", json={**base, "stage_ids": []})
    assert empty.status_code == 400
    assert "至少选择一个阶段" in empty.json()["detail"]
    unknown = client.post("/api/kvv/runs", json={**base, "stage_ids": ["not_a_stage"]})
    assert unknown.status_code == 400
    assert "不属于当前模型系列" in unknown.json()["detail"]
    orphan_judge = client.post("/api/kvv/runs", json={
        **base, "stage_ids": ["beam_judge"], "thresholds": {"beam_judge": 0.3917},
    })
    assert orphan_judge.status_code == 400
    assert "必须同时选择 BEAM 回答生成" in orphan_judge.json()["detail"]


def test_legacy_kvv_database_defaults_to_full_mode(tmp_path):
    db = Database(tmp_path / "legacy.db")
    with db.connect() as conn:
        conn.execute("""CREATE TABLE kvv_runs (
            id TEXT PRIMARY KEY, model_id TEXT NOT NULL, model_fingerprint TEXT NOT NULL,
            status TEXT NOT NULL, created_at TEXT NOT NULL
        )""")
        conn.execute("INSERT INTO kvv_runs VALUES ('old-run', 'model-1', 'fingerprint', 'passed', '2026-01-01')")
    db.init()
    columns = {row["name"] for row in db.query("PRAGMA table_info(kvv_runs)")}
    assert "mode" in columns
    assert db.get("SELECT * FROM kvv_runs WHERE id = 'old-run'")["mode"] == "full"


def test_model_change_invalidates_passed_kvv(client):
    model = create_kimi(client)
    created = start_kvv(client, model["id"])
    wait_for_kvv(client, created["id"], "waiting_external")
    passed = client.post(f"/api/kvv/runs/{created['id']}/deepswe", json={
        "score": 0.8, "report_url": "https://example.com/pier/report",
    })
    assert passed.json()["status"] == "passed"

    updated = client.put(f"/api/models/{model['id']}", json={
        "name": model["name"], "provider": model["provider"], "model": model["model"],
        "base_url": model["base_url"], "api_key": "",
        "extra_body": {"style": "balanced", "reasoning_effort": "high"},
    })
    assert updated.status_code == 200, updated.text
    listed = next(item for item in client.get("/api/models").json()["items"] if item["id"] == model["id"])
    assert listed["kvv"]["status"] == "stale"
    assert listed["kvv"]["verified"] is False
    retry = client.post(f"/api/kvv/runs/{created['id']}/retry")
    assert retry.status_code == 400
    assert "新建检测" in retry.json()["detail"]


def test_retry_reuses_passed_stages(client):
    model = create_kimi(client)
    created = start_kvv(client, model["id"])
    wait_for_kvv(client, created["id"], "waiting_external")
    failed = client.post(f"/api/kvv/runs/{created['id']}/deepswe", json={
        "score": 0.1, "report_url": "https://example.com/pier/report-low",
    }).json()
    assert failed["status"] == "failed"

    # DeepSWE 可直接补交；若本地阶段失败，retry 会保留已通过阶段并重置其余阶段。
    db = client.app.state.db
    db.execute(
        "UPDATE kvv_stages SET status = 'failed', error = '模拟本地失败' WHERE run_id = ? AND stage_key = 'ocrbench_low'",
        (created["id"],),
    )
    db.execute("UPDATE kvv_runs SET status = 'failed' WHERE id = ?", (created["id"],))
    retried = client.post(f"/api/kvv/runs/{created['id']}/retry")
    assert retried.status_code == 202, retried.text
    waiting = wait_for_kvv(client, created["id"], "waiting_external")
    assert waiting["passed_stages"] == 16
    assert next(stage for stage in waiting["stages"] if stage["stage_key"] == "ocrbench_low")["status"] == "passed"


def test_failed_stage_is_marked_and_remaining_stages_run(client, monkeypatch, tmp_path):
    model = create_kimi(client)
    created = start_kvv(client, model["id"], mode="quick")
    wait_for_kvv(client, created["id"], "passed")
    db = client.app.state.db
    reset_for_real_executor(db, created["id"])
    calls = stub_stage_commands(
        monkeypatch, tmp_path, {"verify_parameters": 1},
    )

    asyncio.run(kvv.execute_kvv_run(db, created["id"]))

    result = kvv.serialize_kvv_run(db, kvv.get_kvv_run(db, created["id"]))
    assert calls == [stage["stage_key"] for stage in created["stages"]]
    assert result["status"] == "failed"
    assert result["passed_stages"] == 4
    assert result["failed_stages"] == 1
    assert result["completed_stages"] == 5
    assert result["progress"] == 100
    assert "1 个阶段未通过" in result["current_stage"]
    assert "API 参数约束预检" in result["error"]
    assert "exit 1" in result["error"]
    assert result["stages"][0]["status"] == "failed"
    assert all(stage["status"] == "passed" for stage in result["stages"][1:])
    assert all(stage["completed_at"] for stage in result["stages"])


def test_threshold_failure_does_not_stop_remaining_stages(client, monkeypatch, tmp_path):
    model = create_kimi(client)
    stage_ids = ["ocrbench_max", "mmmu_max"]
    created = start_kvv(client, model["id"], mode="custom", stage_ids=stage_ids)
    wait_for_kvv(client, created["id"], "passed")
    db = client.app.state.db
    reset_for_real_executor(db, created["id"])
    calls = stub_stage_commands(monkeypatch, tmp_path)
    scores = iter([0.5, 0.9])
    monkeypatch.setattr(
        kvv, "latest_inspect_score",
        lambda stage_dir, before: (next(scores), {}, {}),
    )

    asyncio.run(kvv.execute_kvv_run(db, created["id"]))

    result = kvv.serialize_kvv_run(db, kvv.get_kvv_run(db, created["id"]))
    assert calls == stage_ids
    assert result["status"] == "failed"
    assert result["passed_stages"] == 1
    assert result["failed_stages"] == 1
    assert result["completed_stages"] == 2
    assert result["progress"] == 100
    assert result["stages"][0]["status"] == "failed"
    assert "得分 0.5" in result["stages"][0]["error"]
    assert result["stages"][1]["status"] == "passed"
    assert result["stages"][1]["score"] == 0.9


def test_local_failure_still_reaches_external_and_preserves_summary(client, monkeypatch, tmp_path):
    model = create_kimi(client)
    created = start_kvv(client, model["id"])
    wait_for_kvv(client, created["id"], "waiting_external")
    db = client.app.state.db
    reset_for_real_executor(db, created["id"])
    calls = stub_stage_commands(
        monkeypatch, tmp_path, {"verify_parameters": 1},
    )
    monkeypatch.setattr(
        kvv, "analyze_beam",
        lambda run_id, with_scores: (0.5 if with_scores else None, {}, {}),
    )
    monkeypatch.setattr(
        kvv, "latest_inspect_score",
        lambda stage_dir, before: (0.99, {}, {}),
    )

    asyncio.run(kvv.execute_kvv_run(db, created["id"]))

    waiting = kvv.serialize_kvv_run(db, kvv.get_kvv_run(db, created["id"]))
    assert len(calls) == 16
    assert waiting["status"] == "waiting_external"
    assert waiting["passed_stages"] == 15
    assert waiting["failed_stages"] == 1
    assert waiting["completed_stages"] == 16
    assert waiting["stages"][-1]["status"] == "waiting_external"
    assert "API 参数约束预检" in waiting["error"]

    submitted = client.post(f"/api/kvv/runs/{created['id']}/deepswe", json={
        "score": 0.8, "report_url": "https://example.com/pier/report-after-local-failure",
    })
    assert submitted.status_code == 200, submitted.text
    result = submitted.json()
    assert result["status"] == "failed"
    assert result["stages"][-1]["status"] == "passed"
    assert result["failed_stages"] == 1
    assert result["completed_stages"] == 17
    assert result["progress"] == 100
    assert "API 参数约束预检" in result["error"]
    assert "1 个阶段未通过" in result["current_stage"]


def test_inspect_eval_score_parser(tmp_path):
    document = {
        "status": "success",
        "results": {
            "total_samples": 100,
            "completed_samples": 100,
            "scores": [{"metrics": {"accuracy": {"value": 0.876}, "stderr": {"value": 0.01}}}],
        },
    }
    raw = tmp_path / "raw.eval"
    raw.write_text(json.dumps(document), encoding="utf-8")
    score, details = kvv.parse_inspect_eval(raw)
    assert score == 0.876
    assert details["completed_samples"] == 100

    archived = tmp_path / "archived.eval"
    with zipfile.ZipFile(archived, "w") as archive:
        archive.writestr("header.json", json.dumps(document))
    score, _ = kvv.parse_inspect_eval(archived)
    assert score == 0.876

    incomplete = tmp_path / "incomplete.eval"
    document["results"]["completed_samples"] = 90
    incomplete.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(kvv.KvvError, match="样本未完成"):
        kvv.parse_inspect_eval(incomplete)


def test_kvv_data_guard_detects_missing_and_lfs_pointers(tmp_path, monkeypatch):
    repository = tmp_path / "kvv-source"
    monkeypatch.setattr(kvv, "KVV_REPOSITORY", repository)
    assert "官方 KVV 仓库不存在" in kvv.kvv_data_errors()

    for relative in kvv.KVV_REQUIRED_DATA_FILES:
        path = repository / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"test-data\n")
    assert kvv.kvv_data_errors() == []

    pointer = repository / kvv.KVV_REQUIRED_DATA_FILES[0]
    pointer.write_bytes(kvv.LFS_POINTER_PREFIX + b"\noid sha256:abc\nsize: 123\n")
    assert any("LFS" in error and "指针" in error for error in kvv.kvv_data_errors())
    with pytest.raises(kvv.KvvError, match="install_kvv.sh"):
        kvv.validate_kvv_data()


def test_beam_artifact_validation_and_redaction(tmp_path, monkeypatch):
    monkeypatch.setattr(kvv, "KVV_DATA_DIR", tmp_path / "kvv-artifacts")
    questions = kvv.load_jsonl(kvv.KVV_REPOSITORY / "beam" / "data" / "beam_1m_questions.jsonl")
    assert len(questions) == 700
    assert len({kvv.beam_key(question) for question in questions}) == 700
    run_id = "kvv_artifact_test"
    answer_dir = tmp_path / "kvv-artifacts" / run_id / "beam_generate"
    score_dir = tmp_path / "kvv-artifacts" / run_id / "beam_judge"
    answer_dir.mkdir(parents=True)
    score_dir.mkdir(parents=True)
    with (answer_dir / "answers.jsonl").open("w", encoding="utf-8") as answers, (score_dir / "scores.jsonl").open("w", encoding="utf-8") as scores:
        for question in questions:
            answer = {
                "chat_id": question["chat_id"], "question_index": question["question_index"],
                "question_type": question["question_type"], "response": "测试回答", "error": None,
            }
            answers.write(json.dumps(answer, ensure_ascii=False) + "\n")
            scores.write(json.dumps({
                "chat_id": question["chat_id"], "question_type": question["question_type"],
                "question_index": question["question_index"], "score": 0.5, "judge_errors": [],
            }) + "\n")
    score, details, _ = kvv.analyze_beam(run_id, with_scores=True)
    assert score == 0.5
    assert details["expected"] == 700
    assert details["judge_errors"] == 0
    assert kvv.redact("Bearer secret-value", ["secret-value"]) == "Bearer [REDACTED]"


def test_kvv_existing_environment_skips_uv_sync(tmp_path, monkeypatch):
    repository = tmp_path / "kvv-source"
    python = repository / ".venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("test interpreter", encoding="utf-8")
    data_dir = tmp_path / "kvv-data"
    commit = "a" * 40
    monkeypatch.setattr(kvv, "KVV_REPOSITORY", repository)
    monkeypatch.setattr(kvv, "KVV_DATA_DIR", data_dir)
    monkeypatch.setattr(kvv, "KVV_SETUP_TIMEOUT_SECONDS", 12.0)
    monkeypatch.setattr(kvv, "validate_kvv_data", lambda: None)
    monkeypatch.setattr(kvv, "repository_commit", lambda: commit)
    monkeypatch.setattr(kvv.shutil, "which", lambda name: "/test/uv")
    calls = []

    async def fake_run(run_id, args, cwd, env, log_path, secrets, timeout_seconds=None):
        calls.append({"args": args, "env": env, "timeout": timeout_seconds})
        return 0

    monkeypatch.setattr(kvv, "run_command", fake_run)
    asyncio.run(kvv.ensure_dependencies("kvv_ready", {"PYTHONPATH": "existing"}, []))

    assert len(calls) == 1
    assert calls[0]["args"] == [str(python), "-m", "app.kvv_bootstrap", "--check"]
    app_root = Path(kvv.__file__).resolve().parent.parent
    assert calls[0]["env"]["PYTHONPATH"] == os.pathsep.join([str(repository), str(app_root), "existing"])
    assert calls[0]["env"]["UV_NO_SYNC"] == "1"
    assert calls[0]["timeout"] == 12.0
    assert (data_dir / f"install-{commit[:12]}.json").exists()


def test_kvv_install_is_inexact_and_rechecks_imports(tmp_path, monkeypatch):
    repository = tmp_path / "kvv-source"
    python = repository / ".venv" / "bin" / "python"
    data_dir = tmp_path / "kvv-data"
    monkeypatch.setattr(kvv, "KVV_REPOSITORY", repository)
    monkeypatch.setattr(kvv, "KVV_DATA_DIR", data_dir)
    monkeypatch.setattr(kvv, "validate_kvv_data", lambda: None)
    monkeypatch.setattr(kvv, "repository_commit", lambda: "b" * 40)
    monkeypatch.setattr(kvv.shutil, "which", lambda name: "/test/uv")
    calls = []

    async def fake_run(run_id, args, cwd, env, log_path, secrets, timeout_seconds=None):
        calls.append(args)
        if args == ["/test/uv", "sync", "--inexact"]:
            python.parent.mkdir(parents=True, exist_ok=True)
            python.write_text("test interpreter", encoding="utf-8")
        return 0

    monkeypatch.setattr(kvv, "run_command", fake_run)
    asyncio.run(kvv.ensure_dependencies("kvv_install", {}, []))

    assert calls[0] == ["/test/uv", "sync", "--inexact"]
    assert calls[1] == ["/test/uv", "pip", "install", "-e", "."]
    assert calls[2] == [str(python), "-m", "app.kvv_bootstrap", "--check"]


def test_kvv_stage_commands_disable_uv_auto_sync(tmp_path, monkeypatch):
    repository = tmp_path / "kvv-source"
    monkeypatch.setattr(kvv, "KVV_REPOSITORY", repository)
    monkeypatch.setattr(kvv.shutil, "which", lambda name: "/test/uv")
    row = {
        "model_snapshot": to_json({"base_url": "https://example.com/v1", "model": "kimi-test"}),
        "judge_snapshot": to_json({"base_url": "https://example.com/v1", "model": "kimi-judge"}),
        "think_mode": "kimi", "token_param": "max_tokens", "profile": "k3_1",
    }
    for stage_key, executable in (
        ("verify_parameters", "pytest"),
        ("beam_generate", "beam_generate.py"),
        ("beam_judge", "beam_judge.py"),
        ("ocrbench_max", "eval.py"),
    ):
        stage = {"stage_key": stage_key, "log_path": str(tmp_path / stage_key / "stage.log")}
        args, _ = kvv.command_for_stage(row, stage, {})
        assert args[:6] == ["/test/uv", "run", "--no-sync", "python", "-m", "app.kvv_bootstrap"]
        assert args[6] == executable


def test_late_failure_does_not_overwrite_cancelled_run(client):
    model = create_kimi(client)
    created = start_kvv(client, model["id"], mode="quick")
    wait_for_kvv(client, created["id"], "passed")
    db = client.app.state.db
    db.execute(
        """UPDATE kvv_runs SET status = 'cancelled', cancel_requested = 1,
        current_stage = '已取消', error = '用户取消检测' WHERE id = ?""",
        (created["id"],),
    )

    kvv.mark_run_failed(db, created["id"], "迟到的依赖进程错误")
    row = kvv.get_kvv_run(db, created["id"])
    assert row["status"] == "cancelled"
    assert row["current_stage"] == "已取消"
    assert row["error"] == "用户取消检测"


def test_kvv_bootstrap_preconfigures_retry_logger(tmp_path, monkeypatch):
    from app import kvv_bootstrap

    logger = logging.Logger("kimi_retry_test")
    monkeypatch.setattr(kvv_bootstrap.logging, "getLogger", lambda name=None: logger)
    monkeypatch.setenv("KVV_RETRY_LOG_DIR", str(tmp_path))

    kvv_bootstrap.configure_kimi_retry_logger()
    kvv_bootstrap.configure_kimi_retry_logger()

    assert len(logger.handlers) == 1
    handler = logger.handlers[0]
    assert isinstance(handler, logging.FileHandler)
    assert Path(handler.baseFilename) == tmp_path / "kimi_retry.log"
    handler.close()
