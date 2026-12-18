import csv
import io
import json
import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles

from . import __version__, benchmarks
from .config import BASE_DIR, DB_PATH, MAX_UPLOAD_BYTES, SEED_DEMO, STATIC_DIR
from .db import Database, from_json, new_id, to_json, utcnow
from .evaluator import model_config, start_evaluation
from .kvv import (
    KvvError,
    cancel_kvv_run,
    create_kvv_run as create_kvv_record,
    defaults_for,
    execute_kvv_run,
    get_kvv_run,
    is_kimi_model,
    kvv_gate_errors,
    kvv_status,
    recover_kvv_runs,
    retry_kvv_run,
    serialize_kvv_detailed_report,
    serialize_kvv_run,
    start_kvv,
    submit_deepswe,
    tail_log,
)
from .providers import PRESET_MAP, PROVIDER_PRESETS, ProviderError, chat_completion
from .report import (
    build_csv_report,
    build_html_report,
    build_json_report,
    build_kvv_html_report,
    build_kvv_markdown_report,
    build_markdown_report,
    normalize_result,
    summarize_results,
)
from .schemas import (
    BenchmarkImport, DatasetCreate, DatasetItemInput, KvvExternalResult, KvvRunCreate,
    ModelCreate, ModelTestRequest, ModelUpdate, RunCreate,
)
from .seed import seed_demo

load_dotenv(BASE_DIR / ".env")


def public_model(row: dict[str, Any], db: Database | None = None) -> dict[str, Any]:
    preset = PRESET_MAP.get(row["provider"], {})
    env_key = preset.get("env_key", "")
    local_key = bool(row.get("api_key"))
    env_configured = bool(env_key and os.getenv(env_key))
    result = {
        "id": row["id"],
        "name": row["name"],
        "provider": row["provider"],
        "provider_name": preset.get("name", row["provider"]),
        "model": row["model"],
        "base_url": row["base_url"],
        "input_price": row["input_price"],
        "output_price": row["output_price"],
        "enabled": bool(row["enabled"]),
        "extra_body": from_json(row.get("extra_body"), {}),
        "created_at": row["created_at"],
        "has_api_key": local_key or env_configured,
        "key_source": "local" if local_key else "environment" if env_configured else None,
    }
    result["requires_kvv"] = is_kimi_model(row)
    result["kvv"] = kvv_status(db, row) if db and result["requires_kvv"] else None
    return result


def run_progress(db: Database, row: dict[str, Any]) -> dict[str, Any]:
    config = from_json(row["config"], {})
    total = db.scalar("SELECT COUNT(*) FROM dataset_items WHERE dataset_id = ?", (row["dataset_id"],)) * len(config.get("model_ids", []))
    completed = db.scalar("SELECT COUNT(*) FROM results WHERE run_id = ?", (row["id"],))
    return {
        **row,
        "config": config,
        "total_results": total,
        "completed_results": completed,
        "progress": round(completed / total * 100, 1) if total else 0,
    }


def get_run_or_404(db: Database, run_id: str) -> dict[str, Any]:
    row = db.get("SELECT * FROM runs WHERE id = ?", (run_id,))
    if not row:
        raise HTTPException(404, "评测任务不存在")
    return row


def insert_dataset(db: Database, payload: DatasetCreate) -> dict[str, Any]:
    dataset_id = new_id("ds")
    now = utcnow()
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO datasets (id, name, description, metadata, created_at) VALUES (?, ?, ?, ?, ?)",
            (dataset_id, payload.name.strip(), payload.description.strip(), to_json(payload.metadata), now),
        )
        for position, item in enumerate(payload.items):
            conn.execute(
                """INSERT INTO dataset_items
                (id, dataset_id, input, reference, expected_keywords, category, metadata, position)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    new_id("item"), dataset_id, item.input, item.reference,
                    to_json(item.expected_keywords), item.category.strip() or "默认",
                    to_json(item.metadata), position,
                ),
            )
    row = db.get("SELECT * FROM datasets WHERE id = ?", (dataset_id,)) or {}
    return {**row, "metadata": from_json(row.get("metadata"), {})}


def parse_upload(content: bytes, filename: str) -> list[dict[str, Any]]:
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise HTTPException(400, "文件必须使用 UTF-8 编码") from None
    suffix = Path(filename).suffix.lower()
    try:
        if suffix == ".json":
            payload = json.loads(text)
            rows = payload.get("items") if isinstance(payload, dict) else payload
            if not isinstance(rows, list):
                raise ValueError("JSON 顶层必须是数组，或包含 items 数组")
            return rows
        if suffix in {".jsonl", ".ndjson"}:
            return [json.loads(line) for line in text.splitlines() if line.strip()]
        if suffix == ".csv":
            rows = []
            for row in csv.DictReader(io.StringIO(text)):
                keywords = re.split(r"[|，、;；]", row.get("expected_keywords", ""))
                rows.append({
                    "input": row.get("input", ""),
                    "reference": row.get("reference", ""),
                    "expected_keywords": [value.strip() for value in keywords if value.strip()],
                    "category": row.get("category") or "默认",
                })
            return rows
    except (json.JSONDecodeError, ValueError) as exc:
        raise HTTPException(400, f"文件解析失败：{exc}") from None
    raise HTTPException(400, "仅支持 .json、.jsonl、.ndjson 或 .csv 文件")


def create_app(
    database: Database | None = None,
    with_demo: bool | None = None,
    kvv_executor: Any = None,
) -> FastAPI:
    app = FastAPI(
        title="衡鉴 · 国产大模型评测平台",
        version=__version__,
        description="参考 Opik 的评测理念，面向国产大模型的轻量、自托管评测工作台。",
    )
    db = database or Database(DB_PATH)
    db.init()
    should_seed = SEED_DEMO if with_demo is None else with_demo
    if should_seed:
        seed_demo(db)
    recover_kvv_runs(db)
    app.state.db = db
    app.state.kvv_executor = kvv_executor or execute_kvv_run
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    def get_db(request: Request) -> Database:
        return request.app.state.db

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    async def health():
        return {"status": "ok", "version": __version__, "name": "衡鉴"}

    @app.get("/api/providers")
    async def providers():
        return {"items": PROVIDER_PRESETS}

    @app.get("/api/overview")
    async def overview(request: Request):
        db = get_db(request)
        recent = db.query("SELECT * FROM runs ORDER BY created_at DESC LIMIT 5")
        recent_runs = []
        for row in recent:
            results = db.query("SELECT * FROM results WHERE run_id = ?", (row["id"],))
            recent_runs.append({**run_progress(db, row), "summary": summarize_results(results)})
        category_rows = db.query(
            "SELECT category, AVG(score) AS average_score, COUNT(score) AS scored_count FROM results WHERE score IS NOT NULL GROUP BY category ORDER BY average_score DESC"
        )
        return {
            "models": db.scalar("SELECT COUNT(*) FROM models"),
            "datasets": db.scalar("SELECT COUNT(*) FROM datasets"),
            "runs": db.scalar("SELECT COUNT(*) FROM runs"),
            "results": db.scalar("SELECT COUNT(*) FROM results"),
            "average_score": db.scalar("SELECT ROUND(AVG(score), 2) FROM results WHERE score IS NOT NULL", default=None),
            "recent_runs": recent_runs,
            "category_scores": category_rows,
        }

    @app.get("/api/models")
    async def list_models(request: Request):
        rows = get_db(request).query("SELECT * FROM models ORDER BY created_at, id")
        db = get_db(request)
        return {"items": [public_model(row, db) for row in rows]}

    @app.post("/api/models", status_code=201)
    async def create_model(payload: ModelCreate, request: Request):
        if payload.provider not in PRESET_MAP:
            raise HTTPException(400, "不支持的 Provider")
        preset = PRESET_MAP[payload.provider]
        base_url = payload.base_url.strip() or preset["base_url"]
        if payload.provider not in {"mock"} and not base_url:
            raise HTTPException(400, "请填写 API Base URL")
        model_id = new_id("model")
        get_db(request).execute(
            """INSERT INTO models
            (id, name, provider, model, base_url, api_key, input_price, output_price, enabled, extra_body, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)""",
            (
                model_id, payload.name.strip(), payload.provider, payload.model.strip(), base_url,
                payload.api_key.strip(), payload.input_price, payload.output_price,
                to_json(payload.extra_body), utcnow(),
            ),
        )
        row = get_db(request).get("SELECT * FROM models WHERE id = ?", (model_id,))
        return public_model(row, get_db(request))

    @app.put("/api/models/{model_id}")
    async def update_model(model_id: str, payload: ModelUpdate, request: Request):
        db = get_db(request)
        row = db.get("SELECT * FROM models WHERE id = ?", (model_id,))
        if not row:
            raise HTTPException(404, "模型配置不存在")
        if payload.provider not in PRESET_MAP:
            raise HTTPException(400, "不支持的 Provider")
        preset = PRESET_MAP[payload.provider]
        base_url = payload.base_url.strip() or preset["base_url"]
        if payload.provider not in {"mock"} and not base_url:
            raise HTTPException(400, "请填写 API Base URL")
        api_key = "" if payload.clear_api_key else payload.api_key.strip() or row["api_key"]
        db.execute(
            """UPDATE models SET name = ?, provider = ?, model = ?, base_url = ?, api_key = ?,
            input_price = ?, output_price = ?, extra_body = ? WHERE id = ?""",
            (
                payload.name.strip(), payload.provider, payload.model.strip(), base_url, api_key,
                payload.input_price, payload.output_price, to_json(payload.extra_body), model_id,
            ),
        )
        updated = db.get("SELECT * FROM models WHERE id = ?", (model_id,))
        return public_model(updated, db)

    @app.delete("/api/models/{model_id}", status_code=204)
    async def delete_model(model_id: str, request: Request):
        db = get_db(request)
        if not db.get("SELECT id FROM models WHERE id = ?", (model_id,)):
            raise HTTPException(404, "模型配置不存在")
        db.execute("DELETE FROM models WHERE id = ?", (model_id,))
        return Response(status_code=204)

    @app.post("/api/models/{model_id}/test")
    async def test_model(model_id: str, payload: ModelTestRequest, request: Request):
        row = get_db(request).get("SELECT * FROM models WHERE id = ?", (model_id,))
        if not row:
            raise HTTPException(404, "模型配置不存在")
        try:
            result = await chat_completion(
                model_config(row), [{"role": "user", "content": payload.prompt}], max_tokens=512,
            )
        except ProviderError as exc:
            raise HTTPException(400, str(exc)) from None
        return {
            "content": result.content, "latency_ms": result.latency_ms,
            "prompt_tokens": result.prompt_tokens, "completion_tokens": result.completion_tokens,
        }

    @app.get("/api/kvv/defaults")
    async def kvv_defaults(request: Request, model_id: str, profile: str = "auto"):
        db = get_db(request)
        model = db.get("SELECT * FROM models WHERE id = ?", (model_id,))
        if not model:
            raise HTTPException(404, "模型配置不存在")
        if not is_kimi_model(model):
            raise HTTPException(400, "该模型不属于 Kimi KVV 准入范围")
        try:
            return defaults_for(model, profile)
        except KvvError as exc:
            raise HTTPException(400, str(exc)) from None

    @app.get("/api/kvv/runs")
    async def list_kvv_runs(request: Request, model_id: str = ""):
        db = get_db(request)
        if model_id:
            rows = db.query("SELECT * FROM kvv_runs WHERE model_id = ? ORDER BY created_at DESC, rowid DESC", (model_id,))
        else:
            rows = db.query("SELECT * FROM kvv_runs ORDER BY created_at DESC, rowid DESC")
        return {"items": [serialize_kvv_run(db, row) for row in rows]}

    @app.post("/api/kvv/runs", status_code=202)
    async def create_kvv_run(payload: KvvRunCreate, request: Request):
        db = get_db(request)
        model = db.get("SELECT * FROM models WHERE id = ?", (payload.model_id,))
        if not model:
            raise HTTPException(404, "模型配置不存在")
        judge = None
        if payload.judge_model_id:
            judge = db.get("SELECT * FROM models WHERE id = ?", (payload.judge_model_id,))
            if not judge:
                raise HTTPException(400, "BEAM 裁判模型不存在")
        try:
            run_id = create_kvv_record(db, model, judge, payload)
        except KvvError as exc:
            raise HTTPException(400, str(exc)) from None
        start_kvv(db, run_id, request.app.state.kvv_executor)
        return serialize_kvv_run(db, get_kvv_run(db, run_id))

    @app.get("/api/kvv/runs/{run_id}")
    async def kvv_run_detail(run_id: str, request: Request):
        row = get_kvv_run(get_db(request), run_id)
        if not row:
            raise HTTPException(404, "KVV 检测任务不存在")
        return serialize_kvv_run(get_db(request), row)

    @app.post("/api/kvv/runs/{run_id}/retry", status_code=202)
    async def retry_kvv(run_id: str, request: Request):
        db = get_db(request)
        row = get_kvv_run(db, run_id)
        if not row:
            raise HTTPException(404, "KVV 检测任务不存在")
        model = db.get("SELECT * FROM models WHERE id = ?", (row["model_id"],))
        if not model:
            raise HTTPException(400, "模型配置已删除，不能续跑")
        try:
            retry_kvv_run(db, row, model)
        except KvvError as exc:
            raise HTTPException(400, str(exc)) from None
        start_kvv(db, run_id, request.app.state.kvv_executor)
        return serialize_kvv_run(db, get_kvv_run(db, run_id))

    @app.post("/api/kvv/runs/{run_id}/cancel")
    async def cancel_kvv(run_id: str, request: Request):
        db = get_db(request)
        row = get_kvv_run(db, run_id)
        if not row:
            raise HTTPException(404, "KVV 检测任务不存在")
        try:
            cancel_kvv_run(db, row)
        except KvvError as exc:
            raise HTTPException(400, str(exc)) from None
        return serialize_kvv_run(db, get_kvv_run(db, run_id))

    @app.post("/api/kvv/runs/{run_id}/deepswe")
    async def submit_kvv_deepswe(run_id: str, payload: KvvExternalResult, request: Request):
        db = get_db(request)
        row = get_kvv_run(db, run_id)
        if not row:
            raise HTTPException(404, "KVV 检测任务不存在")
        model = db.get("SELECT * FROM models WHERE id = ?", (row["model_id"],))
        if not model:
            raise HTTPException(400, "模型配置已删除，不能提交凭证")
        try:
            submit_deepswe(db, row, model, payload)
        except KvvError as exc:
            raise HTTPException(400, str(exc)) from None
        return serialize_kvv_run(db, get_kvv_run(db, run_id))

    @app.get("/api/kvv/runs/{run_id}/logs/{stage_id}")
    async def kvv_stage_log(run_id: str, stage_id: str, request: Request, tail: int = 200):
        db = get_db(request)
        stage = db.get("SELECT * FROM kvv_stages WHERE id = ? AND run_id = ?", (stage_id, run_id))
        if not stage:
            raise HTTPException(404, "KVV 阶段不存在")
        tail = max(1, min(tail, 1000))
        return {"stage_id": stage_id, "content": tail_log(stage["log_path"], tail)}

    @app.get("/api/kvv/runs/{run_id}/export/{export_format}")
    async def export_kvv_run(run_id: str, export_format: str, request: Request):
        db = get_db(request)
        row = get_kvv_run(db, run_id)
        if not row:
            raise HTTPException(404, "KVV 检测任务不存在")
        report = serialize_kvv_run(db, row)
        if export_format in {"html", "md", "markdown"}:
            report = serialize_kvv_detailed_report(db, row)
        filename = f"hengjian-{run_id}.{export_format}"
        if export_format == "html":
            return HTMLResponse(
                build_kvv_html_report(report),
                headers={"Content-Disposition": f'attachment; filename="{filename}"'},
            )
        if export_format in {"md", "markdown"}:
            return PlainTextResponse(
                build_kvv_markdown_report(report), media_type="text/markdown; charset=utf-8",
                headers={"Content-Disposition": f'attachment; filename="hengjian-{run_id}.md"'},
            )
        if export_format == "json":
            return JSONResponse(
                content=report,
                headers={"Content-Disposition": f'attachment; filename="{filename}"'},
            )
        raise HTTPException(400, "支持 html、md 或 json 格式")

    @app.get("/api/benchmarks")
    async def list_public_benchmarks():
        return {"items": benchmarks.benchmark_list()}

    @app.post("/api/benchmarks/{benchmark_id}/import", status_code=201)
    async def import_public_benchmark(benchmark_id: str, payload: BenchmarkImport, request: Request):
        spec = benchmarks.get_benchmark(benchmark_id)
        if not spec:
            raise HTTPException(404, "公开 Benchmark 不存在")
        try:
            rows, total = await benchmarks.fetch_rows(spec, count=payload.count, offset=payload.offset)
            items = benchmarks.build_items(spec, rows, offset=payload.offset)
        except (benchmarks.BenchmarkError, KeyError, TypeError, ValueError) as exc:
            raise HTTPException(502, f"公开数据下载或转换失败：{str(exc)[:500]}") from None
        start = payload.offset + 1
        end = payload.offset + len(items)
        dataset = DatasetCreate(
            name=payload.name.strip() or f"{spec.name} · {spec.split} · {start}-{end}",
            description=spec.description,
            items=items,
            metadata=benchmarks.dataset_metadata(
                spec, offset=payload.offset, count=len(items), total=total,
            ),
        )
        return insert_dataset(get_db(request), dataset)

    @app.get("/api/datasets")
    async def list_datasets(request: Request):
        rows = get_db(request).query(
            """SELECT d.*, COUNT(i.id) AS item_count FROM datasets d
            LEFT JOIN dataset_items i ON d.id = i.dataset_id GROUP BY d.id ORDER BY d.created_at DESC"""
        )
        return {"items": [
            {**row, "metadata": from_json(row.get("metadata"), {})} for row in rows
        ]}

    @app.post("/api/datasets", status_code=201)
    async def create_dataset(payload: DatasetCreate, request: Request):
        return insert_dataset(get_db(request), payload)

    @app.post("/api/datasets/import", status_code=201)
    async def import_dataset(
        request: Request,
        file: UploadFile = File(...),
        name: str = Form(default=""),
        description: str = Form(default=""),
    ):
        content = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "文件不能超过 2 MB")
        rows = parse_upload(content, file.filename or "")
        try:
            items = [DatasetItemInput.model_validate(row) for row in rows]
            payload = DatasetCreate(
                name=name.strip() or Path(file.filename or "导入数据集").stem,
                description=description,
                items=items,
            )
        except ValueError as exc:
            raise HTTPException(422, f"数据校验失败：{exc}") from None
        return insert_dataset(get_db(request), payload)

    @app.get("/api/datasets/{dataset_id}")
    async def dataset_detail(
        dataset_id: str,
        request: Request,
        offset: int = Query(default=0, ge=0),
        limit: int = Query(default=100, ge=1, le=500),
    ):
        db = get_db(request)
        row = db.get("SELECT * FROM datasets WHERE id = ?", (dataset_id,))
        if not row:
            raise HTTPException(404, "数据集不存在")
        item_count = db.scalar("SELECT COUNT(*) FROM dataset_items WHERE dataset_id = ?", (dataset_id,))
        items = db.query(
            "SELECT * FROM dataset_items WHERE dataset_id = ? ORDER BY position, id LIMIT ? OFFSET ?",
            (dataset_id, limit, offset),
        )
        return {
            **row,
            "metadata": from_json(row.get("metadata"), {}),
            "item_count": item_count,
            "offset": offset,
            "limit": limit,
            "has_more": offset + len(items) < item_count,
            "items": [
                {**item, "expected_keywords": from_json(item["expected_keywords"], []),
                 "metadata": from_json(item["metadata"], {})}
                for item in items
            ],
        }

    @app.get("/api/runs")
    async def list_runs(request: Request):
        db = get_db(request)
        rows = db.query("SELECT * FROM runs ORDER BY created_at DESC")
        items = []
        for row in rows:
            results = db.query("SELECT * FROM results WHERE run_id = ?", (row["id"],))
            items.append({**run_progress(db, row), "summary": summarize_results(results)})
        return {"items": items}

    @app.post("/api/runs", status_code=202)
    async def create_run(payload: RunCreate, request: Request):
        db = get_db(request)
        dataset = db.get("SELECT * FROM datasets WHERE id = ?", (payload.dataset_id,))
        if not dataset:
            raise HTTPException(404, "数据集不存在")
        item_count = db.scalar("SELECT COUNT(*) FROM dataset_items WHERE dataset_id = ?", (payload.dataset_id,))
        if not item_count:
            raise HTTPException(400, "数据集没有样本")
        rows = db.query("SELECT * FROM models")
        available = {row["id"] for row in rows}
        missing = set(payload.model_ids) - available
        if missing:
            raise HTTPException(400, "部分模型配置不存在，请刷新后重试")
        selected_models = [row for row in rows if row["id"] in payload.model_ids]
        gate_errors = kvv_gate_errors(db, selected_models)
        if gate_errors:
            raise HTTPException(409, "；".join(gate_errors))
        if "llm_judge" in payload.metrics:
            if not payload.judge_model_id:
                raise HTTPException(400, "启用裁判评分时必须选择裁判模型")
            if payload.judge_model_id not in available:
                raise HTTPException(400, "裁判模型不存在")
        run_id = new_id("run")
        config = payload.model_dump(mode="json")
        db.execute(
            """INSERT INTO runs (id, name, dataset_id, dataset_name, config, status, created_at)
            VALUES (?, ?, ?, ?, ?, 'pending', ?)""",
            (run_id, payload.name.strip(), payload.dataset_id, dataset["name"], to_json(config), utcnow()),
        )
        start_evaluation(db, run_id)
        return run_progress(db, db.get("SELECT * FROM runs WHERE id = ?", (run_id,)))

    @app.get("/api/runs/{run_id}")
    async def run_detail(run_id: str, request: Request):
        db = get_db(request)
        row = get_run_or_404(db, run_id)
        results = db.query(
            "SELECT * FROM results WHERE run_id = ? ORDER BY model_id, item_id", (run_id,),
        )
        return {
            **run_progress(db, row),
            "summary": summarize_results(results),
            "results": [normalize_result(result) for result in results],
        }

    @app.get("/api/runs/{run_id}/export/{export_format}")
    async def export_run(run_id: str, export_format: str, request: Request):
        db = get_db(request)
        row = get_run_or_404(db, run_id)
        results = db.query("SELECT * FROM results WHERE run_id = ? ORDER BY model_id, item_id", (run_id,))
        filename = f"hengjian-{run_id}.{export_format}"
        if export_format == "html":
            return HTMLResponse(
                build_html_report(row, results),
                headers={"Content-Disposition": f'attachment; filename="{filename}"'},
            )
        if export_format in {"md", "markdown"}:
            return PlainTextResponse(
                build_markdown_report(row, results), media_type="text/markdown; charset=utf-8",
                headers={"Content-Disposition": f'attachment; filename="hengjian-{run_id}.md"'},
            )
        if export_format == "json":
            return JSONResponse(
                content=json.loads(build_json_report(row, results)),
                headers={"Content-Disposition": f'attachment; filename="{filename}"'},
            )
        if export_format == "csv":
            return PlainTextResponse(
                build_csv_report(results), media_type="text/csv; charset=utf-8",
                headers={"Content-Disposition": f'attachment; filename="{filename}"'},
            )
        raise HTTPException(400, "支持 html、md、json 或 csv 格式")

    return app


app = create_app()
