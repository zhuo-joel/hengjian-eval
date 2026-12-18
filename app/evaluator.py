import asyncio
import time
from typing import Any

from .db import Database, from_json, new_id, to_json, utcnow
from .kvv import kvv_gate_errors
from .metrics import benchmark_scores, build_judge_prompt, combine_scores, deterministic_scores, parse_judge_response
from .providers import ProviderError, chat_completion


ACTIVE_TASKS: set[asyncio.Task] = set()


def model_config(row: dict[str, Any]) -> dict[str, Any]:
    return {**row, "extra_body": from_json(row.get("extra_body"), {})}


def estimate_cost(config: dict[str, Any], prompt_tokens: int, completion_tokens: int) -> float:
    return (
        prompt_tokens * float(config.get("input_price") or 0) / 1_000_000
        + completion_tokens * float(config.get("output_price") or 0) / 1_000_000
    )


async def execute_run(db: Database, run_id: str) -> None:
    run = db.get("SELECT * FROM runs WHERE id = ?", (run_id,))
    if not run:
        return
    config = from_json(run["config"], {})
    items = db.query(
        "SELECT * FROM dataset_items WHERE dataset_id = ? ORDER BY position, id",
        (run["dataset_id"],),
    )
    model_ids = config.get("model_ids", [])
    if not model_ids or not items:
        db.execute(
            "UPDATE runs SET status = 'failed', error = ?, completed_at = ? WHERE id = ?",
            ("数据集或模型为空", utcnow(), run_id),
        )
        return
    placeholders = ",".join("?" for _ in model_ids)
    rows = db.query(f"SELECT * FROM models WHERE id IN ({placeholders})", model_ids)
    row_map = {row["id"]: row for row in rows}
    models = [model_config(row_map[model_id]) for model_id in model_ids if model_id in row_map]
    gate_errors = kvv_gate_errors(db, models)
    if gate_errors:
        db.execute(
            "UPDATE runs SET status = 'failed', error = ?, completed_at = ? WHERE id = ?",
            ("；".join(gate_errors), utcnow(), run_id),
        )
        return
    judge_row = db.get("SELECT * FROM models WHERE id = ?", (config.get("judge_model_id") or "",))
    judge = model_config(judge_row) if judge_row else None
    db.execute("UPDATE runs SET status = 'running', started_at = ? WHERE id = ?", (utcnow(), run_id))
    semaphore = asyncio.Semaphore(int(config.get("concurrency", 3)))

    async def evaluate_one(model: dict[str, Any], item: dict[str, Any]) -> None:
        async with semaphore:
            started = time.perf_counter()
            output = ""
            status = "success"
            error = ""
            judge_reason = ""
            prompt_tokens = 0
            completion_tokens = 0
            model_prompt_tokens = 0
            model_completion_tokens = 0
            judge_prompt_tokens = 0
            judge_completion_tokens = 0
            scores: dict[str, float] = {}
            try:
                response = await chat_completion(
                    model,
                    [
                        {"role": "system", "content": config.get("system_prompt", "")},
                        {"role": "user", "content": item["input"]},
                    ],
                    temperature=float(config.get("temperature", 0.2)),
                    max_tokens=int(config.get("max_tokens", 1024)),
                )
                output = response.content
                model_prompt_tokens = response.prompt_tokens
                model_completion_tokens = response.completion_tokens
                prompt_tokens += response.prompt_tokens
                completion_tokens += response.completion_tokens
                keywords = from_json(item.get("expected_keywords"), [])
                metadata = from_json(item.get("metadata"), {})
                scores = deterministic_scores(output, item["reference"], keywords, config.get("metrics", []))
                if "benchmark" in config.get("metrics", []):
                    scores.update(benchmark_scores(output, item["reference"], metadata))

                if "llm_judge" in config.get("metrics", []) and judge:
                    try:
                        judge_response = await chat_completion(
                            judge,
                            [{"role": "user", "content": build_judge_prompt(
                                {**item, "expected_keywords": keywords, "metadata": metadata}, output
                            )}],
                            temperature=0,
                            max_tokens=800,
                        )
                        judge_prompt_tokens = judge_response.prompt_tokens
                        judge_completion_tokens = judge_response.completion_tokens
                        prompt_tokens += judge_response.prompt_tokens
                        completion_tokens += judge_response.completion_tokens
                        judge_score, judge_reason = parse_judge_response(judge_response.content)
                        scores["llm_judge"] = judge_score
                    except (ProviderError, ValueError) as exc:
                        judge_reason = f"裁判评分未完成：{str(exc)[:300]}"
            except Exception as exc:
                status = "error"
                error = str(exc)[:500] or type(exc).__name__

            latency_ms = int((time.perf_counter() - started) * 1000)
            cost = estimate_cost(model, model_prompt_tokens, model_completion_tokens)
            if judge and judge_prompt_tokens + judge_completion_tokens:
                cost += estimate_cost(judge, judge_prompt_tokens, judge_completion_tokens)
            db.execute(
                """INSERT INTO results
                (id, run_id, model_id, model_name, provider, item_id, input, reference, category,
                 expected_keywords, output, score, metric_scores, latency_ms, prompt_tokens,
                 completion_tokens, cost, status, error, judge_reason, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    new_id("res"), run_id, model["id"], model["name"], model["provider"], item["id"],
                    item["input"], item["reference"], item["category"], item["expected_keywords"], output,
                    combine_scores(scores) if status == "success" else None, to_json(scores), latency_ms,
                    prompt_tokens, completion_tokens, cost, status, error, judge_reason, utcnow(),
                ),
            )

    try:
        await asyncio.gather(*(evaluate_one(model, item) for model in models for item in items))
        errors = db.scalar("SELECT COUNT(*) FROM results WHERE run_id = ? AND status = 'error'", (run_id,))
        status = "completed_with_errors" if errors else "completed"
        db.execute("UPDATE runs SET status = ?, completed_at = ? WHERE id = ?", (status, utcnow(), run_id))
    except Exception as exc:
        db.execute(
            "UPDATE runs SET status = 'failed', error = ?, completed_at = ? WHERE id = ?",
            (str(exc)[:500], utcnow(), run_id),
        )


def start_evaluation(db: Database, run_id: str) -> None:
    task = asyncio.create_task(execute_run(db, run_id))
    ACTIVE_TASKS.add(task)
    task.add_done_callback(ACTIVE_TASKS.discard)
