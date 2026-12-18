#!/usr/bin/env python3
"""用真实模型将已收集 Benchmark 翻译为中文并生成诊断期望要点。

示例：
    python scripts/translate_benchmarks.py --model-id <平台模型ID> --benchmark all --limit 1
    python scripts/translate_benchmarks.py --model-id <平台模型ID> --benchmark all --register

检查点按条保存；重复执行会跳过成功样本并 retry 未成功样本。只有完整官方 split
全部成功时才生成正式 zh-CN 数据集，--register 才会将其注册到平台。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.benchmarks import BENCHMARKS  # noqa: E402
from app.config import DB_PATH  # noqa: E402
from app.db import Database, from_json, to_json, utcnow  # noqa: E402
from app.translator import translate_item  # noqa: E402
from scripts.collect_benchmarks import register_dataset  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=["all", *BENCHMARKS], default="all")
    parser.add_argument("--model-id", required=True, help="平台中已配置的真实翻译模型 ID")
    parser.add_argument("--input-root", type=Path, default=ROOT / "data" / "benchmarks")
    parser.add_argument("--output-root", type=Path, default=ROOT / "data" / "benchmarks_zh")
    parser.add_argument("--concurrency", type=int, default=10, help="每个批次内的并发请求数，1-10")
    parser.add_argument("--batch-size", type=int, default=100, help="每批调度条数，1-100")
    parser.add_argument("--retries", type=int, default=3, help="每条样本最多尝试次数，1-5")
    parser.add_argument("--reasoning-effort", choices=["low", "high", "max"], default="low", help="Kimi K3 推理强度；翻译默认 low，原始 API 默认 max")
    parser.add_argument("--max-rpm", type=int, default=50, help="目标每分钟请求上限，1-600；运行时遇到 429 会自动降速")
    parser.add_argument("--timeout", type=int, default=600, help="单次翻译请求超时秒数，1-3600；长上下文默认600")
    parser.add_argument("--limit", type=int, default=None, help="每个数据集只处理前 N 条，用于真实冒烟验证")
    parser.add_argument("--register", action="store_true", help="完整 split 成功后注册为独立中文平台数据集")
    return parser.parse_args()


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def source_file(input_root: Path, benchmark_id: str) -> Path:
    paths = list((input_root / benchmark_id).glob("*-full-count*.jsonl"))
    if len(paths) != 1:
        raise ValueError(f"{benchmark_id} 需要且只能有一份全量英文 JSONL，实际为 {len(paths)} 份")
    return paths[0]


def load_checkpoint(path: Path, valid_rows: set[int]) -> dict[int, dict[str, Any]]:
    completed: dict[int, dict[str, Any]] = {}
    if not path.exists():
        return completed
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                source_row = int(item["metadata"]["source_row"])
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                # 进程中止可能造成末行不完整；对应来源行会在下次执行时重新处理。
                continue
            if source_row in valid_rows:
                completed[source_row] = item
    return completed


def usage_totals(items: list[dict[str, Any]]) -> dict[str, int]:
    prompt = 0
    completion = 0
    for item in items:
        usage = ((item.get("metadata") or {}).get("translation") or {}).get("usage") or {}
        prompt += int(usage.get("prompt_tokens") or 0)
        completion += int(usage.get("completion_tokens") or 0)
    return {"prompt_tokens": prompt, "completion_tokens": completion}


def estimated_cost(config: dict[str, Any], usage: dict[str, int]) -> float:
    return round(
        usage["prompt_tokens"] * float(config.get("input_price") or 0) / 1_000_000
        + usage["completion_tokens"] * float(config.get("output_price") or 0) / 1_000_000,
        6,
    )


def update_status(status: dict[str, Any], output_root: Path) -> None:
    status["updated_at"] = now()
    datasets = status["datasets"].values()
    status["totals"] = {
        "expected": sum(int(row.get("expected") or 0) for row in datasets),
        "completed": sum(int(row.get("completed") or 0) for row in datasets),
        "failed_this_run": sum(int(row.get("failed_this_run") or 0) for row in datasets),
        "prompt_tokens": sum(int(row.get("prompt_tokens") or 0) for row in datasets),
        "completion_tokens": sum(int(row.get("completion_tokens") or 0) for row in datasets),
    }
    atomic_json(output_root / "translation-status.json", status)


class RequestPacer:
    """跨并发任务共享的自适应请求节流器。

    按固定最小间隔发射请求；遇到 429 时自动放慢间隔，成功后缓慢恢复到目标速率。
    """

    def __init__(self, max_rpm: int):
        self.min_interval = 60.0 / max_rpm
        self.max_interval = max(self.min_interval, 6.0)  # 最低不低于 10 RPM
        self.interval = self.min_interval
        self._lock = asyncio.Lock()
        self._next_at = 0.0

    @property
    def current_rpm(self) -> int:
        return int(round(60.0 / self.interval))

    def penalize(self) -> None:
        self.interval = min(self.max_interval, self.interval * 1.15)

    def reward(self) -> None:
        self.interval = max(self.min_interval, self.interval * 0.99)

    async def wait(self) -> None:
        async with self._lock:
            now = time.monotonic()
            if now < self._next_at:
                await asyncio.sleep(self._next_at - now)
                now = self._next_at
            self._next_at = now + self.interval


def is_rate_limit_error(exc: Exception) -> bool:
    message = str(exc)
    return "429" in message or "RPM" in message or "rate limit" in message.lower()


async def translate_with_retries(
    config: dict[str, Any],
    item: dict[str, Any],
    model_id: str,
    retries: int,
    semaphore: asyncio.Semaphore,
    pacer: RequestPacer,
) -> dict[str, Any]:
    source_row = int(item["metadata"]["source_row"])
    async with semaphore:
        for attempt in range(1, retries + 1):
            await pacer.wait()
            try:
                translated, response = await translate_item(
                    config, item, model_id=model_id, model_name=str(config.get("name") or model_id),
                )
                pacer.reward()
                return {"source_row": source_row, "item": translated, "attempts": attempt}
            except Exception as exc:
                if is_rate_limit_error(exc):
                    pacer.penalize()
                if attempt >= retries:
                    return {
                        "source_row": source_row,
                        "error": f"{type(exc).__name__}: {str(exc)[:500]}",
                        "attempts": attempt,
                    }
                if is_rate_limit_error(exc):
                    # 限流退避需要明显长于普通错误，避免重试立即再次触发 RPM。
                    await asyncio.sleep(min(90.0, 15.0 * attempt) + random.uniform(0, 3))
                else:
                    await asyncio.sleep(min(30.0, 2.0 ** attempt) + random.uniform(0, 1))
    raise AssertionError("unreachable")


def batched(items: list[dict[str, Any]], size: int):
    for start in range(0, len(items), size):
        yield items[start:start + size]


async def translate_benchmark(
    spec_id: str,
    args: argparse.Namespace,
    config: dict[str, Any],
    status: dict[str, Any],
) -> dict[str, Any]:
    spec = BENCHMARKS[spec_id]
    source_path = source_file(args.input_root, spec_id)
    source_items: list[dict[str, Any]] = []
    with source_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            if args.limit is not None and len(source_items) >= args.limit:
                break
            source_items.append(item)
    valid_rows = {int(item["metadata"]["source_row"]) for item in source_items}
    expected = len(source_items)
    checkpoint_dir = args.output_root / ".checkpoints" / spec_id
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"{spec.split}.checkpoint.jsonl"
    failure_path = checkpoint_dir / f"{spec.split}.failures.jsonl"
    completed = load_checkpoint(checkpoint_path, valid_rows)
    pending = [item for item in source_items if int(item["metadata"]["source_row"]) not in completed]
    usage = usage_totals(list(completed.values()))
    failed_this_run = 0
    summary = status["datasets"][spec_id]
    summary.update({
        "expected": expected,
        "completed": len(completed),
        "failed_this_run": 0,
        "state": "running",
        **usage,
    })
    update_status(status, args.output_root)
    print(f"开始 {spec_id}：目标 {expected}，已完成 {len(completed)}，待处理 {len(pending)}", flush=True)

    semaphore = asyncio.Semaphore(args.concurrency)
    pacer = RequestPacer(args.max_rpm)
    with checkpoint_path.open("a", encoding="utf-8") as checkpoint, failure_path.open("a", encoding="utf-8") as failures:
        for batch in batched(pending, args.batch_size):
            tasks = [
                asyncio.create_task(translate_with_retries(
                    config, item, args.model_id, args.retries, semaphore, pacer,
                ))
                for item in batch
            ]
            for task in asyncio.as_completed(tasks):
                result = await task
                source_row = result["source_row"]
                if "item" in result:
                    translated = result["item"]
                    checkpoint.write(f"{to_json(translated)}\n")
                    checkpoint.flush()
                    completed[source_row] = translated
                else:
                    failed_this_run += 1
                    failures.write(f"{to_json({**result, 'benchmark_id': spec_id, 'failed_at': now()})}\n")
                    failures.flush()
                usage = usage_totals([completed[source_row]]) if "item" in result else usage
                if "item" in result:
                    summary["prompt_tokens"] += usage["prompt_tokens"]
                    summary["completion_tokens"] += usage["completion_tokens"]
                summary["completed"] = len(completed)
                summary["failed_this_run"] = failed_this_run
                summary["pending"] = expected - len(completed)
                summary["current_rpm"] = pacer.current_rpm
                if len(completed) % 10 == 0 or "item" not in result:
                    summary["estimated_cost_cny"] = estimated_cost(config, {
                        "prompt_tokens": summary["prompt_tokens"],
                        "completion_tokens": summary["completion_tokens"],
                    })
                    update_status(status, args.output_root)
                    print(
                        f"进度 {spec_id}：{len(completed)}/{expected}，本次失败 {failed_this_run}，当前限速 {pacer.current_rpm} RPM",
                        flush=True,
                    )

    is_complete = len(completed) == expected
    summary["pending"] = expected - len(completed)
    summary["estimated_cost_cny"] = estimated_cost(config, {
        "prompt_tokens": summary["prompt_tokens"],
        "completion_tokens": summary["completion_tokens"],
    })
    if not is_complete:
        summary["state"] = "incomplete"
        update_status(status, args.output_root)
        return summary

    if args.limit is not None:
        summary["state"] = "smoke_completed"
        update_status(status, args.output_root)
        print(f"冒烟完成 {spec_id}：{expected} 条", flush=True)
        return summary

    target_dir = args.output_root / spec_id
    target_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{spec.split}-full-count{expected}.zh-CN"
    data_path = target_dir / f"{stem}.jsonl"
    temporary = data_path.with_suffix(".jsonl.tmp")
    ordered = [completed[row] for row in sorted(valid_rows)]
    with temporary.open("w", encoding="utf-8") as handle:
        for item in ordered:
            handle.write(f"{to_json(item)}\n")
    temporary.replace(data_path)

    source_manifest_path = source_path.with_name(source_path.stem + ".manifest.json")
    metadata = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    metadata.pop("platform_dataset_id", None)
    metadata.pop("registered_locally", None)
    metadata.update({
        "locale": "zh-CN",
        "collection_scope": "full",
        "is_complete": True,
        "imported_count": expected,
        "collected_at": now(),
        "translation": {
            "model_id": args.model_id,
            "model": config.get("model"),
            "provider": config.get("provider"),
            "schema_version": 1,
            "machine_generated": True,
            "expected_keywords_source": "model_generated_diagnostic",
            "reasoning_effort": config.get("reasoning_effort"),
            "per_item_effort_preserved": True,
            "prompt_tokens": summary["prompt_tokens"],
            "completion_tokens": summary["completion_tokens"],
            "estimated_cost_cny": summary["estimated_cost_cny"],
        },
        "score_scope": f"{metadata.get('score_scope') or '诊断评分'}；中文机器翻译衍生集，非官方榜单成绩",
    })
    dataset_id = register_dataset(spec_id, ordered, metadata) if args.register else None
    if dataset_id:
        metadata["platform_dataset_id"] = dataset_id
        metadata["registered_locally"] = True
    atomic_json(target_dir / f"{stem}.manifest.json", metadata)
    summary.update({
        "state": "completed",
        "data": str(data_path),
        "dataset_id": dataset_id,
    })
    update_status(status, args.output_root)
    print(f"完成 {spec_id}：{expected} 条，平台数据集 {dataset_id or '未注册'}", flush=True)
    return summary


async def main() -> int:
    args = parse_args()
    if not 1 <= args.concurrency <= 10 or not 1 <= args.batch_size <= 100:
        print("错误：concurrency 必须为1-10，batch-size 必须为1-100", file=sys.stderr)
        return 2
    if not 1 <= args.retries <= 5 or (args.limit is not None and args.limit < 1):
        print("错误：retries 必须为1-5，limit 必须为正数", file=sys.stderr)
        return 2
    if not 1 <= args.timeout <= 3600:
        print("错误：timeout 必须为1-3600秒", file=sys.stderr)
        return 2
    if not 1 <= args.max_rpm <= 600:
        print("错误：max-rpm 必须为1-600", file=sys.stderr)
        return 2
    db = Database(DB_PATH)
    row = db.get("SELECT * FROM models WHERE id = ?", (args.model_id,))
    if not row:
        print(f"错误：翻译模型 {args.model_id} 不存在", file=sys.stderr)
        return 2
    config = {
        **row,
        "extra_body": from_json(row.get("extra_body"), {}),
        "timeout_seconds": args.timeout,
        "reasoning_effort": args.reasoning_effort,
    }
    if config.get("provider") == "mock" or not config.get("enabled"):
        print("错误：翻译任务必须使用已启用的真实模型", file=sys.stderr)
        return 2

    selected = list(BENCHMARKS) if args.benchmark == "all" else [args.benchmark]
    args.output_root.mkdir(parents=True, exist_ok=True)
    status = {
        "state": "running",
        "model_id": args.model_id,
        "model": config.get("model"),
        "locale": "zh-CN",
        "scope": "smoke" if args.limit is not None else "full",
        "reasoning_effort": args.reasoning_effort,
        "concurrency": args.concurrency,
        "batch_size": args.batch_size,
        "max_rpm": args.max_rpm,
        "started_at": now(),
        "current_benchmark": "",
        "datasets": {
            spec_id: {
                "expected": min(args.limit, BENCHMARKS[spec_id].total_rows) if args.limit is not None else BENCHMARKS[spec_id].total_rows,
                "completed": 0,
                "failed_this_run": 0,
                "state": "pending",
                "prompt_tokens": 0,
                "completion_tokens": 0,
            }
            for spec_id in selected
        },
    }
    update_status(status, args.output_root)
    incomplete = False
    for spec_id in selected:
        status["current_benchmark"] = spec_id
        try:
            result = await translate_benchmark(spec_id, args, config, status)
            incomplete = incomplete or result["state"] == "incomplete"
        except Exception as exc:
            incomplete = True
            status["datasets"][spec_id].update({
                "state": "error",
                "error": f"{type(exc).__name__}: {str(exc)[:500]}",
            })
            update_status(status, args.output_root)
            print(f"失败 {spec_id}：{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
    status["current_benchmark"] = ""
    status["state"] = "incomplete" if incomplete else ("smoke_completed" if args.limit is not None else "completed")
    status["completed_at"] = now()
    update_status(status, args.output_root)
    print(json.dumps({"state": status["state"], "totals": status["totals"]}, ensure_ascii=False), flush=True)
    return 1 if incomplete else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
