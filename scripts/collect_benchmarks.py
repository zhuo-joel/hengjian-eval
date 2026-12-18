#!/usr/bin/env python3
"""将公开 Benchmark 按官方 split 收集为衡鉴兼容的 JSONL 与清单。

示例：
    python scripts/collect_benchmarks.py --list
    python scripts/collect_benchmarks.py --benchmark gsm8k --count 50
    python scripts/collect_benchmarks.py --benchmark all --count 20 --offset 0
    python scripts/collect_benchmarks.py --benchmark all --count 50 --backend parquet

默认 auto 优先通过 HF_ENDPOINT（默认 hf-mirror.com）读取 Parquet，失败再回退
Dataset Server；也可用 HF_DATASETS_SERVER_URL 指定兼容的 rows 服务。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.benchmarks import (  # noqa: E402
    BENCHMARKS,
    MAX_IMPORT_COUNT,
    BenchmarkError,
    build_items,
    dataset_metadata,
    fetch_rows,
)
from app.db import to_json  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=["all", *BENCHMARKS], default="all")
    parser.add_argument("--count", type=int, default=50, help=f"每个数据集收集条数，1-{MAX_IMPORT_COUNT}")
    parser.add_argument("--offset", type=int, default=0, help="官方 split 内的零起始偏移量")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "benchmarks")
    parser.add_argument("--base-url", default=None, help="可选的 Dataset Server 兼容服务地址，强制走 rows")
    parser.add_argument("--backend", choices=["auto", "parquet", "rows"], default=None, help="下载通道，默认读取 HF_DOWNLOAD_BACKEND 或 auto")
    parser.add_argument("--endpoint", default=None, help="Parquet 镜像地址，默认读取 HF_ENDPOINT 或 hf-mirror.com")
    parser.add_argument("--list", action="store_true", help="只列出可用数据集")
    return parser.parse_args()


async def collect_one(spec_id: str, args: argparse.Namespace) -> dict:
    spec = BENCHMARKS[spec_id]
    rows, total = await fetch_rows(
        spec,
        count=args.count,
        offset=args.offset,
        base_url=args.base_url,
        backend=args.backend,
        endpoint=args.endpoint,
    )
    items = build_items(spec, rows, offset=args.offset)
    metadata = dataset_metadata(spec, offset=args.offset, count=len(items), total=total)
    metadata["collected_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    metadata["requested_download_backend"] = "rows" if args.base_url else (args.backend or "auto")

    target_dir = args.output / spec.id
    target_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{spec.split}-offset{args.offset}-count{len(items)}"
    data_path = target_dir / f"{stem}.jsonl"
    manifest_path = target_dir / f"{stem}.manifest.json"
    data_path.write_text("".join(f"{to_json(item)}\n" for item in items), encoding="utf-8")
    manifest_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {
        "benchmark": spec.id,
        "items": len(items),
        "split": spec.split,
        "offset": args.offset,
        "data": str(data_path),
        "manifest": str(manifest_path),
    }


async def main() -> int:
    args = parse_args()
    if args.list:
        print(json.dumps([spec.public() for spec in BENCHMARKS.values()], ensure_ascii=False, indent=2))
        return 0
    if not 1 <= args.count <= MAX_IMPORT_COUNT:
        print(f"错误：--count 必须在 1-{MAX_IMPORT_COUNT} 之间", file=sys.stderr)
        return 2
    if args.offset < 0:
        print("错误：--offset 不能为负数", file=sys.stderr)
        return 2

    selected = list(BENCHMARKS) if args.benchmark == "all" else [args.benchmark]
    results = []
    failed = False
    for spec_id in selected:
        try:
            result = await collect_one(spec_id, args)
            results.append(result)
            print(f"完成 {spec_id}：{result['items']} 条 -> {result['data']}")
        except (BenchmarkError, KeyError, TypeError, ValueError) as exc:
            failed = True
            print(f"失败 {spec_id}：{exc}", file=sys.stderr)
    print(json.dumps({"collected": results, "failed": failed}, ensure_ascii=False, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
