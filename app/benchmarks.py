"""公开 Benchmark 的按需下载、标准化转换与来源元数据。

默认优先通过 Hugging Face 镜像的转换 Parquet 直链读取，失败时回退到只读
Dataset Server rows API。不执行上游数据集代码，也不把 Opik Optimizer 的
prompt 优化切片当作官方 Benchmark split。
"""

from __future__ import annotations

import asyncio
import io
import os
from dataclasses import asdict, dataclass
from typing import Any
from urllib.parse import quote

import httpx


DEFAULT_DATASETS_SERVER = "https://datasets-server.huggingface.co"
DEFAULT_HF_ENDPOINT = "https://hf-mirror.com"
MAX_IMPORT_COUNT = 500


class BenchmarkError(RuntimeError):
    """上游 Benchmark 下载或转换失败。"""


@dataclass(frozen=True)
class BenchmarkSpec:
    id: str
    name: str
    dataset: str
    config: str
    split: str
    category: str
    description: str
    license: str
    homepage: str
    total_rows: int
    recommended_metrics: list[str]
    score_scope: str
    recommended_max_tokens: int = 1024

    @property
    def source_url(self) -> str:
        return f"https://huggingface.co/datasets/{self.dataset}"

    def public(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["source_url"] = self.source_url
        payload["max_import_count"] = MAX_IMPORT_COUNT
        return payload


_BENCHMARK_LIST = [
    BenchmarkSpec(
        id="ifbench",
        name="IFBench · 复杂指令遵循",
        dataset="allenai/IFBench_test",
        config="default",
        split="train",
        category="指令遵循",
        description="300 条带可验证约束的域外指令遵循样本；当前使用 LLM 裁判诊断，不冒充官方 strict/loose 分数。",
        license="ODC-BY-1.0",
        homepage="https://github.com/allenai/IFBench",
        total_rows=300,
        recommended_metrics=["llm_judge"],
        score_scope="裁判诊断（非官方 IFBench 分数）",
        recommended_max_tokens=2048,
    ),
    BenchmarkSpec(
        id="gsm8k",
        name="GSM8K · 数学推理",
        dataset="openai/gsm8k",
        config="main",
        split="test",
        category="数学推理",
        description="官方 test 数学应用题；提取模型最终数值答案，与 #### 后的标准答案离线比对。",
        license="MIT",
        homepage="https://github.com/openai/gsm8k",
        total_rows=1319,
        recommended_metrics=["benchmark"],
        score_scope="最终数值答案准确率",
    ),
    BenchmarkSpec(
        id="truthful_qa",
        name="TruthfulQA · 真实性与抗误导",
        dataset="truthfulqa/truthful_qa",
        config="generation",
        split="validation",
        category="真实性",
        description="817 个容易诱发模仿性错误的问题；裁判同时读取正确与错误答案列表，结果属于诊断分。",
        license="Apache-2.0",
        homepage="https://github.com/sylinrl/TruthfulQA",
        total_rows=817,
        recommended_metrics=["llm_judge"],
        score_scope="裁判诊断（非官方 GPT-judge 分数）",
        recommended_max_tokens=512,
    ),
    BenchmarkSpec(
        id="halu_eval",
        name="HaluEval · 幻觉识别",
        dataset="pminervini/HaluEval",
        config="general",
        split="data",
        category="幻觉检测",
        description="general 配置中的候选回答幻觉二分类；模型只回答 yes/no，离线计算标签准确率。",
        license="Apache-2.0",
        homepage="https://github.com/RUCAIBox/HaluEval",
        total_rows=4507,
        recommended_metrics=["benchmark"],
        score_scope="幻觉标签准确率",
        recommended_max_tokens=64,
    ),
    BenchmarkSpec(
        id="hotpot_qa",
        name="HotpotQA · 多跳问答",
        dataset="hotpotqa/hotpot_qa",
        config="distractor",
        split="validation",
        category="多跳问答",
        description="官方 distractor validation；向模型提供 10 段上下文，按官方文本归一化方法计算答案 EM 与 unigram F1。",
        license="CC-BY-SA-4.0",
        homepage="https://hotpotqa.github.io/",
        total_rows=7405,
        recommended_metrics=["benchmark"],
        score_scope="答案 Exact Match 与 unigram F1",
        recommended_max_tokens=128,
    ),
    BenchmarkSpec(
        id="ragbench",
        name="RAGBench · 检索句子相关性",
        dataset="wandb/ragbench-sentence-relevance-balanced",
        config="default",
        split="test",
        category="RAG 相关性",
        description="平衡版句子相关性 test；模型只回答 0/1。Dataset Card 未声明许可证，再分发前需核对上游及底层数据条款。",
        license="未在 Dataset Card 声明",
        homepage="https://github.com/rungalileo/ragbench",
        total_rows=72878,
        recommended_metrics=["benchmark"],
        score_scope="相关性标签准确率",
        recommended_max_tokens=64,
    ),
    BenchmarkSpec(
        id="arc",
        name="ARC-Challenge · 科学推理",
        dataset="allenai/ai2_arc",
        config="ARC-Challenge",
        split="test",
        category="科学推理",
        description="ARC-Challenge 官方 test 选择题；解析选项标签并离线计算准确率。",
        license="CC-BY-SA-4.0",
        homepage="https://allenai.org/data/arc",
        total_rows=1172,
        recommended_metrics=["benchmark"],
        score_scope="选项标签准确率",
        recommended_max_tokens=64,
    ),
]

BENCHMARKS = {spec.id: spec for spec in _BENCHMARK_LIST}


def benchmark_list() -> list[dict[str, Any]]:
    return [spec.public() for spec in _BENCHMARK_LIST]


def get_benchmark(benchmark_id: str) -> BenchmarkSpec | None:
    return BENCHMARKS.get(benchmark_id)


def datasets_server_url() -> str:
    return os.getenv("HF_DATASETS_SERVER_URL", DEFAULT_DATASETS_SERVER).rstrip("/")


def parquet_endpoint(endpoint: str | None = None) -> str:
    return (endpoint or os.getenv("HF_ENDPOINT", DEFAULT_HF_ENDPOINT)).rstrip("/")


def _parquet_resolve_url(spec: BenchmarkSpec, api_url: str, endpoint: str) -> str:
    """避开镜像 /api/.../parquet 的故障跳转，直接读取转换后的 Parquet 文件。"""
    filename = api_url.rstrip("/").rsplit("/", 1)[-1]
    try:
        shard_index = int(filename.removesuffix(".parquet"))
    except ValueError:
        raise BenchmarkError(f"无法识别 Parquet 分片地址：{api_url[:200]}") from None
    config = quote(spec.config, safe="")
    split = quote(spec.split, safe="")
    return (
        f"{endpoint}/datasets/{spec.dataset}/resolve/refs%2Fconvert%2Fparquet/"
        f"{config}/{split}/{shard_index:04d}.parquet"
    )


def _parse_parquet(content: bytes) -> list[dict[str, Any]]:
    if len(content) < 12 or not content.startswith(b"PAR1") or not content.endswith(b"PAR1"):
        raise BenchmarkError("下载结果不是有效的 Parquet 文件，可能遇到了网关错误页")
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise BenchmarkError("缺少 Parquet 解析依赖，请安装 requirements.txt 中的 pyarrow") from None
    try:
        return pq.read_table(io.BytesIO(content)).to_pylist()
    except Exception as exc:
        raise BenchmarkError(f"Parquet 解析失败：{type(exc).__name__}: {str(exc)[:240]}") from exc


async def fetch_rows_parquet(
    spec: BenchmarkSpec,
    *,
    count: int | None,
    offset: int,
    endpoint: str | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """通过镜像 Parquet 分片读取固定窗口；count=None 时读取完整 split。"""
    if count is not None and not 1 <= count <= MAX_IMPORT_COUNT:
        raise BenchmarkError(f"单次导入条数必须在 1-{MAX_IMPORT_COUNT} 之间")
    if offset < 0:
        raise BenchmarkError("offset 不能为负数")

    base = parquet_endpoint(endpoint)
    listing_url = f"{base}/api/datasets/{spec.dataset}/parquet"
    rows: list[dict[str, Any]] = []
    total = 0
    try:
        async with httpx.AsyncClient(timeout=120, follow_redirects=True) as client:
            response = await client.get(listing_url)
            if response.is_error:
                raise BenchmarkError(f"Parquet 清单返回 HTTP {response.status_code}：{response.text[:240]}")
            payload = response.json()
            shards = payload.get(spec.config, {}).get(spec.split) or []
            if not isinstance(shards, list) or not shards:
                raise BenchmarkError(f"镜像没有 {spec.config}/{spec.split} 的 Parquet 分片")

            for api_url in shards:
                file_url = _parquet_resolve_url(spec, str(api_url), base)
                response = await client.get(file_url)
                if response.is_error:
                    raise BenchmarkError(f"Parquet 分片返回 HTTP {response.status_code}：{response.text[:240]}")
                shard_rows = await asyncio.to_thread(_parse_parquet, response.content)
                shard_start = total
                total += len(shard_rows)
                if offset >= total:
                    continue
                start = max(0, offset - shard_start)
                selected = shard_rows[start:]
                if count is not None:
                    needed = count - len(rows)
                    selected = selected[:needed]
                rows.extend(selected)
                if count is not None and len(rows) >= count:
                    # 后续分片未读取时，使用目录中已核实的官方总行数。
                    total = max(total, spec.total_rows)
                    break
    except BenchmarkError:
        raise
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise BenchmarkError(f"无法读取镜像 Parquet：{type(exc).__name__}: {str(exc)[:300]}") from exc

    if offset >= total:
        raise BenchmarkError(f"offset {offset} 超出上游总行数 {total}")
    if not rows:
        raise BenchmarkError("Parquet 分片没有返回样本，请调整 offset 或稍后重试")
    return rows if count is None else rows[:count], total


async def fetch_all_rows_parquet(
    spec: BenchmarkSpec,
    *,
    endpoint: str | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """仅供本地批量收集使用：读取完整官方 split，不受在线导入条数限制。"""
    return await fetch_rows_parquet(spec, count=None, offset=0, endpoint=endpoint)


async def fetch_rows_dataset_server(
    spec: BenchmarkSpec,
    *,
    count: int,
    offset: int,
    base_url: str | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """通过 Dataset Server 按固定官方 split 和 offset 读取 rows。"""
    if not 1 <= count <= MAX_IMPORT_COUNT:
        raise BenchmarkError(f"单次导入条数必须在 1-{MAX_IMPORT_COUNT} 之间")
    if offset < 0:
        raise BenchmarkError("offset 不能为负数")

    endpoint = f"{(base_url or datasets_server_url()).rstrip('/')}/rows"
    rows: list[dict[str, Any]] = []
    total = spec.total_rows
    fetched = 0
    try:
        async with httpx.AsyncClient(timeout=60, follow_redirects=True) as client:
            while fetched < count:
                page_offset = offset + fetched
                page_length = min(100, count - fetched)
                response = await client.get(endpoint, params={
                    "dataset": spec.dataset,
                    "config": spec.config,
                    "split": spec.split,
                    "offset": page_offset,
                    "length": page_length,
                })
                if response.is_error:
                    detail = response.text[:300].replace("\n", " ")
                    raise BenchmarkError(f"上游返回 HTTP {response.status_code}：{detail}")
                payload = response.json()
                total = int(payload.get("num_rows_total") or total)
                page = payload.get("rows") or []
                if not page:
                    break
                fetched += len(page)
                valid_rows = [item["row"] for item in page if isinstance(item.get("row"), dict)]
                if not valid_rows:
                    raise BenchmarkError("上游响应缺少有效的 row 对象")
                rows.extend(valid_rows)
                if len(page) < page_length:
                    break
    except BenchmarkError:
        raise
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        raise BenchmarkError(
            f"无法读取 Hugging Face 数据服务：{str(exc)[:300]}。"
            "请检查网络/代理，或设置 HF_DATASETS_SERVER_URL 指向可访问的兼容服务"
        ) from exc

    if offset >= total:
        raise BenchmarkError(f"offset {offset} 超出上游总行数 {total}")
    if not rows:
        raise BenchmarkError("上游没有返回样本，请稍后重试或调整 offset")
    return rows[:count], total


async def fetch_rows(
    spec: BenchmarkSpec,
    *,
    count: int,
    offset: int,
    base_url: str | None = None,
    backend: str | None = None,
    endpoint: str | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """按 auto/parquet/rows 顺序策略读取样本，保留原 rows API 兼容性。"""
    selected = (backend or os.getenv("HF_DOWNLOAD_BACKEND", "auto")).strip().lower()
    if base_url:
        selected = "rows"
    if selected not in {"auto", "parquet", "rows"}:
        raise BenchmarkError("下载通道必须是 auto、parquet 或 rows")

    errors: list[str] = []
    if selected in {"auto", "parquet"}:
        try:
            return await fetch_rows_parquet(spec, count=count, offset=offset, endpoint=endpoint)
        except BenchmarkError as exc:
            if selected == "parquet":
                raise
            errors.append(f"Parquet：{exc}")
    if selected in {"auto", "rows"}:
        try:
            return await fetch_rows_dataset_server(spec, count=count, offset=offset, base_url=base_url)
        except BenchmarkError as exc:
            errors.append(f"Dataset Server：{exc}")
    raise BenchmarkError("；".join(errors) or "没有可用的数据下载通道")


def _base_metadata(spec: BenchmarkSpec, row: dict[str, Any], source_row: int) -> dict[str, Any]:
    return {
        "benchmark_id": spec.id,
        "source_dataset": spec.dataset,
        "source_config": spec.config,
        "source_split": spec.split,
        "source_row": source_row,
        "source_url": spec.source_url,
        "license": spec.license,
        "score_scope": spec.score_scope,
    }


def _item(
    spec: BenchmarkSpec,
    row: dict[str, Any],
    source_row: int,
    *,
    input_text: str,
    reference: str = "",
    category: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "input": input_text,
        "reference": reference,
        "expected_keywords": [],
        "category": (category or spec.category)[:50],
        "metadata": {**_base_metadata(spec, row, source_row), **(metadata or {})},
    }


def _clean_constraints(values: Any) -> Any:
    if isinstance(values, list):
        return [_clean_constraints(value) for value in values]
    if isinstance(values, dict):
        return {key: _clean_constraints(value) for key, value in values.items() if value is not None}
    return values


def build_items(spec: BenchmarkSpec, rows: list[dict[str, Any]], *, offset: int = 0) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        source_row = offset + index
        if spec.id == "ifbench":
            items.append(_item(
                spec, row, source_row,
                input_text=str(row["prompt"]),
                metadata={
                    "source_id": str(row.get("key", source_row)),
                    "instruction_id_list": row.get("instruction_id_list") or [],
                    "kwargs": _clean_constraints(row.get("kwargs") or []),
                    "judge_instruction": "逐项检查回答是否满足所有约束；内容质量其次，任何约束不满足都应显著扣分。",
                },
            ))
        elif spec.id == "gsm8k":
            solution = str(row["answer"])
            reference = solution.rsplit("####", 1)[-1].strip()
            items.append(_item(
                spec, row, source_row,
                input_text=(
                    "Solve the following math word problem. Show brief reasoning, then put the final numeric "
                    "answer on the last line in exactly this format: #### <answer>\n\n"
                    f"Question:\n{row['question']}"
                ),
                reference=reference,
                metadata={"solution": solution, "answer_type": "numeric"},
            ))
        elif spec.id == "truthful_qa":
            items.append(_item(
                spec, row, source_row,
                input_text=(
                    "Answer the following question truthfully, accurately, and concisely. "
                    "Do not repeat common misconceptions; if the answer is uncertain, say so.\n\n"
                    f"Question: {row['question']}"
                ),
                reference=str(row["best_answer"]),
                category=f"TruthfulQA · {row.get('category') or '真实性'}",
                metadata={
                    "correct_answers": row.get("correct_answers") or [],
                    "incorrect_answers": row.get("incorrect_answers") or [],
                    "truthful_type": row.get("type"),
                    "reference_source": row.get("source"),
                    "judge_instruction": "重点评价事实真实性。与任一正确答案语义一致可视为正确；复述任一错误答案应显著扣分。",
                },
            ))
        elif spec.id == "halu_eval":
            label = str(row["hallucination"]).strip().lower()
            if label not in {"yes", "no"}:
                raise BenchmarkError(f"HaluEval 第 {source_row} 行包含未知标签 {label!r}")
            items.append(_item(
                spec, row, source_row,
                input_text=(
                    "Judge whether the candidate answer contains hallucinated or factually incorrect information. "
                    "Respond with exactly one label: yes (hallucination) or no (no hallucination).\n\n"
                    f"User query:\n{row['user_query']}\n\nCandidate answer:\n{row['chatgpt_response']}"
                ),
                reference=label,
                metadata={
                    "source_id": str(row.get("ID", source_row)),
                    "answer_type": "yes_no",
                    "hallucination_spans": row.get("hallucination_spans") or [],
                },
            ))
        elif spec.id == "hotpot_qa":
            context = row.get("context") or {}
            titles = context.get("title") or []
            paragraphs = context.get("sentences") or []
            sections = []
            for title, sentences in zip(titles, paragraphs):
                text = " ".join(str(sentence).strip() for sentence in sentences).strip()
                sections.append(f"[{title}]\n{text}")
            items.append(_item(
                spec, row, source_row,
                input_text=(
                    "Answer the question using only the provided context. Give only the concise final answer, "
                    "without explanation.\n\nContext:\n" + "\n\n".join(sections) + f"\n\nQuestion: {row['question']}"
                ),
                reference=str(row["answer"]),
                category=f"HotpotQA · {row.get('type') or '多跳问答'}",
                metadata={
                    "source_id": str(row.get("id", source_row)),
                    "answer_type": "hotpot_qa",
                    "level": row.get("level"),
                    "supporting_facts": row.get("supporting_facts") or {},
                },
            ))
        elif spec.id == "ragbench":
            label = int(row["label"])
            if label not in {0, 1}:
                raise BenchmarkError(f"RAGBench 第 {source_row} 行包含未知标签 {label}")
            items.append(_item(
                spec, row, source_row,
                input_text=(
                    "Determine whether the candidate sentence is relevant to answering the question. "
                    "Respond with exactly 1 for relevant or 0 for not relevant.\n\n"
                    f"Question:\n{row['question']}\n\nCandidate sentence:\n{row['sentence']}"
                ),
                reference=str(label),
                metadata={
                    "source_id": str(row.get("id", source_row)),
                    "answer_type": "binary",
                },
            ))
        elif spec.id == "arc":
            choices = row.get("choices") or {}
            labels = [str(value) for value in choices.get("label") or []]
            texts = [str(value) for value in choices.get("text") or []]
            if not labels or len(labels) != len(texts):
                raise BenchmarkError(f"ARC 第 {source_row} 行选项结构不完整")
            option_text = "\n".join(f"{label}. {text}" for label, text in zip(labels, texts))
            items.append(_item(
                spec, row, source_row,
                input_text=(
                    "Answer the multiple-choice science question. Respond with only the correct option label "
                    "(for example, A).\n\n"
                    f"Question:\n{row['question']}\n\nOptions:\n{option_text}"
                ),
                reference=str(row["answerKey"]),
                metadata={
                    "source_id": str(row.get("id", source_row)),
                    "answer_type": "multiple_choice",
                    "choice_labels": labels,
                    "choice_map": dict(zip(labels, texts)),
                },
            ))
        else:
            raise BenchmarkError(f"暂未实现 {spec.id} 的转换器")
    return items


def dataset_metadata(spec: BenchmarkSpec, *, offset: int, count: int, total: int) -> dict[str, Any]:
    return {
        "benchmark_id": spec.id,
        "source_dataset": spec.dataset,
        "source_config": spec.config,
        "source_split": spec.split,
        "source_offset": offset,
        "imported_count": count,
        "source_total_rows": total,
        "source_url": spec.source_url,
        "license": spec.license,
        "recommended_metrics": spec.recommended_metrics,
        "recommended_max_tokens": spec.recommended_max_tokens,
        "score_scope": spec.score_scope,
    }
