from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field, field_validator


class DatasetItemInput(BaseModel):
    input: str = Field(min_length=1, max_length=100_000)
    reference: str = Field(default="", max_length=100_000)
    expected_keywords: list[str] = Field(default_factory=list, max_length=30)
    category: str = Field(default="默认", max_length=50)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("input")
    @classmethod
    def input_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("样本输入不能为空")
        return value

    @field_validator("expected_keywords")
    @classmethod
    def clean_keywords(cls, values: list[str]) -> list[str]:
        return list(dict.fromkeys(value.strip() for value in values if value.strip()))


class DatasetCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    description: str = Field(default="", max_length=500)
    items: list[DatasetItemInput] = Field(min_length=1, max_length=2000)
    metadata: dict[str, Any] = Field(default_factory=dict)


class BenchmarkImport(BaseModel):
    count: int = Field(default=50, ge=1, le=500)
    offset: int = Field(default=0, ge=0)
    name: str = Field(default="", max_length=100)


class ModelCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    provider: str
    model: str = Field(min_length=1, max_length=200)
    base_url: str = Field(default="", max_length=1000)
    api_key: str = Field(default="", max_length=2000)
    input_price: float = Field(default=0, ge=0, le=1_000_000)
    output_price: float = Field(default=0, ge=0, le=1_000_000)
    extra_body: dict[str, Any] = Field(default_factory=dict)


class ModelUpdate(ModelCreate):
    clear_api_key: bool = False


class ModelTestRequest(BaseModel):
    prompt: str = Field(default="请用一句话介绍你自己。", min_length=1, max_length=10_000)


class KvvRunCreate(BaseModel):
    model_id: str
    profile: Literal["auto", "k3_1", "k3", "k2"] = "auto"
    mode: Literal["full", "quick", "custom"] = "full"
    stage_ids: list[str] = Field(default_factory=list, max_length=30)
    think_mode: Literal["kimi", "opensource"] = "kimi"
    token_param: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    judge_model_id: str | None = None
    thresholds: dict[str, float] = Field(default_factory=dict)
    acknowledge_cost: bool = False

    @field_validator("acknowledge_cost")
    @classmethod
    def cost_must_be_acknowledged(cls, value: bool) -> bool:
        if not value:
            raise ValueError("KVV 预检或 Benchmark 可能产生模型调用，必须确认耗时与费用风险")
        return value

    @field_validator("thresholds")
    @classmethod
    def valid_threshold_values(cls, values: dict[str, float]) -> dict[str, float]:
        for key, value in values.items():
            if not 0 <= value <= 1:
                raise ValueError(f"阈值 {key} 必须在 0 到 1 之间")
        return values


class KvvExternalResult(BaseModel):
    score: float = Field(ge=0, le=1)
    report_url: str = Field(min_length=8, max_length=2000)
    report_sha256: str = Field(default="", max_length=64)
    notes: str = Field(default="", max_length=2000)

    @field_validator("report_url")
    @classmethod
    def valid_report_url(cls, value: str) -> str:
        parsed = urlparse(value.strip())
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("DeepSWE 报告地址必须是有效的 HTTP/HTTPS URL")
        return value.strip()

    @field_validator("report_sha256")
    @classmethod
    def valid_report_hash(cls, value: str) -> str:
        value = value.strip().lower()
        if value and (len(value) != 64 or any(char not in "0123456789abcdef" for char in value)):
            raise ValueError("报告 SHA-256 必须是 64 位十六进制字符串")
        return value


class RunCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    dataset_id: str
    model_ids: list[str] = Field(min_length=1, max_length=20)
    judge_model_id: str | None = None
    temperature: float = Field(default=0.2, ge=0, le=2)
    max_tokens: int = Field(default=1024, ge=16, le=32_768)
    concurrency: int = Field(default=3, ge=1, le=10)
    system_prompt: str = Field(
        default="你是一个严谨、乐于助人的中文助手。请准确、清晰地回答用户问题。",
        max_length=10_000,
    )
    metrics: list[Literal["similarity", "keywords", "exact", "benchmark", "llm_judge"]] = Field(
        default_factory=lambda: ["similarity", "keywords"]
    )

    @field_validator("model_ids")
    @classmethod
    def unique_models(cls, values: list[str]) -> list[str]:
        return list(dict.fromkeys(values))
