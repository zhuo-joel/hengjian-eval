import asyncio
import json
import os
import time
from dataclasses import dataclass
from typing import Any

import httpx

from .config import PROVIDER_TIMEOUT_SECONDS


PROVIDER_PRESETS: list[dict[str, Any]] = [
    {
        "id": "workbuddy", "name": "WorkBuddy 免密钥大模型", "short_name": "WorkBuddy",
        "base_url": "", "default_model": "glm-5.3-flash", "env_key": "", "requires_key": False,
        "color": "#2f7cf6", "docs_url": "",
        "description": "WorkBuddy 云服务免密钥通道，无需自行申请 API Key，按平台积分计费。",
    },
    {
        "id": "mock", "name": "内置演示模型", "short_name": "演示", "base_url": "",
        "default_model": "balanced", "env_key": "", "requires_key": False,
        "color": "#6c5ce7", "docs_url": "",
        "description": "确定性本地模拟，不联网、不产生费用，用于验证评测流程。",
    },
    {
        "id": "deepseek", "name": "DeepSeek 深度求索", "short_name": "DeepSeek",
        "base_url": "https://api.deepseek.com", "default_model": "deepseek-flash",
        "env_key": "DEEPSEEK_API_KEY", "requires_key": True, "color": "#4d7cfe",
        "docs_url": "https://api-docs.deepseek.com/zh-cn",
        "description": "通过官方 OpenAI 兼容协议接入，模型 ID 可在控制台中修改。",
    },
    {
        "id": "qwen", "name": "阿里云百炼 · 通义千问", "short_name": "通义千问",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1", "default_model": "qwen4-max",
        "env_key": "DASHSCOPE_API_KEY", "requires_key": True, "color": "#7c5cff",
        "docs_url": "https://help.aliyun.com/zh/model-studio/user-guide/what-is-model-studio",
        "description": "使用百炼 OpenAI 兼容模式；专属业务空间地址请以控制台为准。",
    },
    {
        "id": "zhipu", "name": "智谱 BigModel · GLM", "short_name": "智谱 GLM",
        "base_url": "https://open.bigmodel.cn/api/paas/v4", "default_model": "glm-5.4",
        "env_key": "ZHIPU_API_KEY", "requires_key": True, "color": "#3662e3",
        "docs_url": "https://docs.bigmodel.cn/cn/guide/develop/http/introduction",
        "description": "智谱官方 Chat Completions 兼容端点。",
    },
    {
        "id": "kimi", "name": "Moonshot AI · Kimi", "short_name": "Kimi",
        "base_url": "https://api.moonshot.cn/v1", "default_model": "kimi-k3.1-pro",
        "env_key": "MOONSHOT_API_KEY", "requires_key": True, "color": "#171d36",
        "docs_url": "https://platform.kimi.com/docs/api/overview",
        "description": "Kimi 开放平台国内 OpenAI 兼容端点。",
    },
    {
        "id": "doubao", "name": "火山方舟 · 豆包", "short_name": "豆包",
        "base_url": "https://ark.cn-beijing.volces.com/api/v3", "default_model": "doubao-seed-2-1-pro-260915",
        "env_key": "ARK_API_KEY", "requires_key": True, "color": "#286cfa",
        "docs_url": "https://volcengine.com/docs/ark/ai-tools-other-tools?lang=zh",
        "description": "支持火山方舟模型 ID 或推理接入点 ID，以账号已开通服务为准。",
    },
    {
        "id": "ernie", "name": "百度千帆 · 文心一言", "short_name": "文心一言",
        "base_url": "https://qianfan.baidubce.com/v2", "default_model": "ernie-4.0-turbo-8k",
        "env_key": "QIANFAN_API_KEY", "requires_key": True, "color": "#2e6be6",
        "docs_url": "https://ai.baidu.com/ai-doc/WENXINWORKSHOP/2m3fihw8s",
        "description": "千帆 ModelBuilder V2 OpenAI 兼容接口。",
    },
    {
        "id": "hunyuan", "name": "腾讯云 · 混元", "short_name": "腾讯混元",
        "base_url": "https://api.hunyuan.cloud.tencent.com/v1", "default_model": "hunyuan-2.0-instruct-20251111",
        "env_key": "HUNYUAN_API_KEY", "requires_key": True, "color": "#00a870",
        "docs_url": "https://cloud.tencent.com.cn/document/product/378/111007",
        "description": "混元 OpenAI 兼容接口；新模型 ID 请以 TokenHub 控制台为准。",
    },
    {
        "id": "spark", "name": "科大讯飞 · 星火", "short_name": "讯飞星火",
        "base_url": "https://spark-api-open.xf-yun.com/v1", "default_model": "generalv3.5",
        "env_key": "SPARK_API_PASSWORD", "requires_key": True, "color": "#ef6c3e",
        "docs_url": "https://www.xfyun.cn/doc/spark/HTTP调用文档.html",
        "description": "HTTP 接口使用控制台 APIPassword；Spark X2 等端点可自定义修改。",
    },
    {
        "id": "minimax", "name": "MiniMax 开放平台", "short_name": "MiniMax",
        "base_url": "https://api.minimaxi.com/v1", "default_model": "MiniMax-M2.7",
        "env_key": "MINIMAX_API_KEY", "requires_key": True, "color": "#e34d8c",
        "docs_url": "https://platform.minimaxi.com/docs/api-reference/text-chat-openai",
        "description": "国内站 OpenAI 兼容接口，国际站可改为 api.minimax.io。",
    },
    {
        "id": "ollama", "name": "Ollama · 本地开源模型", "short_name": "Ollama",
        "base_url": "http://localhost:11434/v1", "default_model": "qwen3:8b",
        "env_key": "", "requires_key": False, "color": "#8b6f52",
        "docs_url": "https://github.com/ollama/ollama/blob/main/docs/openai.md",
        "description": "本地运行 Qwen、DeepSeek 等开源模型，无需 API Key。",
    },
    {
        "id": "custom", "name": "自定义 OpenAI 兼容服务", "short_name": "自定义",
        "base_url": "", "default_model": "", "env_key": "", "requires_key": False,
        "color": "#64748b", "docs_url": "",
        "description": "适用于 vLLM、Xinference、企业网关或其他兼容 Chat Completions 的服务。",
    },
]

PRESET_MAP = {preset["id"]: preset for preset in PROVIDER_PRESETS}


class ProviderError(RuntimeError):
    pass


@dataclass
class ChatResult:
    content: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: int


def estimate_tokens(text: str) -> int:
    return max(1, round(len(text) / 1.6))


def _mock_text(prompt: str, style: str) -> str:
    if "只输出一个 JSON 对象" in prompt and "[候选回答]" in prompt:
        return '{"score":86,"reason":"演示裁判：回答整体扣题，关键信息较完整；正式评测请使用真实裁判模型。"}'
    if "长方形" in prompt:
        if style == "concise":
            return "周长：38 厘米；面积：84 平方厘米。"
        return "根据长方形公式：周长 =（长 + 宽）× 2，面积 = 长 × 宽。\n周长 =（12 + 7）× 2 = 38 厘米。\n面积 = 12 × 7 = 84 平方厘米。\n因此，周长是 38 厘米，面积是 84 平方厘米。"
    if "人工智能" in prompt and "小学生" in prompt:
        if style == "concise":
            return "人工智能会让计算机从例子中学习。它能识别图片、理解语言并帮助人解决问题。它仍然需要人的正确使用和监督。"
        return "人工智能就像一种会从很多例子中学习的计算机技术。它可以认图片、听懂问题，并帮助我们学习和解决生活中的问题。不过它也会犯错，所以我们要检查它的答案，不能完全依赖它。"
    if "改写得更正式" in prompt:
        return "该产品具有良好的使用体验与实用价值，适合广泛推广应用，欢迎有需求的用户试用。"
    if "抽取" in prompt and "JSON" in prompt:
        return '{"姓名":"张三","城市":"上海","职业":"数据分析师"}'
    if "三条" in prompt and "习惯" in prompt:
        if style == "concise":
            return "1. 保证规律作息。\n2. 坚持适量运动。\n3. 保持均衡饮食。"
        return "1. 规律作息：尽量固定睡眠时间，保证充分休息。\n2. 适量运动：每周安排有氧运动，并结合力量训练。\n3. 均衡饮食：多吃蔬菜水果，控制高糖、高盐和高油食品。"
    if "所有猫" in prompt:
        return "这个推理不成立。已知所有猫都会游泳，只能说明“是猫”可以推出“会游泳”，不能反推出“会游泳”就一定是猫。因此，不能确定咪咪是猫。"
    if "光合作用" in prompt:
        return "光合作用是绿色植物利用光能，把二氧化碳和水转化为有机物并释放氧气的过程。它主要发生在叶绿体中，为植物生长提供能量和物质基础。"
    if "客服" in prompt or "退款" in prompt:
        return "您好，很抱歉给您带来不便。请先提供订单号及商品问题的照片，我们会尽快核实；符合退款条件的订单可按平台流程办理退款。感谢您的理解与配合。"
    if style == "reasoner":
        return f"我会先理解任务要求，再组织清晰答案。\n针对“{prompt[:80]}”，建议先明确目标与约束，随后分步骤处理，并检查结果是否完整、准确。"
    if style == "concise":
        return f"针对“{prompt[:60]}”，应紧扣要求给出准确、简洁且可执行的回答。"
    return f"针对“{prompt[:80]}”，可以从目标、关键信息和约束条件三个方面分析。回答应紧扣问题，给出清晰步骤与必要说明，并在结尾总结核心结论。"


async def _mock_chat(config: dict[str, Any], messages: list[dict[str, str]]) -> ChatResult:
    started = time.perf_counter()
    await asyncio.sleep(0.02)
    prompt = messages[-1]["content"]
    style = str(config.get("extra_body", {}).get("style", config.get("model", "balanced")))
    content = _mock_text(prompt, style)
    latency = int((time.perf_counter() - started) * 1000)
    return ChatResult(
        content=content,
        prompt_tokens=sum(estimate_tokens(message["content"]) for message in messages),
        completion_tokens=estimate_tokens(content),
        latency_ms=max(20, latency),
    )


def build_chat_payload(
    config: dict[str, Any],
    messages: list[dict[str, str]],
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """合并模型级参数；只有调用方显式给值时才覆盖 extra_body。"""
    payload = {
        **(config.get("extra_body") or {}),
        "model": config["model"],
        "messages": messages,
        "stream": False,
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    return payload


def _sse_usage(raw: dict[str, Any] | None) -> tuple[int, int]:
    usage = raw or {}
    prompt_tokens = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    return prompt_tokens, completion_tokens


async def _workbuddy_chat(
    config: dict[str, Any],
    messages: list[dict[str, str]],
    temperature: float | None,
    max_tokens: int | None,
) -> ChatResult:
    """WorkBuddy 云服务免密钥通道：仅支持 SSE 流式，需以 system 消息开头。"""
    if not messages or messages[0].get("role") != "system":
        raise ProviderError("WorkBuddy 通道要求 messages 以 system 消息开头")
    base_url = str(config.get("base_url") or "").strip().rstrip("/")
    if not base_url:
        raise ProviderError("请填写 WorkBuddy 云服务 Endpoint")
    access_key = str(config.get("api_key") or "").strip()
    if not access_key:
        raise ProviderError("请填写 WorkBuddy publishableKey")

    extra_body = config.get("extra_body") or {}
    payload: dict[str, Any] = {
        **{k: v for k, v in extra_body.items() if k not in {"reasoning_effort", "stream"}},
        "model": config["model"],
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens

    url = f"{base_url}/.cloud/llm/chat/completions"
    headers = {
        "x-wb-webapp-access-key": access_key,
        "Accept": "text/event-stream",
        "Content-Type": "application/json",
    }
    started = time.perf_counter()
    content_parts: list[str] = []
    usage_raw: dict[str, Any] | None = None
    try:
        timeout = float(config.get("timeout_seconds") or PROVIDER_TIMEOUT_SECONDS)
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            async with client.stream("POST", url, headers=headers, json=payload) as response:
                if response.is_error:
                    body = (await response.aread()).decode("utf-8", errors="replace")
                    try:
                        error = json.loads(body).get("error", {})
                        message = error.get("message") or error.get("code") or body[:400]
                    except ValueError:
                        message = body[:400]
                    raise ProviderError(
                        f"模型服务返回 HTTP {response.status_code}：{str(message)[:400]}"
                    )
                async for line in response.aiter_lines():
                    line = line.strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except ValueError:
                        continue
                    if chunk.get("error"):
                        error = chunk["error"]
                        raise ProviderError(
                            f"模型服务返回错误：{str(error.get('message') or error.get('code') or '未知错误')[:400]}"
                        )
                    for choice in chunk.get("choices") or []:
                        delta = choice.get("delta") or {}
                        if delta.get("content"):
                            content_parts.append(delta["content"])
                    if chunk.get("usage"):
                        usage_raw = chunk["usage"]
    except httpx.TimeoutException:
        raise ProviderError("模型请求超时，请检查网络或增大超时时间") from None
    except httpx.HTTPError as exc:
        raise ProviderError(f"模型请求失败：{type(exc).__name__}") from None

    content = "".join(content_parts)
    if not content.strip():
        raise ProviderError("模型返回了空内容")
    prompt_tokens, completion_tokens = _sse_usage(usage_raw)
    latency = int((time.perf_counter() - started) * 1000)
    return ChatResult(content, prompt_tokens, completion_tokens, latency)


async def chat_completion(
    config: dict[str, Any],
    messages: list[dict[str, str]],
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> ChatResult:
    provider = config["provider"]
    if provider == "mock":
        return await _mock_chat(config, messages)
    if provider == "workbuddy":
        return await _workbuddy_chat(config, messages, temperature, max_tokens)

    preset = PRESET_MAP.get(provider, PRESET_MAP["custom"])
    base_url = (config.get("base_url") or preset["base_url"]).strip().rstrip("/")
    if not base_url:
        raise ProviderError("请填写 API Base URL")
    api_key = config.get("api_key") or os.getenv(preset.get("env_key", ""), "")
    if preset.get("requires_key") and not api_key:
        raise ProviderError(f"未配置 API Key（可使用环境变量 {preset['env_key']}）")

    url = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
    payload = build_chat_payload(config, messages, temperature, max_tokens)
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    started = time.perf_counter()
    try:
        timeout = float(config.get("timeout_seconds") or PROVIDER_TIMEOUT_SECONDS)
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            response = await client.post(url, headers=headers, json=payload)
    except httpx.TimeoutException:
        raise ProviderError("模型请求超时，请检查网络或增大超时时间") from None
    except httpx.HTTPError as exc:
        raise ProviderError(f"模型请求失败：{type(exc).__name__}") from None

    latency = int((time.perf_counter() - started) * 1000)
    try:
        data = response.json()
    except ValueError:
        data = {}
    if response.is_error:
        error = data.get("error", {}) if isinstance(data, dict) else {}
        message = error.get("message") if isinstance(error, dict) else None
        message = message or data.get("message") if isinstance(data, dict) else None
        raise ProviderError(f"模型服务返回 HTTP {response.status_code}：{str(message or '请求失败')[:400]}")

    try:
        choice = data["choices"][0]
        message = choice["message"]
        content = message.get("content") or message.get("reasoning_content") or ""
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    except (KeyError, IndexError, TypeError, ValueError):
        raise ProviderError("模型响应不符合 OpenAI Chat Completions 格式") from None
    if not str(content).strip():
        raise ProviderError("模型返回了空内容")
    return ChatResult(str(content), prompt_tokens, completion_tokens, latency)
