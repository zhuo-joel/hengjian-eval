import asyncio
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import zipfile
from functools import lru_cache
from pathlib import Path
from typing import Any

from .config import (
    KVV_DATA_DIR,
    KVV_MAX_CONNECTIONS,
    KVV_REPOSITORY,
    KVV_SETUP_TIMEOUT_SECONDS,
    KVV_STAGE_TIMEOUT_SECONDS,
)
from .db import Database, from_json, new_id, to_json, utcnow
from .providers import PRESET_MAP

KVV_SOURCE_URL = "https://github.com/MoonshotAI/Kimi-Vendor-Verifier"
PROFILE_NAMES = {"k3_1": "K3.1 Pro", "k3": "K3", "k2": "K2 系列"}
MODE_NAMES = {"full": "完整检测", "quick": "快速预检", "custom": "自定义阶段"}
ACTIVE_TASKS: set[asyncio.Task] = set()
ACTIVE_PROCESSES: dict[str, asyncio.subprocess.Process] = {}
SETUP_LOCK = asyncio.Lock()

# 官方 README 仅发布 Max 档等部分参考分数；未发布的档位必须显式配置阈值。
OFFICIAL_THRESHOLDS: dict[str, dict[str, float]] = {
    "k3_1": {
        "ocrbench_max": 0.872,
        "mmmu_max": 0.841,
        "beam_judge": 0.3917,
        "toolcall_max": 0.972,
        "deepswe_external": 0.755,
    },
    "k3": {
        "ocrbench_max": 0.890,
        "mmmu_max": 0.820,
        "beam_judge": 0.310,
        "deepswe_external": 0.675,
    },
    "k2": {},
}

KVV_REQUIRED_DATA_FILES = (
    "beam/data/beam_128k_chats.jsonl.gz",
    "beam/data/beam_128k_questions.jsonl",
    "beam/data/beam_1m_chats.jsonl.gz",
    "beam/data/beam_1m_questions.jsonl",
    "toolcall_benchmark/toolcall_thinking_samples.stable2.jsonl",
    "testdata/toolcall_reject_cases/rejected_case.jsonl",
    "testdata/prompt_token_cases/cases.jsonl",
    "testdata/prompt_token_cases/cases.partial.jsonl",
    "testdata/prompt_token_cases/vision_cases.jsonl",
    "testdata/prompt_token_cases/images/vision_fixture.png",
    "testdata/walle_validator_cases/go_validator_cases.jsonl",
)
LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"


class KvvError(ValueError):
    pass


class KvvCancelled(RuntimeError):
    pass


def is_kimi_model(row: dict[str, Any]) -> bool:
    provider = str(row.get("provider") or "").lower()
    model = str(row.get("model") or "").lower()
    base_url = str(row.get("base_url") or "").lower()
    return (
        provider == "kimi"
        or "kimi" in model
        or any(host in base_url for host in ("moonshot.cn", "moonshot.ai", "msh.team"))
    )


def infer_profile(row: dict[str, Any]) -> str:
    model = str(row.get("model") or "").lower()
    if re.search(r"k3[.\-_]1", model):
        return "k3_1"
    if "k3" in model:
        return "k3"
    return "k2"


def public_snapshot(row: dict[str, Any]) -> dict[str, Any]:
    extra_body = row.get("extra_body") or {}
    if isinstance(extra_body, str):
        extra_body = from_json(extra_body, {})
    return {
        "provider": row.get("provider") or "",
        "model": row.get("model") or "",
        "base_url": row.get("base_url") or "",
        "extra_body": extra_body,
    }


@lru_cache(maxsize=1)
def repository_commit() -> str:
    override = os.getenv("KVV_REPOSITORY_COMMIT", "").strip()
    if override:
        return override
    if not KVV_REPOSITORY.exists():
        return ""
    try:
        result = subprocess.run(
            ["git", "-C", str(KVV_REPOSITORY), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return result.stdout.strip() if result.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def kvv_data_errors() -> list[str]:
    if not KVV_REPOSITORY.is_dir():
        return ["官方 KVV 仓库不存在"]
    errors: list[str] = []
    for relative in KVV_REQUIRED_DATA_FILES:
        path = KVV_REPOSITORY / relative
        if not path.is_file() or path.stat().st_size == 0:
            errors.append(f"必需数据缺失或为空：{relative}")
    for path in KVV_REPOSITORY.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(KVV_REPOSITORY)
        if relative.parts[0] in {".git", ".venv"}:
            continue
        try:
            with path.open("rb") as stream:
                if stream.read(len(LFS_POINTER_PREFIX)) == LFS_POINTER_PREFIX:
                    errors.append(f"LFS 数据仍是未实体化的指针：{relative.as_posix()}")
        except OSError as exc:
            errors.append(f"数据文件不可读：{relative.as_posix()}（{exc}）")
    return errors


def validate_kvv_data() -> None:
    errors = kvv_data_errors()
    if errors:
        preview = "；".join(errors[:5])
        suffix = f"；另有 {len(errors) - 5} 项" if len(errors) > 5 else ""
        raise KvvError(
            f"官方 KVV 基准数据未就绪：{preview}{suffix}。"
            "请执行 bash scripts/install_kvv.sh 拉取完整 Git LFS 数据后再检测"
        )


def model_fingerprint(row: dict[str, Any]) -> str:
    payload = {"model": public_snapshot(row), "kvv_repository_commit": repository_commit()}
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def resolve_api_key(row: dict[str, Any]) -> str:
    preset = PRESET_MAP.get(str(row.get("provider") or ""), {})
    return str(row.get("api_key") or "") or os.getenv(preset.get("env_key", ""), "")


def stage_definitions(profile: str) -> list[dict[str, Any]]:
    stages: list[dict[str, Any]] = []

    def add(key: str, name: str, kind: str) -> None:
        stages.append({
            "stage_key": key,
            "name": name,
            "kind": kind,
            "position": len(stages),
            "score_required": kind in {"benchmark", "external"},
        })

    add("verify_parameters", "API 参数约束预检", "preflight")
    add("verify_tool_call_json_schema", "Tool Call JSON Schema", "preflight")
    add("verify_toolcall_result_reject", "非法工具调用拒绝", "preflight")
    if profile in {"k3", "k3_1"}:
        add("verify_prompt_tokens", "Prompt Token 准确性", "preflight")
        add("verify_k3_features", "K3 特性契约", "preflight")
        add("beam_generate", "BEAM 1M 回答生成", "generation")
        add("beam_judge", "BEAM 1M 裁判评分", "benchmark")
        for effort in ("low", "high", "max"):
            add(f"ocrbench_{effort}", f"OCRBench · {effort}", "benchmark")
        for effort in ("low", "high", "max"):
            add(f"mmmu_{effort}", f"MMMU Pro Vision · {effort}", "benchmark")
        for effort in ("low", "high", "max"):
            add(f"toolcall_{effort}", f"ToolCall Bench · {effort}", "benchmark")
    else:
        add("ocrbench_non_thinking", "OCRBench · 非思考", "benchmark")
        add("ocrbench_thinking", "OCRBench · 思考", "benchmark")
        add("mmmu_non_thinking", "MMMU Pro Vision · 非思考", "benchmark")
        add("mmmu_thinking", "MMMU Pro Vision · 思考", "benchmark")
        add("aime2025_non_thinking", "AIME 2025 · 非思考（32 epochs）", "benchmark")
        add("aime2025_thinking", "AIME 2025 · 思考（32 epochs）", "benchmark")
        add("toolcall_thinking", "ToolCall Bench · 思考", "benchmark")
    add("deepswe_external", "DeepSWE · Pier 外部凭证", "external")
    return stages


def select_stage_specs(
    profile: str,
    mode: str,
    stage_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """按检测范围生成不可变的阶段清单；只有 full 代表完整准入流程。"""
    if mode not in MODE_NAMES:
        raise KvvError("不支持的 KVV 检测模式")
    specs = stage_definitions(profile)
    requested = list(dict.fromkeys(
        str(key).strip() for key in (stage_ids or []) if str(key).strip()
    ))
    if mode != "custom":
        if requested:
            raise KvvError("完整检测和快速预检的阶段由系统自动确定，不能额外传入 stage_ids")
        if mode == "full":
            return specs
        return [spec for spec in specs if spec["kind"] == "preflight"]

    if not requested:
        raise KvvError("自定义检测至少选择一个阶段")
    known = {spec["stage_key"] for spec in specs}
    unknown = sorted(set(requested) - known)
    if unknown:
        raise KvvError(f"存在不属于当前模型系列的阶段：{', '.join(unknown)}")
    selected = set(requested)
    if "beam_judge" in selected and "beam_generate" not in selected:
        raise KvvError("自定义选择 BEAM 裁判评分时，必须同时选择 BEAM 回答生成")
    return [spec for spec in specs if spec["stage_key"] in selected]


def resolved_profile(row: dict[str, Any], requested: str) -> str:
    if requested not in {"auto", *PROFILE_NAMES}:
        raise KvvError("不支持的 KVV 模型系列")
    return infer_profile(row) if requested == "auto" else requested


def defaults_for(row: dict[str, Any], requested: str = "auto") -> dict[str, Any]:
    profile = resolved_profile(row, requested)
    stages = stage_definitions(profile)
    official = OFFICIAL_THRESHOLDS[profile]
    data_errors = kvv_data_errors()
    return {
        "profile": profile,
        "profile_name": PROFILE_NAMES[profile],
        "stage_count": len(stages),
        "quick_stage_count": sum(stage["kind"] == "preflight" for stage in stages),
        "modes": [
            {"id": "full", "name": MODE_NAMES["full"], "unlocks_evaluation": True},
            {"id": "quick", "name": MODE_NAMES["quick"], "unlocks_evaluation": False},
            {"id": "custom", "name": MODE_NAMES["custom"], "unlocks_evaluation": False},
        ],
        "repository_commit": repository_commit(),
        "repository_ready": KVV_REPOSITORY.exists() and bool(repository_commit()),
        "data_ready": not data_errors,
        "data_errors": data_errors,
        "uv_ready": bool(shutil.which("uv")),
        "source_url": KVV_SOURCE_URL,
        "threshold_note": "自动预填值来自官方 README 的 Moonshot 参考分数，并非官方统一合格线；空白项必须按你的准入标准填写。",
        "stages": [
            {**stage, "default_threshold": official.get(stage["stage_key"])}
            for stage in stages
        ],
    }


def create_kvv_run(
    db: Database,
    model: dict[str, Any],
    judge: dict[str, Any] | None,
    payload: Any,
) -> str:
    if not is_kimi_model(model):
        raise KvvError("只有 Kimi 模型需要发起 KVV 检测")
    if not KVV_REPOSITORY.exists() or not repository_commit():
        raise KvvError("官方 KVV 仓库未就绪，请先执行安装脚本")
    active = db.get(
        "SELECT id FROM kvv_runs WHERE model_id = ? AND status IN ('pending', 'running')",
        (model["id"],),
    )
    if active:
        raise KvvError(f"该模型已有检测任务正在执行：{active['id']}")
    if model.get("provider") != "mock":
        if not model.get("base_url"):
            raise KvvError("Kimi 模型缺少 API Base URL")
        preset = PRESET_MAP.get(model.get("provider"), {})
        if preset.get("requires_key") and not resolve_api_key(model):
            raise KvvError("Kimi 模型缺少 API Key，不能发起真实 KVV 检测")

    profile = resolved_profile(model, payload.profile)
    specs = select_stage_specs(profile, payload.mode, payload.stage_ids)
    if any(spec["stage_key"] == "beam_judge" for spec in specs) and not judge:
        raise KvvError("所选阶段包含 BEAM 裁判评分，必须选择裁判模型")
    supplied = dict(payload.thresholds)
    known = {spec["stage_key"] for spec in specs if spec["score_required"]}
    unknown = sorted(set(supplied) - known)
    if unknown:
        raise KvvError(f"存在不属于当前模型系列的阈值：{', '.join(unknown)}")
    thresholds: dict[str, float] = {}
    missing: list[str] = []
    official = OFFICIAL_THRESHOLDS[profile]
    for spec in specs:
        if not spec["score_required"]:
            continue
        key = spec["stage_key"]
        value = supplied.get(key, official.get(key))
        if value is None:
            missing.append(key)
        else:
            thresholds[key] = float(value)
    if missing:
        raise KvvError(f"以下阶段没有官方统一阈值，请显式填写：{', '.join(missing)}")

    run_id = new_id("kvv")
    now = utcnow()
    snapshot = public_snapshot(model)
    judge_snapshot = {
        **public_snapshot(judge or {}),
        "name": (judge or {}).get("name", ""),
    }
    db.execute(
        """INSERT INTO kvv_runs
        (id, model_id, model_name, model_snapshot, model_fingerprint, profile, mode, think_mode,
         token_param, judge_model_id, judge_snapshot, thresholds, repository_commit, status,
         current_stage, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', '等待执行', ?, ?)""",
        (
            run_id, model["id"], model["name"], to_json(snapshot), model_fingerprint(model),
            profile, payload.mode, payload.think_mode, payload.token_param,
            (judge or {}).get("id"), to_json(judge_snapshot), to_json(thresholds),
            repository_commit(), now, now,
        ),
    )
    with db.transaction() as conn:
        for spec in specs:
            key = spec["stage_key"]
            log_path = KVV_DATA_DIR / run_id / f"{spec['position']:02d}-{key}.log"
            conn.execute(
                """INSERT INTO kvv_stages
                (id, run_id, stage_key, name, kind, position, status, threshold, log_path)
                VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?)""",
                (
                    new_id("kvvstage"), run_id, key, spec["name"], spec["kind"],
                    spec["position"], thresholds.get(key), str(log_path),
                ),
            )
    return run_id


def get_kvv_run(db: Database, run_id: str) -> dict[str, Any] | None:
    return db.get("SELECT * FROM kvv_runs WHERE id = ?", (run_id,))


def serialize_kvv_run(db: Database, row: dict[str, Any]) -> dict[str, Any]:
    stages = db.query("SELECT * FROM kvv_stages WHERE run_id = ? ORDER BY position", (row["id"],))
    passed = sum(stage["status"] == "passed" for stage in stages)
    failed = sum(stage["status"] == "failed" for stage in stages)
    completed = passed + failed
    total = len(stages)
    mode = row.get("mode") or "full"
    return {
        **row,
        "mode": mode,
        "mode_name": MODE_NAMES.get(mode, mode),
        "diagnostic_only": mode != "full",
        "admission_passed": mode == "full" and row["status"] == "passed",
        "model_snapshot": from_json(row["model_snapshot"], {}),
        "judge_snapshot": from_json(row["judge_snapshot"], {}),
        "thresholds": from_json(row["thresholds"], {}),
        "external_evidence": from_json(row["external_evidence"], {}),
        "cancel_requested": bool(row["cancel_requested"]),
        "profile_name": PROFILE_NAMES.get(row["profile"], row["profile"]),
        "progress": round(completed / total * 100, 1) if total else 0,
        "passed_stages": passed,
        "failed_stages": failed,
        "completed_stages": completed,
        "total_stages": total,
        "stages": [
            {
                **stage,
                "artifacts": from_json(stage["artifacts"], {}),
                "details": from_json(stage["details"], {}),
                "has_log": bool(stage["log_path"] and Path(stage["log_path"]).exists()),
            }
            for stage in stages
        ],
    }


def kvv_failure_summary(db: Database, run_id: str) -> tuple[str, str]:
    """汇总已标记失败的阶段；执行进度与是否通过分开计算。"""
    failures = db.query(
        "SELECT name, error FROM kvv_stages WHERE run_id = ? AND status = 'failed' ORDER BY position",
        (run_id,),
    )
    if not failures:
        return "", ""
    summary = f"{len(failures)} 个阶段未通过"
    details = "；".join(
        f"{stage['name']}：{stage['error'] or '未通过'}" for stage in failures
    )
    return f"检测已执行完成，{summary}", f"{summary}：{details}"[:4000]


def kvv_status(db: Database, model: dict[str, Any]) -> dict[str, Any]:
    fingerprint = model_fingerprint(model)
    latest = db.get(
        "SELECT * FROM kvv_runs WHERE model_id = ? ORDER BY created_at DESC, rowid DESC LIMIT 1",
        (model["id"],),
    )
    verified = db.get(
        """SELECT * FROM kvv_runs WHERE model_id = ? AND model_fingerprint = ?
        AND mode = 'full' AND status = 'passed' ORDER BY completed_at DESC, rowid DESC LIMIT 1""",
        (model["id"], fingerprint),
    )
    if verified:
        status = "passed"
    elif not latest:
        status = "not_verified"
    elif latest["model_fingerprint"] != fingerprint:
        status = "stale"
    else:
        status = latest["status"]
    return {
        "required": True,
        "verified": bool(verified),
        "status": status,
        "run_id": latest["id"] if latest else None,
        "latest_run_status": latest["status"] if latest else None,
        "latest_run_mode": (latest.get("mode") or "full") if latest else None,
        "verified_run_id": verified["id"] if verified else None,
        "verified_at": verified["completed_at"] if verified else None,
        "fingerprint": fingerprint[:12],
    }


def kvv_gate_errors(db: Database, models: list[dict[str, Any]]) -> list[str]:
    errors = []
    for model in models:
        if not is_kimi_model(model):
            continue
        status = kvv_status(db, model)
        if status["verified"]:
            continue
        labels = {
            "not_verified": "尚未完成完整 KVV",
            "stale": "模型或 KVV 版本已变化，原通过记录失效",
            "pending": "KVV 正在排队",
            "running": "KVV 尚未执行完成",
            "waiting_external": "KVV 尚待 DeepSWE 外部凭证",
            "failed": "最近一次 KVV 未通过",
            "cancelled": "KVV 已取消",
            "interrupted": "KVV 已中断，需要续跑",
        }
        label = labels.get(status["status"], "KVV 未通过")
        if status["status"] == "passed" and status.get("latest_run_mode") != "full":
            label = f"最近一次仅为{MODE_NAMES.get(status['latest_run_mode'], '非完整检测')}，不构成完整准入"
        errors.append(f"Kimi 模型「{model['name']}」：{label}，通过完整检测后才能参与普通评测")
    return errors


def tail_log(log_path: str, max_lines: int = 200) -> str:
    if not log_path:
        return ""
    path = Path(log_path).resolve()
    root = KVV_DATA_DIR.resolve()
    if path != root and root not in path.parents:
        return ""
    if not path.is_file():
        return ""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-max_lines:])


def recover_kvv_runs(db: Database) -> None:
    now = utcnow()
    db.execute(
        """UPDATE kvv_runs SET status = 'interrupted', error = ?, completed_at = ?, updated_at = ?
        WHERE status IN ('pending', 'running')""",
        ("服务重启导致检测中断，可从断点续跑", now, now),
    )
    db.execute(
        """UPDATE kvv_stages SET status = 'interrupted', completed_at = ?
        WHERE status = 'running' AND run_id IN (SELECT id FROM kvv_runs WHERE status = 'interrupted')""",
        (now,),
    )


def retry_kvv_run(db: Database, row: dict[str, Any], current_model: dict[str, Any]) -> None:
    if row["model_fingerprint"] != model_fingerprint(current_model):
        raise KvvError("模型配置或 KVV 版本已变化，请新建检测，不能沿用旧断点")
    if row["status"] not in {"failed", "cancelled", "interrupted"}:
        raise KvvError("只有失败、取消或中断的检测可以续跑")
    now = utcnow()
    db.execute(
        """UPDATE kvv_runs SET status = 'pending', current_stage = '等待断点续跑', error = '',
        cancel_requested = 0, completed_at = NULL, updated_at = ? WHERE id = ?""",
        (now, row["id"]),
    )
    db.execute(
        """UPDATE kvv_stages SET status = 'pending', score = NULL, command = '', artifacts = '{}',
        details = '{}', error = '', started_at = NULL, completed_at = NULL
        WHERE run_id = ? AND status != 'passed'""",
        (row["id"],),
    )


def cancel_kvv_run(db: Database, row: dict[str, Any]) -> None:
    if row["status"] not in {"pending", "running"}:
        raise KvvError("当前状态不能取消")
    now = utcnow()
    db.execute(
        """UPDATE kvv_runs SET status = 'cancelled', cancel_requested = 1,
        current_stage = '已取消', error = '用户取消检测', completed_at = ?, updated_at = ? WHERE id = ?""",
        (now, now, row["id"]),
    )
    db.execute(
        "UPDATE kvv_stages SET status = 'interrupted', completed_at = ? WHERE run_id = ? AND status = 'running'",
        (now, row["id"]),
    )
    process = ACTIVE_PROCESSES.get(row["id"])
    if process and process.returncode is None:
        process.terminate()


def submit_deepswe(
    db: Database,
    row: dict[str, Any],
    current_model: dict[str, Any],
    payload: Any,
) -> None:
    stage = db.get(
        "SELECT * FROM kvv_stages WHERE run_id = ? AND stage_key = 'deepswe_external'",
        (row["id"],),
    )
    if not stage:
        raise KvvError("当前检测没有 DeepSWE 阶段")
    allowed = row["status"] == "waiting_external" or (
        row["status"] == "failed" and stage["status"] == "failed"
    )
    if not allowed:
        raise KvvError("本地阶段尚未全部完成，或当前状态不允许提交 DeepSWE 凭证")
    if row["model_fingerprint"] != model_fingerprint(current_model):
        raise KvvError("模型配置或 KVV 版本已变化，旧检测不能用于准入")
    now = utcnow()
    evidence = {
        "score": payload.score,
        "report_url": payload.report_url,
        "report_sha256": payload.report_sha256,
        "notes": payload.notes.strip(),
        "source": "Pier 平台 / 用户提交",
        "independently_verified": False,
        "submitted_at": now,
    }
    passed = payload.score >= float(stage["threshold"])
    status = "passed" if passed else "failed"
    error = "" if passed else f"DeepSWE 得分 {payload.score:.4f} 低于阈值 {stage['threshold']:.4f}"
    db.execute(
        """UPDATE kvv_stages SET status = ?, score = ?, details = ?, error = ?,
        started_at = COALESCE(started_at, ?), completed_at = ? WHERE id = ?""",
        (
            status, payload.score, to_json({
                "source": "external",
                "independently_verified": False,
                "evidence": evidence,
            }), error, now, now, stage["id"],
        ),
    )
    other_failures = db.scalar(
        "SELECT COUNT(*) FROM kvv_stages WHERE run_id = ? AND stage_key != 'deepswe_external' AND status != 'passed'",
        (row["id"],),
    )
    run_passed = passed and not other_failures
    mode = row.get("mode") or "full"
    completion_message = (
        "完整 KVV 已通过" if mode == "full"
        else "自定义阶段已完成，不构成完整准入"
    )
    failure_message, failure_error = kvv_failure_summary(db, row["id"])
    db.execute(
        """UPDATE kvv_runs SET status = ?, current_stage = ?, error = ?, external_evidence = ?,
        completed_at = ?, updated_at = ? WHERE id = ?""",
        (
            "passed" if run_passed else "failed",
            completion_message if run_passed else (failure_message or "仍有阶段未完成"),
            "" if run_passed else (failure_error or error or "仍有阶段未通过"),
            to_json(evidence), now, now, row["id"],
        ),
    )


def redact(text: str, secrets: list[str]) -> str:
    result = text
    for secret in secrets:
        if secret and len(secret) >= 4:
            result = result.replace(secret, "[REDACTED]")
    return re.sub(r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s\"']+", r"\1[REDACTED]", result)


def report_log_excerpt(
    row: dict[str, Any],
    stage: dict[str, Any],
    secrets: list[str],
    max_lines: int = 160,
    max_chars: int = 24000,
) -> str:
    """提取最近一次阶段执行的日志，并在进入报告前再次脱敏。"""
    raw = tail_log(stage.get("log_path") or "", 1000)
    if not raw:
        return ""
    lines = raw.splitlines()
    command_starts = [index for index, line in enumerate(lines) if line.startswith("$ ")]
    if command_starts:
        lines = lines[command_starts[-1] + 1:]
    lines = [line for line in lines if not line.startswith("$ ")]
    text = "\n".join(lines).strip()
    if not text:
        return ""

    model = from_json(row.get("model_snapshot"), {})
    judge = from_json(row.get("judge_snapshot"), {})
    endpoints = [model.get("base_url") or "", judge.get("base_url") or ""]
    endpoint_parts = set()
    for value in endpoints:
        endpoint = str(value or "").strip()
        if not endpoint:
            continue
        endpoint_parts.add(endpoint)
        host = endpoint.split("://", 1)[-1].split("/", 1)[0]
        if len(host) >= 4:
            endpoint_parts.add(host)
    for endpoint in sorted(endpoint_parts, key=len, reverse=True):
        text = text.replace(endpoint, "[ENDPOINT]")
    local_roots = {
        str(KVV_DATA_DIR), str(KVV_REPOSITORY), str(Path.home()),
        str(Path(__file__).resolve().parent.parent),
    }
    for root in sorted((value for value in local_roots if value), key=len, reverse=True):
        text = text.replace(root, "[LOCAL_PATH]")
    text = redact(text, secrets)
    text = re.sub(r"https?://[^\s<>()\[\]{}\"']+", "[URL]", text)
    text = re.sub(
        r"(?<![\w])/(?:Users|home|private|tmp|var|opt|Applications)/[^\s\"'<>]*",
        "[LOCAL_PATH]", text,
    )
    text = re.sub(r"\b[A-Za-z]:\\[^\s\"'<>]*", "[LOCAL_PATH]", text)
    text = re.sub(r"(?i)\b(?:sk|key|token)-[A-Za-z0-9_-]{12,}\b", "[REDACTED]", text)

    lines = [line[:2000] + (" … [单行内容已截断]" if len(line) > 2000 else "") for line in text.splitlines()]
    if len(lines) > max_lines:
        lines = ["[衡鉴] 日志较长，已省略前半部分。"] + lines[-max_lines:]
    result = "\n".join(lines).strip()
    if len(result) > max_chars:
        result = "[衡鉴] 日志过长，仅保留末尾内容。\n" + result[-max_chars:]
    return result


def serialize_kvv_detailed_report(db: Database, row: dict[str, Any]) -> dict[str, Any]:
    """仅在 HTML/Markdown 导出时附加日志，避免扩大普通 API 与 JSON 负载。"""
    report = serialize_kvv_run(db, row)
    model = db.get("SELECT * FROM models WHERE id = ?", (row["model_id"],)) or {}
    judge = db.get("SELECT * FROM models WHERE id = ?", (row["judge_model_id"] or "",)) or {}
    secrets = [resolve_api_key(model), resolve_api_key(judge)]
    for stage in report["stages"]:
        stage["log_excerpt"] = report_log_excerpt(row, stage, secrets)
    return report


async def terminate_process(process: asyncio.subprocess.Process) -> None:
    if process.returncode is not None:
        return
    process.terminate()
    try:
        await asyncio.wait_for(process.wait(), timeout=10)
    except TimeoutError:
        process.kill()
        await process.wait()


async def run_command(
    run_id: str,
    args: list[str],
    cwd: Path,
    env: dict[str, str],
    log_path: Path,
    secrets: list[str],
    timeout_seconds: float | None = None,
) -> int:
    timeout = KVV_STAGE_TIMEOUT_SECONDS if timeout_seconds is None else timeout_seconds
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n$ {shlex.join(args)}\n")
        log.flush()
        process = await asyncio.create_subprocess_exec(
            *args,
            cwd=str(cwd),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        ACTIVE_PROCESSES[run_id] = process

        async def pump() -> None:
            assert process.stdout is not None
            while True:
                line = await process.stdout.readline()
                if not line:
                    break
                log.write(redact(line.decode("utf-8", errors="replace"), secrets))
                log.flush()

        try:
            await asyncio.wait_for(pump(), timeout=timeout)
            return await process.wait()
        except TimeoutError:
            log.write(f"\n[衡鉴] 命令超过 {timeout} 秒，已终止。\n")
            await terminate_process(process)
            raise KvvError("命令执行超时") from None
        except asyncio.CancelledError:
            await terminate_process(process)
            raise
        finally:
            ACTIVE_PROCESSES.pop(run_id, None)


def kvv_python_path() -> Path:
    posix = KVV_REPOSITORY / ".venv" / "bin" / "python"
    return posix if posix.exists() else KVV_REPOSITORY / ".venv" / "Scripts" / "python.exe"


def kvv_runtime_env(env: dict[str, str]) -> dict[str, str]:
    result = env.copy()
    source_paths = [str(KVV_REPOSITORY), str(Path(__file__).resolve().parent.parent)]
    existing = result.get("PYTHONPATH", "").strip()
    if existing:
        source_paths.append(existing)
    result["PYTHONPATH"] = os.pathsep.join(source_paths)
    # uv run 默认会再次同步整个项目；阶段执行必须复用刚验收的环境。
    result["UV_NO_SYNC"] = "1"
    return result


async def kvv_environment_ready(
    run_id: str,
    env: dict[str, str],
    secrets: list[str],
    setup_log: Path,
) -> bool:
    python = kvv_python_path()
    if not python.exists():
        return False
    code = await run_command(
        run_id,
        [str(python), "-m", "app.kvv_bootstrap", "--check"],
        KVV_REPOSITORY,
        kvv_runtime_env(env),
        setup_log,
        secrets,
        timeout_seconds=KVV_SETUP_TIMEOUT_SECONDS,
    )
    return code == 0


async def ensure_dependencies(run_id: str, env: dict[str, str], secrets: list[str]) -> None:
    validate_kvv_data()
    if not shutil.which("uv"):
        raise KvvError("未找到 uv。请先安装 uv，再发起 KVV 检测")
    marker = KVV_DATA_DIR / f"install-{repository_commit()[:12]}.json"
    setup_log = KVV_DATA_DIR / run_id / "setup.log"

    async def ready() -> bool:
        return await kvv_environment_ready(run_id, env, secrets, setup_log)

    def mark_ready() -> None:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(to_json({"commit": repository_commit(), "installed_at": utcnow()}), encoding="utf-8")

    # 不以标记文件代替真实环境验收；已有的手工/离线安装也可直接复用。
    if await ready():
        mark_ready()
        return
    async with SETUP_LOCK:
        if await ready():
            mark_ready()
            return
        uv = shutil.which("uv") or "uv"
        for args in ([uv, "sync", "--inexact"], [uv, "pip", "install", "-e", "."]):
            code = await run_command(
                run_id, args, KVV_REPOSITORY, env.copy(), setup_log, secrets,
                timeout_seconds=KVV_SETUP_TIMEOUT_SECONDS,
            )
            if code != 0:
                raise KvvError(f"KVV 依赖安装失败（exit {code}），请查看 setup.log")
        if not await ready():
            raise KvvError("KVV 安装后仍无法导入核心模块，请查看 setup.log")
        mark_ready()


def command_for_stage(
    row: dict[str, Any],
    stage: dict[str, Any],
    env: dict[str, str],
) -> tuple[list[str], Path]:
    model = from_json(row["model_snapshot"], {})
    judge = from_json(row["judge_snapshot"], {})
    key = stage["stage_key"]
    stage_dir = Path(stage["log_path"]).parent / key
    stage_dir.mkdir(parents=True, exist_ok=True)
    uv = shutil.which("uv") or "uv"
    base_url = model.get("base_url") or ""
    model_name = model.get("model") or ""
    report = stage_dir / f"{key}.xml"

    if key.startswith("verify_"):
        test_path = {
            "verify_parameters": "tests/params",
            "verify_tool_call_json_schema": "tests/tool_call_json_schema",
            "verify_toolcall_result_reject": "tests/toolcall_reject_cases",
            "verify_prompt_tokens": "tests/prompt_tokens",
            "verify_k3_features": "tests/k3_features",
        }[key]
        args = [uv, "run", "--no-sync", "python", "-m", "app.kvv_bootstrap", "pytest", "-ra", "-v"]
        if key == "verify_tool_call_json_schema":
            args += ["-n", "4"]
        if key == "verify_k3_features":
            args += ["-n", "5"]
        args += [
            test_path,
            "--base-url", base_url,
            "--smoke-model", model_name,
            "--think-mode", row["think_mode"],
            f"--junitxml={report}",
        ]
        if key == "verify_tool_call_json_schema":
            args += [
                "--thinking",
                f"--tool-json-report={stage_dir / 'tool-call-schema-report.json'}",
                "--reruns", "3", "--reruns-delay", "2", "--rerun-show-tracebacks",
            ]
        return args, KVV_REPOSITORY

    if key == "beam_generate":
        args = [
            uv, "run", "--no-sync", "python", "-m", "app.kvv_bootstrap", "beam_generate.py",
            "--model", model_name, "--base-url", base_url,
            "--concurrency", "8", "--output", str(stage_dir / "answers.jsonl"), "--plain-text",
        ]
        return args, KVV_REPOSITORY / "beam"
    if key == "beam_judge":
        args = [
            uv, "run", "--no-sync", "python", "-m", "app.kvv_bootstrap", "beam_judge.py",
            "--answers", str(Path(stage["log_path"]).parent / "beam_generate" / "answers.jsonl"),
            "--judge-model", judge.get("model") or "",
            "--judge-base-url", judge.get("base_url") or "",
            "--judge-temperature", "1.0", "--concurrency", "10",
            "--output", str(stage_dir / "scores.jsonl"), "--fail-on-errors",
        ]
        return args, KVV_REPOSITORY / "beam"

    benchmark_specs: dict[str, tuple[str, str | None, int, float]] = {}
    if row["profile"] in {"k3", "k3_1"}:
        for effort in ("low", "high", "max"):
            benchmark_specs[f"ocrbench_{effort}"] = ("ocrbench", effort, 16384, 1.0)
            benchmark_specs[f"mmmu_{effort}"] = ("mmmu", effort, 98304, 1.0)
            benchmark_specs[f"toolcall_{effort}"] = ("kimi_toolcall", effort, 32768, 1.0)
    else:
        benchmark_specs = {
            "ocrbench_non_thinking": ("ocrbench", "non_thinking", 8192, 0.6),
            "ocrbench_thinking": ("ocrbench", "thinking", 16384, 1.0),
            "mmmu_non_thinking": ("mmmu", "non_thinking", 65536, 0.6),
            "mmmu_thinking": ("mmmu", "thinking", 65536, 1.0),
            "aime2025_non_thinking": ("aime2025", "non_thinking", 16384, 0.6),
            "aime2025_thinking": ("aime2025", "thinking", 98304, 1.0),
            "toolcall_thinking": ("kimi_toolcall", "thinking", 32768, 1.0),
        }
    if key not in benchmark_specs:
        raise KvvError(f"未知 KVV 阶段：{key}")
    benchmark, mode, max_tokens, temperature = benchmark_specs[key]
    token_flag = "--max-tokens" if row["token_param"] == "max_tokens" else "--max-completion-tokens"
    args = [
        uv, "run", "--no-sync", "python", "-m", "app.kvv_bootstrap", "eval.py", benchmark,
        "--model", f"kimi/{model_name}", token_flag, str(max_tokens),
        "--think-mode", row["think_mode"], "--stream",
        "--max-connections", str(KVV_MAX_CONNECTIONS),
        "--temperature", str(temperature), "--top-p", "0.95",
    ]
    if mode == "thinking":
        args.append("--thinking")
    elif mode not in {"non_thinking", None}:
        args += ["--thinking", "--thinking-effort", mode]
    if benchmark == "kimi_toolcall":
        args += ["--dataset", str(KVV_REPOSITORY / "toolcall_benchmark" / "toolcall_thinking_samples.stable2.jsonl")]
    env["INSPECT_LOG_DIR"] = str(stage_dir / "logs")
    return args, KVV_REPOSITORY


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def beam_key(row: dict[str, Any]) -> tuple[str, str, str]:
    # 与官方 beam_generate.py / beam_judge.py 的 row_key 完全一致。
    return str(row.get("chat_id")), str(row.get("question_type")), str(row.get("question_index"))


def analyze_beam(run_id: str, with_scores: bool) -> tuple[float | None, dict[str, Any], dict[str, Any]]:
    root = KVV_DATA_DIR / run_id
    answers_path = root / "beam_generate" / "answers.jsonl"
    scores_path = root / "beam_judge" / "scores.jsonl"
    questions_path = KVV_REPOSITORY / "beam" / "data" / "beam_1m_questions.jsonl"
    questions = load_jsonl(questions_path)
    expected = {beam_key(row): row for row in questions}
    if not expected:
        raise KvvError("官方 BEAM 问题集为空或不存在")
    answers = {beam_key(row): row for row in load_jsonl(answers_path)}
    missing = sorted(set(expected) - set(answers))
    failed = [key for key in expected if answers.get(key, {}).get("error")]
    details: dict[str, Any] = {
        "expected": len(expected), "answers": len(answers),
        "missing": len(missing), "failed_requests": len(failed),
    }
    artifacts = {"answers": str(answers_path), "questions": str(questions_path)}
    if missing or failed:
        raise KvvError(f"BEAM 回答不完整：缺失 {len(missing)}，失败请求 {len(failed)}")
    if not with_scores:
        return None, details, artifacts

    scores = {beam_key(row): row for row in load_jsonl(scores_path)}
    missing_scores = sorted(set(expected) - set(scores))
    judge_errors = [key for key in expected if scores.get(key, {}).get("judge_errors")]
    if missing_scores or judge_errors:
        raise KvvError(f"BEAM 评分不完整：缺失 {len(missing_scores)}，裁判失败 {len(judge_errors)}")
    values: list[float] = []
    per_type: dict[str, list[float]] = {}
    for key, answer in answers.items():
        value = float(scores[key].get("score") or 0)
        values.append(value)
        per_type.setdefault(str(answer.get("question_type") or "unknown"), []).append(value)
    score = sum(values) / len(values)
    details.update({
        "scores": len(scores), "judge_errors": 0,
        "per_ability": {key: sum(items) / len(items) for key, items in per_type.items()},
    })
    artifacts["scores"] = str(scores_path)
    return score, details, artifacts


def result_from_document(document: Any) -> tuple[dict[str, Any], Any] | None:
    if isinstance(document, dict):
        results = document.get("results")
        if isinstance(results, dict) and isinstance(results.get("scores"), list):
            return results, document.get("status")
        if isinstance(document.get("scores"), list) and "total_samples" in document:
            return document, document.get("status")
        for value in document.values():
            found = result_from_document(value)
            if found:
                return found
    elif isinstance(document, list):
        for value in document:
            found = result_from_document(value)
            if found:
                return found
    return None


def parse_inspect_eval(path: Path) -> tuple[float, dict[str, Any]]:
    documents: list[Any] = []
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if not name.endswith(".json") or "/samples/" in name or name.count("/") > 1:
                    continue
                try:
                    documents.append(json.loads(archive.read(name)))
                except (ValueError, UnicodeDecodeError):
                    continue
    else:
        documents.append(json.loads(path.read_text(encoding="utf-8")))
    for document in documents:
        found = result_from_document(document)
        if not found:
            continue
        results, status = found
        if status and status not in {"success", "completed"}:
            raise KvvError(f"Inspect 任务状态为 {status}，不能作为有效成绩")
        total = results.get("total_samples") or 0
        completed = results.get("completed_samples") or 0
        if total and completed and completed < total:
            raise KvvError(f"Inspect 样本未完成：{completed}/{total}")
        for scorer in results.get("scores", []):
            metrics = scorer.get("metrics") or {}
            selected = metrics.get("accuracy")
            if selected is None:
                selected = next((value for key, value in metrics.items() if "stderr" not in key.lower()), None)
            if isinstance(selected, dict) and isinstance(selected.get("value"), (int, float)):
                return float(selected["value"]), {
                    "status": status or "unknown",
                    "total_samples": total,
                    "completed_samples": completed,
                    "metrics": metrics,
                }
    raise KvvError("无法从 Inspect .eval 日志中读取 accuracy 分数")


def latest_inspect_score(stage_dir: Path, before: set[Path]) -> tuple[float, dict[str, Any], dict[str, Any]]:
    log_dir = stage_dir / "logs"
    current = set(log_dir.glob("*.eval")) if log_dir.exists() else set()
    new_logs = sorted(current - before, key=lambda path: path.stat().st_mtime, reverse=True)
    if not new_logs:
        raise KvvError("命令结束但未生成新的 Inspect .eval 日志")
    score, details = parse_inspect_eval(new_logs[0])
    return score, details, {"eval_log": str(new_logs[0])}


def mark_run_failed(db: Database, run_id: str, message: str, stage_id: str | None = None) -> None:
    current = get_kvv_run(db, run_id)
    if current and (current["status"] == "cancelled" or current["cancel_requested"]):
        return
    now = utcnow()
    if stage_id:
        db.execute(
            "UPDATE kvv_stages SET status = 'failed', error = ?, completed_at = ? WHERE id = ? AND status != 'passed'",
            (message[:1000], now, stage_id),
        )
    db.execute(
        "UPDATE kvv_runs SET status = 'failed', error = ?, completed_at = ?, updated_at = ? WHERE id = ?",
        (message[:1000], now, now, run_id),
    )


async def execute_kvv_run(db: Database, run_id: str) -> None:
    row = get_kvv_run(db, run_id)
    if not row or row["status"] not in {"pending", "running"}:
        return
    model = db.get("SELECT * FROM models WHERE id = ?", (row["model_id"],))
    if not model:
        mark_run_failed(db, run_id, "模型配置已删除")
        return
    if row["model_fingerprint"] != model_fingerprint(model):
        mark_run_failed(db, run_id, "模型配置或 KVV 版本已变化，请新建检测")
        return
    now = utcnow()
    db.execute(
        "UPDATE kvv_runs SET status = 'running', started_at = COALESCE(started_at, ?), updated_at = ? WHERE id = ?",
        (now, now, run_id),
    )
    judge = db.get("SELECT * FROM models WHERE id = ?", (row["judge_model_id"] or "",))
    secrets = [resolve_api_key(model), resolve_api_key(judge or {})]
    env = os.environ.copy()
    snapshot = from_json(row["model_snapshot"], {})
    judge_snapshot = from_json(row["judge_snapshot"], {})
    api_key = resolve_api_key(model)
    judge_key = resolve_api_key(judge or {})
    env.update({
        "KIMI_API_KEY": api_key,
        "API_KEY": api_key,
        "KIMI_BASE_URL": snapshot.get("base_url") or "",
        "BASE_URL": snapshot.get("base_url") or "",
        "MODEL_NAME": snapshot.get("model") or "",
        "THINK_MODE": row["think_mode"],
        "ENABLE_THINKING_EFFORT": "true" if row["profile"] in {"k3", "k3_1"} else "false",
        "KVV_TOKEN_PARAM": row["token_param"],
        "INSPECT_LOG_LEVEL": "ERROR",
        "PYTHONUNBUFFERED": "1",
        "BEAM_API_KEY": api_key,
        "JUDGE_API_KEY": judge_key,
        "JUDGE_BASE_URL": judge_snapshot.get("base_url") or "",
        "HF_HOME": str(KVV_DATA_DIR / "hf-cache"),
        "KVV_RETRY_LOG_DIR": str(KVV_DATA_DIR / run_id),
    })
    env = kvv_runtime_env(env)
    active_stage_id: str | None = None
    try:
        db.execute("UPDATE kvv_runs SET current_stage = '准备官方 KVV 环境', updated_at = ? WHERE id = ?", (utcnow(), run_id))
        await ensure_dependencies(run_id, env.copy(), secrets)
        stages = db.query("SELECT * FROM kvv_stages WHERE run_id = ? ORDER BY position", (run_id,))
        for stage in stages:
            row = get_kvv_run(db, run_id)
            if not row or row["cancel_requested"] or row["status"] == "cancelled":
                raise KvvCancelled()
            current_model = db.get("SELECT * FROM models WHERE id = ?", (row["model_id"],))
            if not current_model or row["model_fingerprint"] != model_fingerprint(current_model):
                raise KvvError("检测期间模型配置或 KVV 版本发生变化，请新建检测")
            if stage["status"] == "passed":
                continue
            if stage["kind"] == "external":
                now = utcnow()
                db.execute(
                    "UPDATE kvv_stages SET status = 'waiting_external', started_at = COALESCE(started_at, ?) WHERE id = ?",
                    (now, stage["id"]),
                )
                _, failure_error = kvv_failure_summary(db, run_id)
                db.execute(
                    """UPDATE kvv_runs SET status = 'waiting_external', current_stage = ?,
                    error = ?, updated_at = ? WHERE id = ?""",
                    ("等待提交 Pier DeepSWE 报告凭证", failure_error, now, run_id),
                )
                return

            if stage["stage_key"] == "verify_parameters" and re.search(
                r"api\.msh\.team|api\.moonshot\.cn|api-intl\.msh\.team|api\.moonshot\.ai",
                snapshot.get("base_url") or "", re.I,
            ):
                now = utcnow()
                db.execute(
                    """UPDATE kvv_stages SET status = 'passed', details = ?, started_at = ?, completed_at = ?
                    WHERE id = ?""",
                    (to_json({"official_skip": True, "reason": "与官方 run_eval.sh 一致，Moonshot 官方 API 跳过此项"}), now, now, stage["id"]),
                )
                continue

            active_stage_id = stage["id"]
            now = utcnow()
            db.execute(
                "UPDATE kvv_stages SET status = 'running', error = '', started_at = ? WHERE id = ?",
                (now, stage["id"]),
            )
            db.execute(
                "UPDATE kvv_runs SET current_stage = ?, error = '', updated_at = ? WHERE id = ?",
                (stage["name"], now, run_id),
            )
            try:
                stage_env = env.copy()
                args, cwd = command_for_stage(row, stage, stage_env)
                db.execute("UPDATE kvv_stages SET command = ? WHERE id = ?", (shlex.join(args), stage["id"]))
                stage_dir = Path(stage["log_path"]).parent / stage["stage_key"]
                log_dir = stage_dir / "logs"
                before = set(log_dir.glob("*.eval")) if log_dir.exists() else set()
                code = await run_command(run_id, args, cwd, stage_env, Path(stage["log_path"]), secrets)
                if code != 0:
                    current = get_kvv_run(db, run_id)
                    if current and (current.get("status") == "cancelled" or current.get("cancel_requested")):
                        raise KvvCancelled()
                    raise KvvError(f"执行失败（exit {code}），请查看阶段日志")

                score: float | None = None
                details: dict[str, Any] = {}
                artifacts: dict[str, Any] = {}
                if stage["stage_key"] == "beam_generate":
                    score, details, artifacts = analyze_beam(run_id, with_scores=False)
                elif stage["stage_key"] == "beam_judge":
                    score, details, artifacts = analyze_beam(run_id, with_scores=True)
                elif stage["kind"] == "benchmark":
                    score, details, artifacts = latest_inspect_score(stage_dir, before)
            except KvvCancelled:
                raise
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                current = get_kvv_run(db, run_id)
                if current and (current.get("status") == "cancelled" or current.get("cancel_requested")):
                    raise KvvCancelled()
                message = (str(exc) or type(exc).__name__)[:1000]
                db.execute(
                    "UPDATE kvv_stages SET status = 'failed', error = ?, completed_at = ? WHERE id = ?",
                    (message, utcnow(), stage["id"]),
                )
                active_stage_id = None
                continue

            passed = True
            error = ""
            if stage["threshold"] is not None:
                passed = score is not None and score >= float(stage["threshold"])
                if not passed:
                    error = f"得分 {score if score is not None else 'N/A'} 低于阈值 {stage['threshold']}"
            now = utcnow()
            db.execute(
                """UPDATE kvv_stages SET status = ?, score = ?, details = ?, artifacts = ?,
                error = ?, completed_at = ? WHERE id = ?""",
                (
                    "passed" if passed else "failed", score, to_json(details), to_json(artifacts),
                    error, now, stage["id"],
                ),
            )
            active_stage_id = None

        row = get_kvv_run(db, run_id)
        if row and (row["cancel_requested"] or row["status"] == "cancelled"):
            raise KvvCancelled()
        failure_message, failure_error = kvv_failure_summary(db, run_id)
        if failure_message:
            now = utcnow()
            db.execute(
                """UPDATE kvv_runs SET status = 'failed', current_stage = ?, error = ?,
                completed_at = ?, updated_at = ? WHERE id = ?""",
                (failure_message, failure_error, now, now, run_id),
            )
        elif db.scalar("SELECT COUNT(*) FROM kvv_stages WHERE run_id = ? AND status != 'passed'", (run_id,)) == 0:
            now = utcnow()
            db.execute(
                """UPDATE kvv_runs SET status = 'passed',
                current_stage = CASE mode
                    WHEN 'full' THEN '完整 KVV 已通过'
                    WHEN 'quick' THEN '快速预检已通过，不构成完整准入'
                    ELSE '自定义阶段已完成，不构成完整准入'
                END,
                completed_at = ?, updated_at = ? WHERE id = ?""",
                (now, now, run_id),
            )
    except KvvCancelled:
        return
    except asyncio.CancelledError:
        now = utcnow()
        if active_stage_id:
            db.execute("UPDATE kvv_stages SET status = 'interrupted', completed_at = ? WHERE id = ?", (now, active_stage_id))
        db.execute(
            "UPDATE kvv_runs SET status = 'interrupted', error = '服务任务中断，可续跑', completed_at = ?, updated_at = ? WHERE id = ?",
            (now, now, run_id),
        )
    except Exception as exc:
        mark_run_failed(db, run_id, str(exc) or type(exc).__name__, active_stage_id)


def start_kvv(db: Database, run_id: str, executor: Any = None) -> None:
    runner = executor or execute_kvv_run
    task = asyncio.create_task(runner(db, run_id))
    ACTIVE_TASKS.add(task)
    task.add_done_callback(ACTIVE_TASKS.discard)
