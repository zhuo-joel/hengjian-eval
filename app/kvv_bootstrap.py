"""官方 KVV 子进程启动器：先配置重试日志，再导入官方代码。"""

from __future__ import annotations

import logging
import os
import runpy
import sys
from pathlib import Path


def configure_kimi_retry_logger() -> None:
    """避免 kimi_model 导入时在部分沙箱中重复创建已存在的日志目录。"""
    logger = logging.getLogger("kimi_retry")
    if logger.handlers:
        return
    logger.setLevel(logging.INFO)
    configured_dir = os.getenv("KVV_RETRY_LOG_DIR", "").strip()
    if configured_dir:
        log_dir = Path(configured_dir)
        if not log_dir.is_dir():
            log_dir.mkdir(parents=True, exist_ok=True)
        handler: logging.Handler = logging.FileHandler(log_dir / "kimi_retry.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s | %(message)s"))
    else:
        handler = logging.NullHandler()
    logger.addHandler(handler)


def main() -> int:
    configure_kimi_retry_logger()
    args = sys.argv[1:]
    if not args:
        raise SystemExit("用法：python -m app.kvv_bootstrap --check | pytest | <script.py> [参数...]")
    command, *command_args = args
    if command == "--check":
        import inspect_ai  # noqa: F401
        import inspect_evals  # noqa: F401
        import kimi_model  # noqa: F401
        import openai  # noqa: F401
        import pytest  # noqa: F401
        import pytest_rerunfailures  # noqa: F401
        import transformers  # noqa: F401
        import xdist  # noqa: F401
        return 0
    if command == "pytest":
        import pytest
        return pytest.main(command_args)
    sys.argv = [command, *command_args]
    runpy.run_path(command, run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
