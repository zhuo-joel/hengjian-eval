import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")
STATIC_DIR = BASE_DIR / "app" / "static"
DATA_DIR = Path(os.getenv("HENGJIAN_DATA_DIR", str(BASE_DIR / "data")))
DB_PATH = Path(os.getenv("HENGJIAN_DB_PATH", str(DATA_DIR / "hengjian.db")))
SEED_DEMO = os.getenv("HENGJIAN_SEED_DEMO", "true").lower() in {"1", "true", "yes"}
MAX_UPLOAD_BYTES = 2 * 1024 * 1024
PROVIDER_TIMEOUT_SECONDS = float(os.getenv("HENGJIAN_PROVIDER_TIMEOUT", "120"))

# 月之暗面 Kimi Vendor Verifier（KVV）本地执行配置。
KVV_REPOSITORY = Path(os.getenv("KVV_REPOSITORY", str(BASE_DIR / "third_party" / "Kimi-Vendor-Verifier")))
KVV_DATA_DIR = Path(os.getenv("KVV_DATA_DIR", str(DATA_DIR / "kvv")))
KVV_SETUP_TIMEOUT_SECONDS = float(os.getenv("KVV_SETUP_TIMEOUT", "1800"))
KVV_STAGE_TIMEOUT_SECONDS = float(os.getenv("KVV_STAGE_TIMEOUT", "86400"))
KVV_MAX_CONNECTIONS = int(os.getenv("KVV_MAX_CONNECTIONS", "50"))
KVV_DATA_DIR.mkdir(parents=True, exist_ok=True)
