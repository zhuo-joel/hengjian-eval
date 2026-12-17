import argparse
import os

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="启动衡鉴国产大模型评测平台")
    parser.add_argument("--host", default=os.getenv("HENGJIAN_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("HENGJIAN_PORT", "8000")))
    parser.add_argument("--reload", action="store_true", help="开发模式：代码变更后自动重启")
    args = parser.parse_args()
    uvicorn.run("app.main:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
