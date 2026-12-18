FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HENGJIAN_DATA_DIR=/app/data

WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
COPY scripts ./scripts
COPY examples ./examples
COPY run.py ./
RUN mkdir -p /app/data
EXPOSE 8000

# KVV 依赖的 third_party/Kimi-Vendor-Verifier 通过运行时卷挂载提供（见 docker-compose.yml），
# 避免构建期在容器内执行 git clone / git lfs pull。
CMD ["python", "run.py", "--host", "0.0.0.0", "--port", "8000"]
