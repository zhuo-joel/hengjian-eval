FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HENGJIAN_DATA_DIR=/app/data

WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt uv
COPY scripts/install_kvv.sh ./scripts/install_kvv.sh
ARG KVV_CHECKOUT_COMMIT=28399351e21dfb5ed94d509c7fb1874b1fea7d20
RUN apt-get update \
    && apt-get install -y --no-install-recommends git git-lfs \
    && KVV_SKIP_DEPENDENCIES=1 KVV_CHECKOUT_COMMIT="${KVV_CHECKOUT_COMMIT}" bash ./scripts/install_kvv.sh \
    && rm -rf /var/lib/apt/lists/*
COPY app ./app
COPY examples ./examples
COPY run.py ./
RUN mkdir -p /app/data
EXPOSE 8000
CMD ["python", "run.py", "--host", "0.0.0.0", "--port", "8000"]
