FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir \
    --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu \
    -r requirements.txt

COPY app.py LICENSE ./

ENV PORT=7860
ENV HF_HUB_DISABLE_TELEMETRY=1
EXPOSE 7860

CMD ["python", "app.py"]
