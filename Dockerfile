# Free CPU demo build for Hugging Face Spaces.
# ML churn model trained at build time from the bundled sample CSV.
# No API keys, no LLM, no large model downloads: image stays small and boots fast.
FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    ENABLE_LLM=0 \
    SQLITE_PATH=/tmp/app.db

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN mkdir -p results && python -m scripts.train_churn \
 && chmod -R 777 /app/results /app/static /app/migrations /app/data

EXPOSE 7860
CMD ["sh", "-c", "uvicorn src.api:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1"]
