FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
COPY pyproject.toml requirements.txt ./
COPY rag_app ./rag_app
COPY demo_docs ./demo_docs
RUN pip install --no-cache-dir .

EXPOSE 8000
CMD ["uvicorn", "rag_app.main:app", "--host", "0.0.0.0", "--port", "8000"]
