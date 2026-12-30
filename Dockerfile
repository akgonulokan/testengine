FROM python:3.13-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN useradd -m -u 1000 appuser \
    && mkdir -p /app/data /app/runs /app/paper_runs /app/live_runs \
    && chown -R appuser:appuser /app
USER appuser
CMD ["pytest"]
