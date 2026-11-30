FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install .

COPY configs ./configs
COPY Makefile ./

VOLUME ["/app/reports"]
EXPOSE 8080

# Generates synthetic data, a baseline and reports/drift_report.html.
CMD ["python", "-m", "drift_alert", "demo", "--out", "/app/reports"]
