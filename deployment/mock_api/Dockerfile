# Контекст сборки: корень репозитория. Только синтетические данные (fixtures/raw), без реального рынка.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

RUN useradd --create-home --uid 10001 app

WORKDIR /app
COPY deployment/mock_api/server.py ./
COPY fixtures/raw/sample_minutes.csv ./data/sample_minutes.csv

USER app
EXPOSE 9100
HEALTHCHECK CMD python -c "import urllib.request as u; u.urlopen('http://localhost:9100/health')" || exit 1
CMD ["python", "server.py"]
