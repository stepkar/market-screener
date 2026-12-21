# Контекст сборки: корень репозитория (нужны contracts/*.schema.json).
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

RUN pip install --no-cache-dir "jsonschema==4.26.0" \
    && useradd --create-home --uid 10001 app \
    && mkdir /data && chown app:app /data

WORKDIR /app
COPY deployment/mock_receiver/receiver.py deployment/mock_receiver/server.py ./
COPY contracts/ms-result.v1.schema.json contracts/mifi-signal.v0.schema.json ./contracts/

USER app
EXPOSE 9000
HEALTHCHECK CMD python -c "import urllib.request as u; u.urlopen('http://localhost:9000/health')" || exit 1
CMD ["python", "server.py"]
