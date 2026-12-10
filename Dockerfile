# Linkage-unit image: it links encodings and never needs the hospitals' secret or a JVM.
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install . && useradd --create-home lu
USER lu
EXPOSE 8100
HEALTHCHECK --interval=15s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8100/healthz')"
CMD ["uvicorn", "pprl.api:app", "--host", "0.0.0.0", "--port", "8100"]
