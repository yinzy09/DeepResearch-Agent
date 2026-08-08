FROM python:3.10-slim

ARG APP_UID=10001
ARG APP_GID=10001

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/tmp \
    XDG_CACHE_HOME=/tmp/.cache

RUN groupadd --gid ${APP_GID} deepresearch && \
    useradd --uid ${APP_UID} --gid ${APP_GID} --no-create-home --shell /usr/sbin/nologin deepresearch

WORKDIR /app

COPY --chown=deepresearch:deepresearch requirements.deploy.txt /app/requirements.deploy.txt

RUN python -m pip install --upgrade pip && \
    python -m pip install -r /app/requirements.deploy.txt

COPY --chown=deepresearch:deepresearch . /app

RUN mkdir -p /app/data /app/research_papers /app/vector_db_storage && \
    chown -R deepresearch:deepresearch /app/data /app/research_papers /app/vector_db_storage

USER deepresearch

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3).read()"]

CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
