FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
COPY pyproject.toml README.md ./
COPY llamactl ./llamactl
RUN python -m pip install --no-cache-dir .

FROM base AS test
COPY tests ./tests
RUN python -m unittest discover -s tests -v
RUN llamactl detect >/tmp/detect.json \
    && python -m json.tool /tmp/detect.json >/dev/null

FROM base AS runtime

RUN useradd --create-home --uid 10001 llamactl \
    && install -d -o llamactl -g llamactl /workspace

USER llamactl
WORKDIR /workspace

ENTRYPOINT ["llamactl"]
CMD ["detect"]
