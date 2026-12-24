FROM pytorch/pytorch:2.4.1-cuda12.4-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/workspace/.cache/huggingface

WORKDIR /workspace

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    perl \
    nodejs \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml ./
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY coflow ./coflow
COPY baselines ./baselines
COPY configs ./configs
COPY scripts ./scripts
COPY data ./data
COPY results ./results
COPY assets ./assets
COPY tests ./tests
COPY README.md LICENSE ./

RUN pip install --no-deps -e .

ENTRYPOINT ["coflow"]
CMD ["--help"]
