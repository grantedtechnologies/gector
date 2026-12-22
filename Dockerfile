FROM python:3.7-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

# --- GECToR: Python 3.7 + its original pins (the image's own python) ---
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade "pip<24.1" "setuptools<68" wheel \
    && pip install --no-cache-dir -r requirements.txt

RUN python -c "import urllib.request; urllib.request.urlretrieve('https://grammarly-nlp-data-public.s3.amazonaws.com/gector/roberta_1_gectorv2.th', 'model.pth')"
RUN python -c "from transformers import AutoModel, AutoTokenizer; AutoTokenizer.from_pretrained('roberta-base'); AutoModel.from_pretrained('roberta-base')"

# --- Rewrite pipeline: modern Python in its own venv (/opt/rewrite) ---
# spaCy 3 / transformers 5 can't share an environment with GECToR's
# allennlp 0.8 / spaCy 2, so uv installs a second, separate Python.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
# HF_HOME=/opt/hf is set only on the rewrite commands so GECToR keeps its own cache.
ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    NLTK_DATA=/opt/nltk_data
COPY requirements-rewrite.txt .
# granted-shared is a private GitHub repo. Railway passes GRANTED_SHARED_TOKEN as a
# build arg; it is used only for this step, through a temporary git config that is
# deleted afterwards, so the token is not left in the image.
ARG GRANTED_SHARED_TOKEN
RUN set -e; \
    if [ -n "$GRANTED_SHARED_TOKEN" ]; then \
      export GIT_CONFIG_GLOBAL=/tmp/gitauth.cfg; \
      git config --global url."https://x-access-token:${GRANTED_SHARED_TOKEN}@github.com/grantedtechnologies/".insteadOf "https://github.com/grantedtechnologies/"; \
    fi; \
    uv venv /opt/rewrite --python 3.12; \
    uv pip install --no-cache --python /opt/rewrite/bin/python \
       --extra-index-url https://download.pytorch.org/whl/cpu \
       --index-strategy unsafe-best-match \
       -r requirements-rewrite.txt; \
    rm -f /tmp/gitauth.cfg
RUN /opt/rewrite/bin/python -c "import nltk; [nltk.download(p, download_dir='/opt/nltk_data') for p in ('wordnet',)]" \
    && HF_HOME=/opt/hf /opt/rewrite/bin/python -c "from transformers import AutoModel, AutoTokenizer, DistilBertForMaskedLM; AutoTokenizer.from_pretrained('distilbert-base-uncased'); AutoModel.from_pretrained('distilbert-base-uncased'); DistilBertForMaskedLM.from_pretrained('distilbert-base-uncased')"

COPY . .

# GECToR listens on localhost:8001 only (rewritefeature/adjustment.py calls it);
# the public port runs the rewrite API (service.py).
CMD ["sh", "-c", "PORT=8001 python endpoint.py & HF_HOME=/opt/hf exec /opt/rewrite/bin/gunicorn --bind 0.0.0.0:${PORT:-8080} --workers 1 --threads 8 --timeout 300 service:app"]
