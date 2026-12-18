FROM python:3.7-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade "pip<24.1" "setuptools<68" wheel \
    && pip install --no-cache-dir -r requirements.txt

COPY . .

RUN python -c "import urllib.request; urllib.request.urlretrieve('https://grammarly-nlp-data-public.s3.amazonaws.com/gector/roberta_1_gectorv2.th', 'model.pth')"
RUN python -c "from transformers import AutoModel, AutoTokenizer; AutoTokenizer.from_pretrained('roberta-base'); AutoModel.from_pretrained('roberta-base')"

CMD ["python", "endpoint.py"]
