FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc libgomp1 && \
    rm -rf /var/lib/apt/lists/*

COPY client/requirements.txt /tmp/client-requirements.txt
COPY server/requirements.txt /tmp/server-requirements.txt
RUN pip install --no-cache-dir \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    torch==2.2.2+cpu torchvision==0.17.2+cpu
RUN pip install --no-cache-dir \
    -r /tmp/client-requirements.txt \
    -r /tmp/server-requirements.txt

ENV PYTHONPATH=/shared:/app

CMD ["python", "fl_client.py"]
