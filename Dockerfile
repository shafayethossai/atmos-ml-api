FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends gcc && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY serve.py seed_history.py ./

# Download the 135 MB model bundle at build time so the container starts fast
# (a startup download can exceed Azure's container start timeout).
# serve.py still downloads it at runtime if this step is ever skipped.
ARG ATMOS_BUNDLE_GDRIVE_ID=1fZ67lbHcm0bQnydEwdBz8XO6vPwygkTB
RUN mkdir -p atmos_bundle && \
    python -c "import gdown; gdown.download(id='${ATMOS_BUNDLE_GDRIVE_ID}', output='atmos_bundle/bundle.joblib', quiet=False)" && \
    test -s atmos_bundle/bundle.joblib

EXPOSE 7860

ENV PORT=7860

# A fresh container has an empty readings DB, so backfill the last 96 hours (4 days) from
# Open-Meteo in the background (hourly model needs 25 past hours; daily needs 3 past days), then
# start the API immediately. A failed backfill never blocks the server.
CMD ["sh", "-c", "(python seed_history.py --hours 96 || echo 'history seed failed') & exec python serve.py"]
