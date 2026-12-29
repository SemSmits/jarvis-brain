FROM python:3.13-slim

ARG BUILD_VERSION=dev
ARG BUILD_ARCH=amd64
LABEL io.hass.version="${BUILD_VERSION}" io.hass.type="app" io.hass.arch="${BUILD_ARCH}"

ENV PYTHONUNBUFFERED=1
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app

# No port is published: only Home Assistant's internal network can reach it.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "11434", "--no-access-log"]
