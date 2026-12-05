# Supervisor builds only this wrapper. Keystone and PostgreSQL come from the
# released image for the host platform, which BuildKit sets in TARGETARCH. On
# amd64, that is the Intel image, so Intel GPUs get OpenVINO and VA-API. It
# still runs on other amd64 hosts.
FROM ghcr.io/kwull/keystone-aio:latest-intel AS base-amd64
FROM ghcr.io/kwull/keystone-aio:latest AS base-arm64
FROM base-${TARGETARCH}

ENV KEYSTONE_EMBEDDINGS_QUANTIZATION=int8 \
    KEYSTONE_EMBEDDINGS_THREADS=2

COPY run.py /app/ha-run.py
ENTRYPOINT ["python3", "/app/ha-run.py"]
