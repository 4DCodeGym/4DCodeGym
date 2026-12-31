# syntax=docker/dockerfile:1
# 4DCodeGym Isolated Evaluation Sandbox (Blender 5.2.2 + FFmpeg + Python 3.12)
FROM python:3.12.11-slim-bookworm

ARG BLENDER_VERSION=5.2.2
ARG BLENDER_RELEASE=5.2
ARG BLENDER_SHA256=84098912789dc450e95697c4184fb8a90acbe5111c2ba4aede3fecb57806a168
ARG BLENDER_DOWNLOAD_BASE=https://download.blender.org/release

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      ca-certificates curl xz-utils ffmpeg g++ make \
      libx11-6 libxi6 libxrender1 libxfixes3 libxkbcommon0 \
      libsm6 libice6 libgl1 libegl1 libgomp1 \
 && rm -rf /var/lib/apt/lists/*

RUN for attempt in 1 2 3 4; do \
      curl --fail --location --continue-at - --connect-timeout 15 --max-time 900 \
        "${BLENDER_DOWNLOAD_BASE}/Blender${BLENDER_RELEASE}/blender-${BLENDER_VERSION}-linux-x64.tar.xz" \
        -o /tmp/blender.tar.xz && break; \
    done \
 && echo "${BLENDER_SHA256}  /tmp/blender.tar.xz" | sha256sum --check - \
 && mkdir -p /opt/blender \
 && tar -xJf /tmp/blender.tar.xz -C /opt/blender --strip-components=1 \
 && rm -f /tmp/blender.tar.xz

ENV PATH="/opt/blender:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
    PYTHONNOUSERSITE=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    BLENDER_BIN="/opt/blender/blender"

RUN pip install --no-cache-dir numpy Pillow opencv-python-headless huggingface_hub pytest

RUN groupadd -g 10001 contestant \
 && useradd -m -u 10001 -g 10001 contestant \
 && mkdir -p /workspace /task && chown 10001:10001 /workspace && chown 0:0 /task && chmod 755 /task

WORKDIR /workspace
USER 10001:10001

CMD ["blender", "--background", "--factory-startup", "--version"]
