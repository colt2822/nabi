# Package scripts/build_release.sh output from dist/. No source tree, compiler,
# model weights or CUDA device is needed to assemble or start this image.
FROM ubuntu:22.04 AS tools
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates libgomp1 libssl3 python3-venv zlib1g \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/hf \
    && /opt/hf/bin/pip install --no-cache-dir --only-binary=:all: huggingface_hub==1.4.1 click

FROM tools AS kit
WORKDIR /dist
COPY scripts/install.sh dist/SHA256SUMS dist/nabi-*-linux-x86_64-*.tar.gz ./
# install.sh checks the archive checksum and the extracted files' own manifest.
RUN ./install.sh --prefix /cpu

FROM tools AS cpu
COPY --from=kit /cpu /opt/nabi
RUN install -d -m 0700 -o 1000 -g 1000 /data
ENV HOME=/data NABI_HOME=/data/.nabi PATH="/opt/nabi/bin:/opt/hf/bin:${PATH}" PYTHONUNBUFFERED=1
USER 1000:1000
EXPOSE 8080
ENTRYPOINT ["nabi"]
CMD ["doctor"]

FROM kit AS cuda-kit
RUN ./install.sh --cuda --prefix /cuda \
    && test -x /cuda/lib/nabi/*/build/nabi_qwen4_cuda

FROM nvidia/cuda:12.8.1-runtime-ubuntu22.04 AS cuda
LABEL org.opencontainers.image.source="https://github.com/colt2822/nabi"
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates git libgomp1 libssl3 python3 zlib1g \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 1000 nabi \
    && useradd --uid 1000 --gid 1000 --home-dir /data --create-home --shell /usr/sbin/nologin nabi
COPY --from=tools /opt/hf /opt/hf
COPY --from=cuda-kit /cuda /opt/nabi
COPY scripts/docker-entrypoint.sh /usr/local/bin/nabi-entrypoint
ENV HOME=/data NABI_HOME=/data/.nabi PATH="/opt/nabi/bin:/opt/hf/bin:${PATH}" \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    NABI_MODEL=qwen4-35b:2.9bit NABI_CTX=524288 NABI_KV=pro-q4
WORKDIR /data
USER 1000:1000
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=15m --retries=3 \
    CMD ["python3", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8080/health', timeout=4).close()"]
ENTRYPOINT ["/usr/local/bin/nabi-entrypoint"]
CMD ["serve"]
