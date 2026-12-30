# NaBi in a container. The CPU image needs an x86-64 CPU with AVX2, the CUDA image also the NVIDIA Container Toolkit.
#
#   docker build --target cpu  -t nabi:cpu .
#   docker build --target cuda -t nabi:cuda .
#   docker run --rm nabi:cpu run --mock "Hello"
#
# docker-compose.yml mounts the models and publishes the port.

# ---- build ----
FROM ubuntu:22.04 AS build-cpu
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev make python3 zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/nabi
COPY Makefile ./
COPY include include
COPY src src
COPY tools/*.py tools/
COPY bin/nabi bin/
RUN make -j2 nabi
# The Python tools compile these libraries on first use. Built here, the final images need no compiler.
ENV NABI_RUN_CACHE=/opt/nabi/cache
RUN cd tools && python3 -B -c "import nabi_run, nabi_serve; nabi_run.load_library(); nabi_serve.load_sampler()"

FROM nvidia/cuda:12.4.1-devel-ubuntu22.04 AS build-cuda
RUN apt-get update && apt-get install -y --no-install-recommends g++ make libssl-dev zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/nabi
COPY Makefile ./
COPY include include
COPY src src
# Other GPU generations: --build-arg NVCCFLAGS='-O3 -gencode arch=compute_75,code=sm_75'
# Leave the variable unset for the Makefile's default architectures.
ARG NVCCFLAGS
RUN if [ -z "$NVCCFLAGS" ]; then unset NVCCFLAGS; fi && make -j2 cuda-engine

# ---- run ----
FROM ubuntu:22.04 AS cpu
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates libgomp1 libssl3 python3 python3-pip zlib1g \
    && pip3 install --no-cache-dir huggingface_hub && rm -rf /var/lib/apt/lists/*
COPY --from=build-cpu /opt/nabi /opt/nabi
# Compose can run as the owner of the mounted store. Keep writable caches in that mount.
RUN ln -s /opt/nabi/bin/nabi /usr/local/bin/nabi && install -d -m 0700 -o 1000 -g 1000 /data/.nabi
ENV HOME=/data NABI_HOME=/data/.nabi XDG_CACHE_HOME=/data/.nabi/.cache \
    NABI_RUN_CACHE=/opt/nabi/cache PYTHONUNBUFFERED=1
WORKDIR /opt/nabi
USER 1000:1000
EXPOSE 8080
ENTRYPOINT ["nabi"]
CMD ["doctor"]

# libnabi_cuda.so links the CUDA runtime statically, and the container toolkit adds the driver: no CUDA base image needed.
FROM cpu AS cuda
COPY --from=build-cuda /opt/nabi/build/libnabi_cuda.so /opt/nabi/build/libnabi_cuda.so
ENV NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility
